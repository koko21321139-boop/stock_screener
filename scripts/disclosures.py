"""
EDINET（金融庁の電子開示システム）の書類一覧から、スクリーニングに影響する開示を拾う。

  - TOB（公開買付け）の対象になった銘柄 → 自動で除外（株価が買付価格に張り付くため）
      公開買付届出書（240）の「対象会社」、意見表明報告書（290）の提出会社
      自社株の公開買付け（自社株買い）は対象外。撤回届出書（270）が出たら除外を解く
  - 希薄化（公募増資・第三者割当・新株予約権など）の有価証券届出書（030）を出した銘柄 → 警告
      ブレイク直後の増資で株価が崩れることがあるため、60日間はトップ3・45点以上の候補から外す

結果は data/disclosures.json に保存する。APIキー（EDINET_API_KEY）が無ければ何もしないで終わる。
EDINET API：https://api.edinet-fsa.go.jp/api/v2/documents.json?date=YYYY-MM-DD&type=2
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "disclosures.json"
JST = timezone(timedelta(hours=9))
KEY = os.environ.get("EDINET_API_KEY", "").strip()
API = "https://api.edinet-fsa.go.jp/api/v2/documents.json"
CODELIST = "https://disclosure2dl.edinet-fsa.go.jp/searchdocument/codelist/Edinetcode.zip"
BACKFILL = 45          # 初回はこの日数さかのぼる
TOB_DAYS = 240         # TOBの除外を続ける日数（上場廃止までの期間をカバー）
DIL_DAYS = 60          # 増資の警告を出す日数


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def get(url: str, timeout=60) -> bytes:
    req = Request(url, headers={"User-Agent": "stock-screener (personal use)"})
    with urlopen(req, timeout=timeout) as r:
        return r.read()


def code4(sec) -> str | None:
    """EDINETの証券コード（5桁、末尾0）→ 4桁。英字入りの新コードもそのまま扱う。"""
    s = (sec or "").strip()
    return s[:4] if len(s) == 5 else (s or None)


def load_codelist() -> dict:
    """EDINETコード → 4桁の証券コード。取れなければ空。"""
    try:
        z = zipfile.ZipFile(io.BytesIO(get(CODELIST)))
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        text = z.read(name).decode("cp932", errors="ignore")
        rows = list(csv.reader(io.StringIO(text)))
        head = next(i for i, r in enumerate(rows) if r and "ＥＤＩＮＥＴコード" in r[0])
        cols = rows[head]
        ie, isec = cols.index("ＥＤＩＮＥＴコード"), cols.index("証券コード")
        out = {r[ie]: code4(r[isec]) for r in rows[head + 1:] if len(r) > isec and r[isec].strip()}
        log(f"EDINETコード一覧 {len(out)}社")
        return out
    except Exception as e:
        log("EDINETコード一覧を取得できませんでした（書類一覧から分かる分だけ使います）", e)
        return {}


def day_docs(d: date) -> list[dict] | None:
    url = f"{API}?date={d.isoformat()}&type=2&Subscription-Key={KEY}"
    for attempt in range(3):
        try:
            j = json.loads(get(url))
            st = str((j.get("metadata") or {}).get("status", ""))
            if st and st != "200":
                log(f"  {d} EDINETの応答 {st}: {(j.get('metadata') or {}).get('message')}")
                return None
            return j.get("results") or []
        except Exception as e:
            log(f"  {d} 取得失敗（{attempt + 1}回目）", e)
            time.sleep(5)
    return None


def main():
    if not KEY:
        log("EDINET_API_KEY が設定されていないので、何もしないで終わります")
        return
    try:
        state = json.loads(OUT.read_text(encoding="utf-8"))
    except Exception:
        state = {}
    today = datetime.now(JST).date()
    last = state.get("lastDate")
    start = (date.fromisoformat(last) if last else today - timedelta(days=BACKFILL))
    start = max(start, today - timedelta(days=BACKFILL))   # 当日分は後から増えるので、最終日はもう一度取る
    cpath = DATA / "edinet_codes.json"                    # EDINETコード → 証券コード（書類一覧で分かった分も貯める）
    try:
        codes = json.loads(cpath.read_text(encoding="utf-8"))
    except Exception:
        codes = {}
    codes.update({k: v for k, v in load_codelist().items() if v})
    events = {e["docID"]: e for e in state.get("events", [])}

    d, done = start, None
    while d <= today:
        docs = day_docs(d)
        if docs is None:
            break
        for x in docs:
            if x.get("edinetCode") and x.get("secCode"):
                codes[x["edinetCode"]] = code4(x["secCode"])
        for x in docs:
            if x.get("withdrawalStatus") not in (None, "0") or not x.get("docID"):
                continue
            t, desc = x.get("docTypeCode"), x.get("docDescription") or ""
            filer, subj = x.get("edinetCode"), (x.get("subjectEdinetCode") or "").split(",")[0] or None
            ev = None
            if t in ("240", "270") and x.get("ordinanceCode") != "050" and subj and subj != filer:
                ev = {"type": "tob" if t == "240" else "tob_end", "code": codes.get(subj)}
            elif t == "290" and x.get("ordinanceCode") != "050":
                ev = {"type": "tob", "code": code4(x.get("secCode")) or codes.get(filer)}
            elif t == "030" and x.get("secCode"):
                ev = {"type": "dilution", "code": code4(x["secCode"])}
            if ev and ev["code"]:
                events[x["docID"]] = {**ev, "docID": x["docID"], "date": (x.get("submitDateTime") or d.isoformat())[:10],
                                      "desc": desc, "filer": x.get("filerName") or ""}
        done = d
        d += timedelta(days=1)
        time.sleep(1)

    keep = (today - timedelta(days=TOB_DAYS)).isoformat()
    dil_from = (today - timedelta(days=DIL_DAYS)).isoformat()
    ev = sorted([e for e in events.values() if e["date"] >= (dil_from if e["type"] == "dilution" else keep)],
                key=lambda e: (e["date"], e["docID"]))
    tob, dil = {}, {}
    for e in ev:
        if e["type"] == "tob":
            tob[e["code"]] = {"date": e["date"], "desc": e["desc"], "filer": e["filer"]}
        elif e["type"] == "tob_end":
            tob.pop(e["code"], None)
        elif e["type"] == "dilution" and e["date"] >= dil_from:
            dil[e["code"]] = {"date": e["date"], "desc": e["desc"]}
    out = {"updated": datetime.now(JST).isoformat(timespec="minutes"),
           "lastDate": done.isoformat() if done else last,
           "note": "EDINETの書類一覧から自動判定。tob＝公開買付けの対象（除外）、dilution＝直近60日に有価証券届出書（増資・新株予約権など）",
           "tob": tob, "dilution": dil, "events": ev}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cpath.write_text(json.dumps(codes, ensure_ascii=False, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    log(f"取得 {start}〜{done}  TOB対象 {len(tob)}銘柄 {list(tob)[:20]}  増資の警告 {len(dil)}銘柄 {list(dil)[:20]}")
    if done is None:
        sys.exit("EDINETから書類一覧を取得できませんでした（APIキーを確認してください）")


if __name__ == "__main__":
    main()
