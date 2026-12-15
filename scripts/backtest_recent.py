"""
直近（例：12月）のランキングの答え合わせ

指定日（BT_FROM、既定 2026-12-01）以降の毎営業日について、アプリと同じ条件・同じ配点で
トップ3と45点以上の候補を選び直し、今の売買ルール（ピボットで買い・ATR×2で損切り・
終値が50日線を割ったら翌日の寄り付きで手仕舞い）で売買した結果を、今日の終値まで追う。
まだ手仕舞っていない銘柄は、今日の終値で評価する（含み損益）。

backtest_top3.py の判定・点数の関数をそのまま使う。
制約：業績は一律5点・決算前の除外なし（過去の決算データが取れないため）。手数料は考慮しない。
結果は data/backtest_recent.json に保存する。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen
import backtest_top3 as bt

START = pd.Timestamp(os.environ.get("BT_FROM") or "2026-12-01")
GOOD = 45                                   # アプリの「45点以上」と同じ


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def follow(a: dict, t: int, pivot: float, atr_pct: float) -> dict:
    """シグナル日 t からの売買を最新日まで追う。"""
    n = len(a["close"])
    if t + 1 >= n:
        return {"status": "waiting"}
    ei, entry = bt.entry_of(a, t, pivot)
    if ei is None:
        return {"status": "waiting" if t + bt.WAIT >= n - 1 else "nofill"}
    sp = bt.stop_pct("atr2", atr_pct)
    stop = entry * (1 - sp / 100)
    k = ei
    while k < n:
        lo, op = a["low"][k], a["open"][k]
        if lo <= stop:
            ex, why = (min(stop, op) if k > ei else stop), "損切り"
            break
        if k > ei and a["close"][k] < a["ma50"][k] and k + 1 < n:
            k += 1
            ex, why = float(a["open"][k]), "50日線割れ"
            break
        k += 1
    else:
        k = n - 1
        ex, why = float(a["close"][k]), None
    hi = float(np.nanmax(a["high"][ei:k + 1]))
    ret = ex / entry - 1
    return {"status": "closed" if why else "open", "entryIdx": ei, "exitIdx": k, "entry": round(entry, 1),
            "exit": round(ex, 1), "why": why, "ret": ret, "R": ret / (sp / 100), "stopPct": round(sp, 1),
            "maxRet": hi / entry - 1, "days": k - ei}


def summarize(tr: list[dict]) -> dict:
    f = [x for x in tr if x["status"] in ("open", "closed")]
    out = {"picks": len(tr), "filled": len(f), "open": sum(x["status"] == "open" for x in f),
           "closed": sum(x["status"] == "closed" for x in f),
           "nofill": sum(x["status"] == "nofill" for x in tr), "waiting": sum(x["status"] == "waiting" for x in tr)}
    if f:
        r = np.array([x["ret"] for x in f]) * 100
        out.update({"win": round(float((r > 0).mean() * 100)), "avg": round(float(r.mean()), 2),
                    "median": round(float(np.median(r)), 2), "best": round(float(r.max()), 1),
                    "worst": round(float(r.min()), 1), "avgR": round(float(np.mean([x["R"] for x in f])), 2),
                    "stopped": sum(x["why"] == "損切り" for x in f)})
    return out


def main():
    uni = screen.universe()
    codes = screen.pick(uni["stocks"])
    names = {c: uni["stocks"][c].get("name", "") for c in codes}
    tickers = [f"{c}{bt.SUFFIX}" for c in codes]
    log(f"対象 {len(tickers)} 銘柄、{START.date()} 以降のランキングを検証")
    prices = screen.fetch_prices(tickers + [bt.MARKET], period=os.environ.get("BT_PERIOD", "2y"))
    mkt = prices.get(bt.MARKET)
    if mkt is None or mkt.empty:
        sys.exit("指数のデータが取れませんでした")
    mc = mkt["Close"].dropna()
    try:
        excl = json.loads((bt.DATA / "exclude.json").read_text(encoding="utf-8"))
    except Exception:
        excl = {}

    P, A = {}, {}
    for tk in tickers:
        df = prices.get(tk)
        if df is None or df.empty or tk.replace(bt.SUFFIX, "") in excl:
            continue
        p = bt.prepare(df, mc)
        if p is not None:
            P[tk] = p
            A[tk] = {k: p[k].to_numpy(dtype=float) for k in ["open", "high", "low", "close", "ma50"]}
    log(f"計算できた銘柄 {len(P)}")
    if len(P) < len(tickers) * 0.5:
        sys.exit("株価の取得に失敗した銘柄が多すぎます。時間をおいて再実行してください。")

    dates = [d for d in mc.index if d >= START]
    if not dates:
        sys.exit(f"{START.date()} 以降の株価がまだありません")
    groups = {"top3": [], "good": []}
    busy = {"top3": {}, "good": {}}          # 同じ銘柄が続けて選ばれたら、手仕舞うまで2回目は数えない
    daily = []
    for d in dates:
        rows = []
        for tk, p in P.items():
            if d not in p.index:
                continue
            t = p.index.get_loc(d)
            f = bt.features(p, t)
            if f is None or pd.isna(f["rs_raw"]) or f["turnover"] < bt.MIN_TURNOVER:
                continue
            f["tk"], f["t"] = tk, t
            rows.append(f)
        if not rows:
            continue
        rs = pd.Series([x["rs_raw"] for x in rows]).rank(pct=True) * 98 + 1
        elig = []
        for x, v in zip(rows, rs):
            x["rs"] = round(float(v))
            if x["tt7"] and x["rs"] >= 70:
                s = bt.score(x)
                if s is not None:
                    x["score"] = s
                    elig.append(x)
        elig.sort(key=lambda x: -x["score"])
        ds = d.strftime("%Y-%m-%d")
        daily.append({"date": ds, "top3": [{"code": x["tk"].replace(bt.SUFFIX, ""), "score": x["score"]} for x in elig[:3]],
                      "good": sum(x["score"] >= GOOD for x in elig)})
        for g, sel in (("top3", elig[:3]), ("good", [x for x in elig if x["score"] >= GOOD])):
            for k, x in enumerate(sel):
                tk, a = x["tk"], A[x["tk"]]
                if busy[g].get(tk, -1) >= x["t"]:
                    continue
                r = follow(a, x["t"], x["pivot"], x["atrPct"])
                busy[g][tk] = r.get("exitIdx", x["t"] + bt.WAIT)
                idx = P[tk].index
                code = tk.replace(bt.SUFFIX, "")
                rec = {"date": ds, "code": code, "name": names.get(code, ""), "score": x["score"], "rank": k + 1,
                       "pivot": round(float(x["pivot"]), 1), "status": r["status"]}
                if "entry" in r:
                    rec.update({"entryDate": idx[r["entryIdx"]].strftime("%Y-%m-%d"), "entry": r["entry"],
                                "now" if r["status"] == "open" else "exit": r["exit"],
                                "exitDate": idx[r["exitIdx"]].strftime("%Y-%m-%d") if r["status"] == "closed" else None,
                                "why": r["why"], "ret": round(r["ret"] * 100, 1), "maxRet": round(r["maxRet"] * 100, 1),
                                "R": round(r["R"], 2), "stopPct": r["stopPct"], "days": r["days"]})
                groups[g].append({**rec, "ret": r.get("ret"), "R": r.get("R"), "why": r.get("why"),
                                  "_rec": rec})

    m0 = mc[mc.index < START]
    base_px = float(m0.iloc[-1]) if len(m0) else float(mc.loc[dates[0]])
    out = {
        "updated": datetime.now(bt.JST).isoformat(timespec="minutes"),
        "from": dates[0].strftime("%Y-%m-%d"), "to": dates[-1].strftime("%Y-%m-%d"), "days": len(dates),
        "universe": len(P), "market": bt.MARKET,
        "marketRet": round((float(mc.iloc[-1]) / base_px - 1) * 100, 2),
        "rule": "ピボットで買い（超えていれば翌日寄り、手前なら10日以内に超えたら）・ATR×2で損切り・終値が50日線を割ったら翌日寄りで売り",
        "note": "業績は一律5点・決算前除外なし（アプリの実際の順位と少し違うことがある）。未決済は最新の終値で評価。手数料考慮なし。",
        "summary": {g: summarize(v) for g, v in groups.items()},
        "trades": {g: [x["_rec"] for x in v] for g, v in groups.items()},
        "daily": daily,
    }
    (bt.DATA / "backtest_recent.json").write_text(json.dumps(out, ensure_ascii=False, indent=1,
                                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    log(f"期間 {out['from']}〜{out['to']}（{len(dates)}営業日） 指数 {out['marketRet']}%")
    for g, lab in (("top3", "トップ3"), ("good", "45点以上")):
        s = out["summary"][g]
        log(f"{lab}: 選出{s['picks']} 約定{s['filled']}（保有中{s['open']}・決済{s['closed']}） "
            f"勝率{s.get('win')}% 平均{s.get('avg')}% 平均R{s.get('avgR')} 最高{s.get('best')}% 最低{s.get('worst')}%")
        for x in out["trades"][g]:
            if x["status"] in ("open", "closed"):
                log(f"  {x['date']} {x['code']} {x['name']} {x['score']}点 → {x['status']} {x['ret']}% {x.get('why') or ''}")


if __name__ == "__main__":
    main()
