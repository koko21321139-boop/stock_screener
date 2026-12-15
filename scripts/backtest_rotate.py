"""
半月ごとの入れ替え（ローテーション）のバックテスト

毎月1日と16日（休みなら次の営業日）の終値で、アプリと同じ条件・配点でランキングを作り、
上位N銘柄を翌日の寄り付きで等金額買う。次の入れ替え日の翌日の寄り付きで全部売り、新しい上位に入れ替える
（引き続き上位に残った銘柄は、手数料を考えなければ持ち続けたのと同じ）。
候補がN銘柄に足りない回は、空いた枠を現金（0%）にする。

比べるルール（VARIANTS）ごとに、1回（半月）あたりの成績・累積リターン・最大下落・TOPIXとの差を出し、
今回（最新の入れ替え日）の上位銘柄も出す。
制約：業績は一律5点・決算前除外なし。手数料・スリッページ考慮なし。今の構成銘柄で計算。
結果は data/backtest_rotate.json に保存する。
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

PERIOD = os.environ.get("BT_PERIOD", "5y")
# n＝買う銘柄数、stop＝損切り（None＝なし／"fix8"／"atr2"）、mkt＝指数が上昇トレンドの回だけ買う、min＝この点数以上だけ
VARIANTS = {
    "r3":       {"label": "上位3銘柄・損切りなし", "n": 3, "stop": None},
    "r3_s8":    {"label": "上位3銘柄・損切り8%", "n": 3, "stop": "fix8"},
    "r3_atr":   {"label": "上位3銘柄・損切りATR×2（3〜8%）", "n": 3, "stop": "atr2"},
    "r5_s8":    {"label": "上位5銘柄・損切り8%", "n": 5, "stop": "fix8"},
    "r3_s8_45": {"label": "上位3銘柄（45点以上だけ）・損切り8%", "n": 3, "stop": "fix8", "min": 45},
    "r3_s8_mk": {"label": "上位3銘柄・損切り8%・指数が上昇トレンドの回だけ（それ以外は現金）", "n": 3, "stop": "fix8", "mkt": True},
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def rebalance_days(idx: pd.DatetimeIndex) -> list[int]:
    """毎月1日・16日以降の最初の営業日の位置。"""
    out, seen = [], set()
    for i, d in enumerate(idx):
        key = (d.year, d.month, 0 if d.day < 16 else 1)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def hold(a: dict, ei: int, xi: int, stop_pct: float | None) -> dict:
    """ei の寄りで買い、xi の寄りで売る。途中で安値が損切り価格に届いたらそこで売る。"""
    entry = a["open"][ei]
    if not entry or np.isnan(entry):
        return {"ret": 0.0, "why": "nodata"}
    if stop_pct:
        stop = entry * (1 - stop_pct / 100)
        for k in range(ei, xi):
            if a["low"][k] <= stop:
                px = min(stop, a["open"][k]) if k > ei else stop
                return {"ret": px / entry - 1, "why": "stop"}
    ex = a["open"][xi]
    if np.isnan(ex):
        ex = a["close"][xi - 1]
    return {"ret": ex / entry - 1, "why": "rotate"}


def rank_on(P: dict, d) -> list[dict]:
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
        return []
    rs = pd.Series([x["rs_raw"] for x in rows]).rank(pct=True) * 98 + 1
    elig = []
    for x, v in zip(rows, rs):
        x["rs"] = round(float(v))
        if x["tt7"] and x["rs"] >= 70:
            s = bt.score(x)
            if s is not None:
                x["score"] = s
                elig.append(x)
    return sorted(elig, key=lambda x: -x["score"])


def stats(rets: list[float], years: float) -> dict:
    r = np.array(rets)
    if not len(r):
        return {}
    eq = np.cumprod(1 + r)
    dd = eq / np.maximum.accumulate(eq) - 1
    return {"periods": len(r), "winPeriods": round(float((r > 0).mean() * 100)),
            "avgPeriod": round(float(r.mean() * 100), 2), "medianPeriod": round(float(np.median(r) * 100), 2),
            "bestPeriod": round(float(r.max() * 100), 1), "worstPeriod": round(float(r.min() * 100), 1),
            "total": round(float((eq[-1] - 1) * 100), 1),
            "perYear": round(float((eq[-1] ** (1 / years) - 1) * 100), 1) if years > 0 and eq[-1] > 0 else None,
            "maxDD": round(float(dd.min() * 100), 1)}


def main():
    uni = screen.universe()
    codes = screen.pick(uni["stocks"])
    names = {c: uni["stocks"][c].get("name", "") for c in codes}
    tickers = [f"{c}{bt.SUFFIX}" for c in codes]
    log(f"対象 {len(tickers)} 銘柄、期間 {PERIOD}")
    prices = screen.fetch_prices(tickers + [bt.MARKET], period=PERIOD)
    mkt = prices.get(bt.MARKET)
    if mkt is None or mkt.empty:
        sys.exit("指数のデータが取れませんでした")
    mkt = mkt.dropna(subset=["Close"])
    mc = mkt["Close"]
    m50, m200 = mc.rolling(50).mean(), mc.rolling(200).mean()
    mkt_up = (mc > m50) & (mc > m200) & (m50 > m200)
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
            p = p.reindex(mc.index)                      # 全銘柄を指数の営業日にそろえる
            P[tk] = p.dropna(subset=["close"])
            A[tk] = {k: p[k].to_numpy(dtype=float) for k in ["open", "high", "low", "close"]}
    log(f"計算できた銘柄 {len(P)}")
    if len(P) < len(tickers) * 0.5:
        sys.exit("株価の取得に失敗した銘柄が多すぎます。時間をおいて再実行してください。")

    idx = mc.index
    mo = mkt["Open"].to_numpy(float)
    rb = [i for i in rebalance_days(idx) if i >= 260]
    pos = {d: i for i, d in enumerate(idx)}
    rets = {vk: [] for vk in VARIANTS}
    mrets, periods, turnover = [], [], []
    prev = set()
    latest = None
    for j, si in enumerate(rb):
        d = idx[si]
        elig = rank_on(P, d)
        top = elig[:max(v["n"] for v in VARIANTS.values())]
        if j + 1 >= len(rb) or rb[j + 1] + 1 >= len(idx):
            latest = {"date": d.strftime("%Y-%m-%d"), "marketUp": bool(mkt_up.iloc[si]),
                      "picks": [{"code": x["tk"].replace(bt.SUFFIX, ""), "name": names.get(x["tk"].replace(bt.SUFFIX, ""), ""),
                                 "score": x["score"], "close": round(float(x["close"]), 1),
                                 "atrStop": round(float(np.clip(x["atrPct"] * 2, 3, 8)), 1) if pd.notna(x["atrPct"]) else None}
                                for x in top]}
            break
        ei, xi = si + 1, rb[j + 1] + 1
        up = bool(mkt_up.iloc[si])
        row = {"date": d.strftime("%Y-%m-%d"), "marketUp": up,
               "market": round((mo[xi] / mo[ei] - 1) * 100, 2), "picks": []}
        mrets.append(mo[xi] / mo[ei] - 1)
        cur = {x["tk"] for x in top[:3]}
        if prev:
            turnover.append(len(cur - prev) / max(1, len(cur)))
        prev = cur
        res_cache = {}
        for vk, v in VARIANTS.items():
            sel = [x for x in top[:v["n"]] if x["score"] >= v.get("min", 0)]
            if v.get("mkt") and not up:
                sel = []
            slot = []
            for x in sel:
                sp = None if not v["stop"] else bt.stop_pct(v["stop"], x["atrPct"])
                key = (x["tk"], sp)
                if key not in res_cache:
                    res_cache[key] = hold(A[x["tk"]], ei, xi, sp)
                slot.append(res_cache[key]["ret"])
            slot += [0.0] * (v["n"] - len(slot))         # 空いた枠は現金
            rets[vk].append(float(np.mean(slot)))
            row[vk] = round(rets[vk][-1] * 100, 2)
        for x in top[:3]:
            r = res_cache.get((x["tk"], 8.0)) or hold(A[x["tk"]], ei, xi, 8.0)
            row["picks"].append({"code": x["tk"].replace(bt.SUFFIX, ""), "score": x["score"],
                                 "ret": round(r["ret"] * 100, 1), "why": r["why"]})
        periods.append(row)

    years = max(1e-9, len(periods) / 24)
    out_v = {}
    for vk, v in VARIANTS.items():
        s = stats(rets[vk], years)
        beat = np.array(rets[vk]) > np.array(mrets)
        s["beatMarket"] = round(float(beat.mean() * 100)) if len(beat) else None
        up_r = [r for r, p in zip(rets[vk], periods) if p["marketUp"]]
        dn_r = [r for r, p in zip(rets[vk], periods) if not p["marketUp"]]
        by_year = {}
        for r, p in zip(rets[vk], periods):
            by_year.setdefault(p["date"][:4], []).append(r)
        out_v[vk] = {"label": v["label"], "all": s,
                     "byMarket": {"指数が上昇トレンド": stats(up_r, len(up_r) / 24), "それ以外": stats(dn_r, len(dn_r) / 24)},
                     "byYear": {y: stats(x, len(x) / 24) for y, x in sorted(by_year.items())}}
        log(f"{v['label']}: 累積{s.get('total')}% 年率{s.get('perYear')}% 半月平均{s.get('avgPeriod')}% "
            f"勝ち{s.get('winPeriods')}% 指数超え{s.get('beatMarket')}% 最大下落{s.get('maxDD')}%")
    ms = stats(mrets, years)
    log(f"TOPIX（同じ期間を持ち続けた場合）: 累積{ms.get('total')}% 年率{ms.get('perYear')}% 最大下落{ms.get('maxDD')}%")

    out = {"updated": datetime.now(bt.JST).isoformat(timespec="minutes"),
           "from": periods[0]["date"] if periods else None, "to": periods[-1]["date"] if periods else None,
           "universe": len(P), "market": bt.MARKET, "marketStats": ms,
           "turnover": round(float(np.mean(turnover)) * 100) if turnover else None,
           "rule": "毎月1日・16日以降の最初の営業日の終値でランキング → 翌日寄りで上位を等金額買い → 次の入れ替え日の翌日寄りで売り",
           "note": "業績は一律5点・決算前除外なし。手数料・スリッページ考慮なし。今の構成銘柄で計算（上場廃止は含まれない）。",
           "variants": out_v, "periods": periods[-48:], "latest": latest}
    (bt.DATA / "backtest_rotate.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")


if __name__ == "__main__":
    main()
