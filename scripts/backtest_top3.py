"""
トップ3（総合スコア）のバックテスト

過去の各週について、アプリのトップ3と同じ条件・同じ配点で銘柄を選び、
「ピボットで買い → ATRに合わせた損切り／+20%で利確／最長63営業日で手仕舞い」
というルールで売買した場合の成績を計算する。

比較のために次のグループも同じ売買ルールで計算する：
  - トップ3（1〜3位）
  - 入口の条件を満たした全銘柄（トップ3の候補全体）
  - トレンドテンプレート8条件を通過した全銘柄
  - 点数の高い順に5つに分けたグループ（点数が成績と関係しているかの確認）
さらに、地合い（TOPIXが上昇トレンドか）別にも集計する。

制約（アプリとの違い）:
  - 過去の決算データは取れないので、業績の配点は全銘柄一律5点（中間点）、
    決算前14日以内の除外もしていない
  - 構成銘柄は今のもの（上場廃止などで消えた銘柄は含まれない）
  - 手数料・スリッページ・貸株料は考慮していない

結果は data/backtest.json に保存する。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen  # 既存の判定スクリプト（銘柄一覧と株価の取得だけ使う）

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JST = timezone(timedelta(hours=9))

MARKET = os.environ.get("BT_MARKET", "1306.T")
SUFFIX = os.environ.get("BT_SUFFIX", ".T")
PERIOD = os.environ.get("BT_PERIOD", "3y")
STEP = int(os.environ.get("BT_STEP", "5"))          # 何営業日ごとに判定するか（5＝毎週）
HOLD = 63                                          # 最長保有日数（約3か月）
WAIT = 10                                          # ピボットを超えるのを待つ日数
TARGET = 0.20                                      # 利確 +20%
MIN_TURNOVER = float(os.environ.get("MIN_TURNOVER") or 1e8)
RS_MIN = 80


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# 指標（各銘柄について一度だけ全期間を計算しておく）
# ---------------------------------------------------------------------------
def prepare(df: pd.DataFrame, mkt_close: pd.Series) -> pd.DataFrame | None:
    df = df.dropna(subset=["Close"]).copy()
    if len(df) < 300:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    out = pd.DataFrame(index=df.index)
    out["open"], out["high"], out["low"], out["close"] = df["Open"], h, l, c
    out["ma50"] = c.rolling(50).mean()
    out["ma150"] = c.rolling(150).mean()
    out["ma200"] = c.rolling(200).mean()
    out["ma200_prev"] = out["ma200"].shift(21)
    out["hi52"] = c.rolling(252, min_periods=200).max()
    out["lo52"] = c.rolling(252, min_periods=200).min()
    out["vol50"] = v.rolling(50).mean()
    out["vol10"] = v.rolling(10).mean()
    out["vol"] = v
    out["turnover20"] = (c * v).rolling(20).mean()
    out["pivot"] = h.shift(1).rolling(20).max()           # 直近20日（当日を除く）の高値
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.rolling(14).mean() / c * 100
    q = lambda n: c / c.shift(n) - 1
    out["rs_raw"] = 2 * q(63) + q(126) + q(189) + q(252)
    # RSライン（個別株 ÷ 指数）
    m = mkt_close.reindex(df.index).ffill()
    rsl = c / m
    out["rsl"] = rsl
    out["rsl_hi"] = rsl.rolling(252, min_periods=200).max()
    return out


def contractions(h: pd.Series, l: pd.Series, n: int = 3, w: int = 20) -> list[float]:
    res = []
    for k in range(n, 0, -1):
        end = len(h) - (k - 1) * w
        hh, ll = h.iloc[end - w:end], l.iloc[end - w:end]
        mx = hh.max()
        res.append(float((mx - ll.min()) / mx * 100) if mx > 0 else np.nan)
    return res


def features(p: pd.DataFrame, t: int) -> dict | None:
    """日付位置 t の時点（その日の終値まで）で分かる値だけを使って判定する。"""
    row = p.iloc[t]
    if row[["ma50", "ma150", "ma200", "ma200_prev", "hi52", "lo52", "pivot", "vol50"]].isna().any():
        return None
    c = row["close"]
    con = contractions(p["high"].iloc[: t + 1], p["low"].iloc[: t + 1])
    dry = row["vol10"] / row["vol50"] if row["vol50"] else np.nan
    vol_ratio = row["vol"] / row["vol50"] if row["vol50"] else np.nan
    tt7 = [  # RS以外の7条件（RSは全銘柄の順位が出てから）
        c > row["ma150"] and c > row["ma200"],
        row["ma150"] > row["ma200"],
        row["ma200"] > row["ma200_prev"],
        row["ma50"] > row["ma150"] and row["ma50"] > row["ma200"],
        c > row["ma50"],
        c >= row["lo52"] * 1.30,
        c >= row["hi52"] * 0.75,
    ]
    rsl_high = bool(row["rsl"] >= row["rsl_hi"] * 0.995) if pd.notna(row["rsl_hi"]) else False
    return {
        "close": c, "pivot": row["pivot"], "con": con, "dryUp": dry, "volRatio": vol_ratio,
        "vcp": bool(len(con) == 3 and con[0] > con[1] > con[2] and con[2] <= 10 and dry < 0.8),
        "breakout": bool(c > row["pivot"] and vol_ratio >= 1.4),
        "fromHigh": (c / row["hi52"] - 1) * 100,
        "fromLow": (c / row["lo52"] - 1) * 100,
        "rsLineHigh": rsl_high,
        "rsLead": bool(rsl_high and c < row["hi52"] * 0.98),
        "atrPct": row["atr_pct"],
        "stopPct": float(np.clip(row["atr_pct"] * 2, 3, 8)) if pd.notna(row["atr_pct"]) else 7.0,
        "tt7": all(tt7),
        "turnover": row["turnover20"],
        "rs_raw": row["rs_raw"],
    }


# ---------------------------------------------------------------------------
# 点数（アプリのトップ3と同じ式。業績は一律5点）
# ---------------------------------------------------------------------------
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def frozen(i) -> bool:
    last = next((x for x in reversed(i["con"]) if pd.notna(x)), None)
    return (last is not None and last <= 2) or (pd.notna(i["atrPct"]) and i["atrPct"] <= 0.5)


def score(i) -> float | None:
    if not i["pivot"] or not i["close"]:
        return None
    r = i["close"] / i["pivot"] - 1
    if r < -0.03 or r > 0.05 or frozen(i) or (i["rs"] or 0) < RS_MIN:
        return None
    sc = 0.0
    con = [x for x in i["con"] if pd.notna(x)]
    base = 0.0
    if len(con) >= 2:
        steps = sum(1 for k in range(1, len(con)) if con[k] < con[k - 1])
        base += steps / (len(con) - 1) * 10
    last = con[-1] if con else None
    if last is not None:
        base += clamp((15 - last) / 10) * 10
    if pd.notna(i["dryUp"]):
        base += clamp((1 - i["dryUp"]) / 0.5) * 10
    if i["vcp"]:
        base = max(base, 20)
    sc += clamp(base, 0, 30)
    sc += clamp((i["rs"] - RS_MIN) / (99 - RS_MIN)) * 10
    sc += 10 if i["rsLead"] else 7 if i["rsLineHigh"] else 0
    sc += clamp((15 + i["fromHigh"]) / 15) * 5
    if i["breakout"]:
        sc += 15
    elif i["close"] > i["pivot"]:
        sc += 4
    sc += (1 - abs(r) / 0.05) * 15
    sc += 5                                              # 業績：過去データなし→中間点
    sc += clamp((300 - i["fromLow"]) / 200) * 5
    return round(clamp(sc, 0, 100), 1)


# ---------------------------------------------------------------------------
# 売買の再現
# ---------------------------------------------------------------------------
def simulate(p: pd.DataFrame, t: int, pivot: float, stop_pct: float) -> dict | None:
    n = len(p)
    entry_i, entry = None, None
    if p["close"].iloc[t] >= pivot:                      # すでにピボット超え：翌日の寄り付きで買う
        if t + 1 >= n:
            return None
        entry_i, entry = t + 1, float(p["open"].iloc[t + 1])
    else:                                                # ピボット超えを10日まで待つ（逆指値買い）
        for k in range(t + 1, min(t + 1 + WAIT, n)):
            if p["high"].iloc[k] >= pivot:
                entry_i, entry = k, float(max(p["open"].iloc[k], pivot))
                break
    if entry_i is None:
        return {"traded": False}
    stop, target = entry * (1 - stop_pct / 100), entry * (1 + TARGET)
    last_i = min(entry_i + HOLD, n - 1)
    if entry_i + HOLD > n - 1:
        return None                                      # 結果がまだ出ていない
    for k in range(entry_i, last_i + 1):
        lo, hi = p["low"].iloc[k], p["high"].iloc[k]
        if lo <= stop:                                   # 同じ日に両方なら損切りを優先（保守的）
            ex, why = min(stop, float(p["open"].iloc[k])) if k > entry_i else stop, "stop"
            break
        if hi >= target:
            ex, why = max(target, float(p["open"].iloc[k])) if k > entry_i else target, "target"
            break
    else:
        ex, why, k = float(p["close"].iloc[last_i]), "time", last_i
    ret = ex / entry - 1
    return {"traded": True, "ret": ret, "R": ret / (stop_pct / 100), "why": why, "days": k - entry_i}


def summarize(trades: list[dict], signals: int) -> dict:
    tr = [x for x in trades if x and x.get("traded")]
    if not tr:
        return {"signals": signals, "trades": 0}
    ret = np.array([x["ret"] for x in tr]) * 100
    R = np.array([x["R"] for x in tr])
    why = pd.Series([x["why"] for x in tr]).value_counts(normalize=True) * 100
    win = ret > 0
    return {
        "signals": signals, "trades": len(tr), "fillRate": round(len(tr) / signals * 100) if signals else None,
        "win": round(win.mean() * 100), "avg": round(ret.mean(), 2), "median": round(float(np.median(ret)), 2),
        "avgWin": round(ret[win].mean(), 2) if win.any() else None,
        "avgLoss": round(ret[~win].mean(), 2) if (~win).any() else None,
        "expR": round(R.mean(), 2),
        "pf": round(ret[win].sum() / -ret[~win].sum(), 2) if (~win).any() and ret[~win].sum() < 0 else None,
        "byExit": {k: round(v) for k, v in why.items()},
        "days": round(float(np.mean([x["days"] for x in tr])), 1),
    }


# ---------------------------------------------------------------------------
def main():
    uni = screen.universe()
    codes = screen.pick(uni["stocks"])
    tickers = [f"{c}{SUFFIX}" for c in codes]
    log(f"対象 {len(tickers)} 銘柄、期間 {PERIOD}")
    prices = screen.fetch_prices(tickers + [MARKET], period=PERIOD)
    mkt = prices.get(MARKET)
    if mkt is None or mkt.empty:
        sys.exit("指数のデータが取れませんでした")
    mc = mkt["Close"].dropna()
    m50, m200 = mc.rolling(50).mean(), mc.rolling(200).mean()
    mkt_up = (mc > m50) & (mc > m200) & (m50 > m200)

    P = {}
    for tk in tickers:
        df = prices.get(tk)
        if df is None or df.empty:
            continue
        p = prepare(df, mc)
        if p is not None:
            P[tk] = p
    log(f"計算できた銘柄 {len(P)}")
    if len(P) < len(tickers) * 0.5:
        sys.exit("株価の取得に失敗した銘柄が多すぎます。時間をおいて再実行してください。")

    dates = mc.index[260: len(mc) - HOLD - WAIT: STEP]
    groups = {k: [] for k in ["top3", "top1", "eligible", "ttpass"]}
    sig = {k: 0 for k in groups}
    buckets: list[tuple[float, dict]] = []
    by_mkt = {"up": {"tr": [], "n": 0}, "notup": {"tr": [], "n": 0}}
    picks_log = []

    for d in dates:
        rows = []
        for tk, p in P.items():
            if d not in p.index:
                continue
            t = p.index.get_loc(d)
            f = features(p, t)
            if f is None or pd.isna(f["rs_raw"]) or f["turnover"] < MIN_TURNOVER:
                continue
            f["tk"], f["t"] = tk, t
            rows.append(f)
        if not rows:
            continue
        rs = pd.Series([x["rs_raw"] for x in rows]).rank(pct=True) * 98 + 1
        for x, v in zip(rows, rs):
            x["rs"] = round(float(v))
            x["tt8"] = x["tt7"] and x["rs"] >= 70
        passers = [x for x in rows if x["tt8"]]
        elig = []
        for x in passers:
            s = score(x)
            if s is not None:
                x["score"] = s
                elig.append(x)
        elig.sort(key=lambda x: -x["score"])
        up = bool(mkt_up.get(d, False))

        def run(x):
            return simulate(P[x["tk"]], x["t"], x["pivot"], x["stopPct"])

        for x in passers:
            groups["ttpass"].append(run(x)); sig["ttpass"] += 1
        for k, x in enumerate(elig):
            res = run(x)
            groups["eligible"].append(res); sig["eligible"] += 1
            buckets.append((x["score"], res))
            if k < 3:
                groups["top3"].append(res); sig["top3"] += 1
                by_mkt["up" if up else "notup"]["tr"].append(res); by_mkt["up" if up else "notup"]["n"] += 1
                picks_log.append({"date": d.strftime("%Y-%m-%d"), "code": x["tk"].replace(SUFFIX, ""),
                                  "score": x["score"], "rank": k + 1, "marketUp": up,
                                  "result": None if not res or not res.get("traded") else
                                  {"ret": round(res["ret"] * 100, 1), "exit": res["why"]}})
            if k == 0:
                groups["top1"].append(res); sig["top1"] += 1

    # 点数帯ごと（5分位）
    qs = []
    if buckets:
        sc = pd.Series([b[0] for b in buckets])
        cuts = sc.quantile([0.2, 0.4, 0.6, 0.8]).tolist()
        edges = [-1] + cuts + [101]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [b[1] for b in buckets if lo < b[0] <= hi]
            qs.append({"range": f"{max(lo, 0):.0f}〜{hi if hi <= 100 else 100:.0f}点", **summarize(sel, len(sel))})

    out = {
        "updated": datetime.now(JST).isoformat(timespec="minutes"),
        "from": dates[0].strftime("%Y-%m-%d") if len(dates) else None,
        "to": dates[-1].strftime("%Y-%m-%d") if len(dates) else None,
        "dates": len(dates), "universe": len(P),
        "rules": {"entry": "ピボットで買い（すでに超えていれば翌日寄り付き、手前なら10日以内に超えたら）",
                  "stop": "ATRの2倍（3〜8%）", "target": "+20%", "hold": f"最長{HOLD}営業日",
                  "note": "業績は一律5点・決算前除外なし。手数料・スリッページ考慮なし。今の構成銘柄で計算。"},
        "groups": {k: summarize(v, sig[k]) for k, v in groups.items()},
        "byScore": qs,
        "byMarket": {k: summarize(v["tr"], v["n"]) for k, v in by_mkt.items()},
        "recentPicks": picks_log[-60:],
    }
    (DATA / "backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: out[k] for k in ["from", "to", "dates", "groups", "byMarket"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
