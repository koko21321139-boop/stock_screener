"""
売られすぎ（逆張り）のバックテスト

「株価が50日線から大きく下に離れたら買い、50日線まで戻ったら売る」というルールが、
過去の日本株で機能したかを調べる。トレンドフォロー（backtest_top3.py）とは別の手法。

売買のルール（共通）
  - シグナル：その日の終値が50日線から一定以上下に離れた（乖離率 ≤ しきい値）
  - 買い：シグナルの翌日の寄り付き（「反発確認」型は、シグナル後に初めて上げた日の翌日の寄り付き）
  - 売り：50日線に届いたら（高値が50日線以上ならその値で）／損切り／最長日数で手仕舞い
  - 同じ銘柄は、手仕舞うまで次のシグナルを使わない
  - 売買代金が少ない銘柄（20日平均が下限未満）は除外

比べるルール（VARIANTS）と、地合い別（TOPIXが200日線の上か下か）・半年ごと・乖離の深さ別の成績を
data/backtest_oversold.json に保存する。手数料・スリッページは考慮しない。今の構成銘柄で計算する。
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
MIN_TURNOVER = float(getattr(screen, "MIN_TURNOVER", None) or os.environ.get("MIN_TURNOVER") or 1e8)

VARIANTS = {
    "d20":      {"label": "乖離-20%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -20, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d25":      {"label": "乖離-25%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d30":      {"label": "乖離-30%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -30, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d25_ud":   {"label": "乖離-25%以下＋買い集め（上げ日÷下げ日の出来高≧1）", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20, "ud": 1.0},
    "d25_conf": {"label": "乖離-25%以下＋反発確認（初めて上げた日の翌日に買い）", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20, "confirm": True},
    "d25_tp10": {"label": "乖離-25%以下・+10%で利確・損切り-10%・最長20日", "thr": -25, "stop": 0.10, "exit": "tp", "tp": 0.10, "hold": 20},
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def prepare(df: pd.DataFrame) -> dict | None:
    df = df.dropna(subset=["Close"])
    if len(df) < 120:
        return None
    c, v = df["Close"], df["Volume"].fillna(0)
    ma50 = c.rolling(50).mean()
    d = c.diff()
    upv = v.where(d > 0, 0).rolling(50).sum()
    dnv = v.where(d < 0, 0).rolling(50).sum()
    return {
        "idx": df.index,
        "open": df["Open"].to_numpy(float), "high": df["High"].to_numpy(float),
        "low": df["Low"].to_numpy(float), "close": c.to_numpy(float),
        "ma50": ma50.to_numpy(float),
        "ext": ((c / ma50 - 1) * 100).to_numpy(float),
        "ud": (upv / dnv.replace(0, np.nan)).to_numpy(float),
        "turn": (c * v).rolling(20).mean().to_numpy(float),
    }


def simulate(a: dict, t: int, v: dict):
    """シグナル日 t の後の売買。戻り値：(結果 or None, 手仕舞った日の位置)。"""
    n = len(a["close"])
    s = t
    if v.get("confirm"):                                  # 反発確認：シグナル後に初めて上げた日を待つ（最大10日）
        s = next((k for k in range(t + 1, min(t + 11, n)) if a["close"][k] > a["close"][k - 1]), None)
        if s is None:
            return {"traded": False}, t + 10
    ei = s + 1
    if ei + v["hold"] >= n:
        return None, n                                    # 結果がまだ出ていない
    entry = a["open"][ei]
    stop = entry * (1 - v["stop"])
    tp = entry * (1 + v["tp"]) if v["exit"] == "tp" else None
    for k in range(ei, ei + v["hold"] + 1):
        lo, hi, op = a["low"][k], a["high"][k], a["open"][k]
        if lo <= stop:                                    # 同じ日に両方なら損切りを優先（保守的）
            ex, why = (min(stop, op) if k > ei else stop), "stop"
            break
        target = tp if tp is not None else a["ma50"][k]
        if hi >= target:
            ex, why = (max(target, op) if k > ei else target), ("tp" if tp is not None else "ma50")
            break
    else:
        k = ei + v["hold"]
        ex, why = a["close"][k], "time"
    return {"traded": True, "ret": ex / entry - 1, "why": why, "days": k - ei}, k


def summarize(trades: list[dict]) -> dict:
    tr = [x for x in trades if x and x.get("traded")]
    if not tr:
        return {"trades": 0}
    ret = np.array([x["ret"] for x in tr]) * 100
    win = ret > 0
    why = pd.Series([x["why"] for x in tr]).value_counts(normalize=True) * 100
    return {
        "trades": len(tr), "win": round(win.mean() * 100), "avg": round(ret.mean(), 2),
        "median": round(float(np.median(ret)), 2),
        "avgWin": round(ret[win].mean(), 2) if win.any() else None,
        "avgLoss": round(ret[~win].mean(), 2) if (~win).any() else None,
        "pf": round(ret[win].sum() / -ret[~win].sum(), 2) if (~win).any() and ret[~win].sum() < 0 else None,
        "byExit": {k: round(x) for k, x in why.items()},
        "days": round(float(np.mean([x["days"] for x in tr])), 1),
    }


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
    mkt_up = (mc > mc.rolling(200).mean())

    A = {}
    for tk in tickers:
        df = prices.get(tk)
        if df is not None and not df.empty:
            a = prepare(df)
            if a is not None:
                A[tk] = a
    log(f"計算できた銘柄 {len(A)}")
    if len(A) < len(tickers) * 0.5:
        sys.exit("株価の取得に失敗した銘柄が多すぎます。時間をおいて再実行してください。")

    # 比較の基準：同じ期間に「どの銘柄でも翌日寄りで買って20日後の終値で売った」平均
    base = []
    for a in A.values():
        o, c = a["open"], a["close"]
        for t in range(60, len(c) - 21, 5):
            if a["turn"][t] >= MIN_TURNOVER:
                base.append(c[t + 21] / o[t + 1] - 1)
    baseline = round(float(np.mean(base)) * 100, 2) if base else None

    out_v = {}
    recent = []
    for vk, v in VARIANTS.items():
        trades, by_mkt, by_period, by_depth = [], {"up": [], "down": []}, {}, {}
        for tk, a in A.items():
            ext, n = a["ext"], len(a["close"])
            busy_until = -1
            for t in range(60, n - 1):
                if t <= busy_until or not (ext[t] <= v["thr"]) or not (a["turn"][t] >= MIN_TURNOVER):
                    continue
                if v.get("ud") and not (a["ud"][t] >= v["ud"]):
                    continue
                res, end = simulate(a, t, v)
                busy_until = end
                if res is None:
                    if vk == "d25":
                        recent.append({"code": tk.replace(SUFFIX, "") if SUFFIX else tk,
                                       "date": a["idx"][t].strftime("%Y-%m-%d"), "ext": round(float(ext[t]), 1)})
                    continue
                trades.append(res)
                d = a["idx"][t]
                up = bool(mkt_up.asof(d)) if len(mkt_up) else False
                by_mkt["up" if up else "down"].append(res)
                by_period.setdefault(f"{d.year}年{'前半' if d.month <= 6 else '後半'}", []).append(res)
                depth = "-20〜-25%" if ext[t] > -25 else "-25〜-30%" if ext[t] > -30 else "-30%以下"
                by_depth.setdefault(depth, []).append(res)
        out_v[vk] = {"label": v["label"], "all": summarize(trades),
                     "byMarket": {"TOPIXが200日線の上": summarize(by_mkt["up"]), "TOPIXが200日線の下": summarize(by_mkt["down"])},
                     "byPeriod": {k: summarize(x) for k, x in sorted(by_period.items())},
                     "byDepth": {k: summarize(x) for k, x in sorted(by_depth.items())}}
        g = out_v[vk]["all"]
        log(f"{v['label']}: {g.get('trades')}回 勝率{g.get('win')}% 平均{g.get('avg')}% PF{g.get('pf')}")

    out = {"updated": datetime.now(JST).isoformat(timespec="minutes"), "universe": len(A),
           "from": str(mc.index[60].date()), "to": str(mc.index[-1].date()),
           "baseline20d": baseline,
           "note": "手数料・スリッページ・貸借の制約は考慮していない。今の構成銘柄で計算（上場廃止は含まれない）。",
           "variants": out_v, "openSignals": recent[-40:]}
    (DATA / "backtest_oversold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"基準（全銘柄を20日保有）の平均: {baseline}%")


if __name__ == "__main__":
    main()
