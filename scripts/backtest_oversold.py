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

# 条件のキー：thr＝50日線乖離（%）以下、ext25＝25日線乖離（%）以下、rsi2＝RSI(2)未満、bb＝ボリンジャー（20日）の
#   σ以下、down3＝3日続落かつ3日間の下落率（%）以下、above200＝株価が200日線の上、ud＝上げ日÷下げ日の出来高以上
# 手仕舞い：ma50／ma25／ma20＝その線に届いたら、ma5close＝終値が5日線を上回ったら翌日寄り、tp＝利確％
VARIANTS = {
    "d20":      {"label": "乖離-20%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -20, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d25":      {"label": "乖離-25%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d30":      {"label": "乖離-30%以下で買い・50日線で売り・損切り-10%・最長20日", "thr": -30, "stop": 0.10, "exit": "ma50", "hold": 20},
    "d25_ud":   {"label": "乖離-25%以下＋買い集め（上げ日÷下げ日の出来高≧1）", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20, "ud": 1.0},
    "d25_conf": {"label": "乖離-25%以下＋反発確認（初めて上げた日の翌日に買い）", "thr": -25, "stop": 0.10, "exit": "ma50", "hold": 20, "confirm": True},
    "d25_tp10": {"label": "乖離-25%以下・+10%で利確・損切り-10%・最長20日", "thr": -25, "stop": 0.10, "exit": "tp", "tp": 0.10, "hold": 20},
    # ---- 日常的に起きる「上昇トレンド中の一時的な売られすぎ（押し目）」 ----
    "rsi10":    {"label": "RSI(2)<10＋200日線の上・5日線超えの引けで売り・最長10日", "rsi2": 10, "above200": True, "stop": 0.08, "exit": "ma5close", "hold": 10},
    "rsi5":     {"label": "RSI(2)<5＋200日線の上・5日線超えの引けで売り・最長10日", "rsi2": 5, "above200": True, "stop": 0.08, "exit": "ma5close", "hold": 10},
    "e25_200":  {"label": "25日線乖離-10%以下＋200日線の上・25日線で売り・最長15日", "ext25": -10, "above200": True, "stop": 0.08, "exit": "ma25", "hold": 15},
    "e25":      {"label": "25日線乖離-10%以下（200日線の条件なし）・25日線で売り・最長15日", "ext25": -10, "stop": 0.08, "exit": "ma25", "hold": 15},
    "down3":    {"label": "3日続落で計-7%以下＋200日線の上・5日線超えの引けで売り・最長10日", "down3": -7, "above200": True, "stop": 0.08, "exit": "ma5close", "hold": 10},
    "bb2":      {"label": "ボリンジャー-2σ割れ＋200日線の上・20日線で売り・最長15日", "bb": -2, "above200": True, "stop": 0.08, "exit": "ma20", "hold": 15},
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
    ma5, ma20, ma25, ma200 = (c.rolling(n).mean() for n in (5, 20, 25, 200))
    sd20 = c.rolling(20).std()
    dlt = c.diff()
    gain, loss = dlt.clip(lower=0), (-dlt).clip(lower=0)
    rsi2 = 100 - 100 / (1 + gain.ewm(alpha=1 / 2, adjust=False).mean() / loss.ewm(alpha=1 / 2, adjust=False).mean().replace(0, np.nan))
    rsi2 = rsi2.fillna(100)
    down = (dlt < 0).astype(int)
    down3 = (down.rolling(3).sum() == 3) & ((c / c.shift(3) - 1) * 100 <= 0)
    return {
        "ma5": ma5.to_numpy(float), "ma20": ma20.to_numpy(float), "ma25": ma25.to_numpy(float),
        "ma200": ma200.to_numpy(float), "rsi2": rsi2.to_numpy(float),
        "ext25": ((c / ma25 - 1) * 100).to_numpy(float), "z20": ((c - ma20) / sd20).to_numpy(float),
        "is_down3": down3.to_numpy(bool), "ret3": ((c / c.shift(3) - 1) * 100).to_numpy(float),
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
        if v["exit"] == "ma5close":
            if k > ei and a["close"][k] > a["ma5"][k] and k + 1 < n:
                k += 1
                ex, why = a["open"][k], "ma5"
                break
            continue
        target = tp if tp is not None else a[v["exit"]][k]
        if hi >= target:
            ex, why = (max(target, op) if k > ei else target), ("tp" if tp is not None else v["exit"])
            break
    else:
        k = ei + v["hold"]
        ex, why = a["close"][k], "time"
    return {"traded": True, "ret": ex / entry - 1, "why": why, "days": k - ei}, k


def signal(a: dict, t: int, v: dict) -> bool:
    """その日の終値時点で、ルールの買いシグナルが出ているか。"""
    if "thr" in v and not (a["ext"][t] <= v["thr"]):
        return False
    if "ext25" in v and not (a["ext25"][t] <= v["ext25"]):
        return False
    if "rsi2" in v and not (a["rsi2"][t] < v["rsi2"]):
        return False
    if "bb" in v and not (a["z20"][t] <= v["bb"]):
        return False
    if "down3" in v and not (a["is_down3"][t] and a["ret3"][t] <= v["down3"]):
        return False
    if v.get("above200") and not (a["close"][t] > a["ma200"][t]):
        return False
    if v.get("ud") and not (a["ud"][t] >= v["ud"]):
        return False
    return True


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
    base5 = []
    for a in A.values():
        o, c = a["open"], a["close"]
        for t in range(60, len(c) - 11, 5):
            if a["turn"][t] >= MIN_TURNOVER:
                base5.append(c[t + 6] / o[t + 1] - 1)
    baseline5 = round(float(np.mean(base5)) * 100, 2) if base5 else None
    months = max(1, (len(mc) - 60) / 21)

    out_v = {}
    recent = []
    for vk, v in VARIANTS.items():
        trades, by_mkt, by_period, by_depth = [], {"up": [], "down": []}, {}, {}
        for tk, a in A.items():
            ext, n = a["ext"], len(a["close"])
            busy_until = -1
            for t in range(60, n - 1):
                if t <= busy_until or not signal(a, t, v) or not (a["turn"][t] >= MIN_TURNOVER):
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
                depth = ("50日線乖離 -20%未満" if not ext[t] <= -20 else "-20〜-25%" if ext[t] > -25
                         else "-25〜-30%" if ext[t] > -30 else "-30%以下")
                by_depth.setdefault(depth, []).append(res)
        out_v[vk] = {"label": v["label"], "all": {**summarize(trades), "perMonth": round(len(trades) / months, 1)},
                     "byMarket": {"TOPIXが200日線の上": summarize(by_mkt["up"]), "TOPIXが200日線の下": summarize(by_mkt["down"])},
                     "byPeriod": {k: summarize(x) for k, x in sorted(by_period.items())},
                     "byDepth": {k: summarize(x) for k, x in sorted(by_depth.items())}}
        g = out_v[vk]["all"]
        log(f"{v['label']}: {g.get('trades')}回（月{g.get('perMonth')}回） 勝率{g.get('win')}% 平均{g.get('avg')}% PF{g.get('pf')} 平均{g.get('days')}日")

    out = {"updated": datetime.now(JST).isoformat(timespec="minutes"), "universe": len(A),
           "from": str(mc.index[60].date()), "to": str(mc.index[-1].date()),
           "baseline20d": baseline, "baseline5d": baseline5,
           "note": "手数料・スリッページ・貸借の制約は考慮していない。今の構成銘柄で計算（上場廃止は含まれない）。",
           "variants": out_v, "openSignals": recent[-40:]}
    (DATA / "backtest_oversold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"基準（全銘柄を20日保有）の平均: {baseline}% ／ 5日保有: {baseline5}%")


if __name__ == "__main__":
    main()
