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
# 信頼性を詳しく調べるルール：投げ売りの局面（出来事）ごとの成績と、1日3銘柄だけ買った場合の成績を出す
ROBUST = ["wb_e25", "w3_e25", "e25"]
TOP_N = 3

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
    # ---- 市場全体の短期的な投げ売り＋個別の売られすぎ ----
    "w3_bb":    {"label": "TOPIX3日で-3%以下＋ボリンジャー-2σ割れ・20日線で売り", "m_ret3": -3, "bb": -2, "stop": 0.08, "exit": "ma20", "hold": 15},
    "w3_e25":   {"label": "TOPIX3日で-3%以下＋25日線乖離-10%以下・25日線で売り", "m_ret3": -3, "ext25": -10, "stop": 0.08, "exit": "ma25", "hold": 15},
    "wr_bb":    {"label": "TOPIXのRSI(2)<10＋ボリンジャー-2σ割れ・20日線で売り", "m_rsi2": 10, "bb": -2, "stop": 0.08, "exit": "ma20", "hold": 15},
    "wr_e25":   {"label": "TOPIXのRSI(2)<10＋25日線乖離-10%以下・25日線で売り", "m_rsi2": 10, "ext25": -10, "stop": 0.08, "exit": "ma25", "hold": 15},
    "wb_e25":   {"label": "全銘柄の15%以上が25日線-10%以下（投げ売りの広がり）＋本銘柄も25日線乖離-10%以下", "breadth": 15, "ext25": -10, "stop": 0.08, "exit": "ma25", "hold": 15},
    "w3_bb200": {"label": "TOPIX3日で-3%以下＋ボリンジャー-2σ割れ＋200日線の上（質の良い銘柄）", "m_ret3": -3, "bb": -2, "above200": True, "stop": 0.08, "exit": "ma20", "hold": 15},
    # ---- 40日線乖離 ----
    "e40_10":    {"label": "40日線乖離-10%以下・40日線で売り・損切り-8%・最長20日", "ext40": -10, "stop": 0.08, "exit": "ma40", "hold": 20},
    "e40_15":    {"label": "40日線乖離-15%以下・40日線で売り・損切り-8%・最長20日", "ext40": -15, "stop": 0.08, "exit": "ma40", "hold": 20},
    "e40_15_200": {"label": "40日線乖離-15%以下＋200日線の上・40日線で売り", "ext40": -15, "above200": True, "stop": 0.08, "exit": "ma40", "hold": 20},
    "wb40_e40":  {"label": "全銘柄の15%以上が40日線-10%以下（投げ売りの広がり）＋本銘柄も40日線乖離-10%以下・40日線で売り", "breadth40": 15, "ext40": -10, "stop": 0.08, "exit": "ma40", "hold": 20},
    "wb25_e40":  {"label": "投げ売りの広がり（25日線基準15%以上）＋40日線乖離-10%以下・40日線で売り", "breadth": 15, "ext40": -10, "stop": 0.08, "exit": "ma40", "hold": 20},
    "wb40_e40_15": {"label": "全銘柄の10%以上が40日線-15%以下＋本銘柄も40日線乖離-15%以下・40日線で売り", "breadth40_15": 10, "ext40": -15, "stop": 0.08, "exit": "ma40", "hold": 20},
    # ---- 10日線乖離（短期） ----
    "e10_7":     {"label": "10日線乖離-7%以下・10日線で売り・損切り-8%・最長10日", "ext10": -7, "stop": 0.08, "exit": "ma10", "hold": 10},
    "e10_10":    {"label": "10日線乖離-10%以下・10日線で売り・損切り-8%・最長10日", "ext10": -10, "stop": 0.08, "exit": "ma10", "hold": 10},
    "e10_7_200": {"label": "10日線乖離-7%以下＋200日線の上・10日線で売り", "ext10": -7, "above200": True, "stop": 0.08, "exit": "ma10", "hold": 10},
    "wb10_e10":  {"label": "全銘柄の20%以上が10日線-7%以下（投げ売りの広がり）＋本銘柄も10日線乖離-7%以下・10日線で売り", "breadth10": 20, "ext10": -7, "stop": 0.08, "exit": "ma10", "hold": 10},
    "wb25_e10":  {"label": "投げ売りの広がり（25日線基準15%以上）＋10日線乖離-7%以下・10日線で売り", "breadth": 15, "ext10": -7, "stop": 0.08, "exit": "ma10", "hold": 10},
    "wb25_x10":  {"label": "本命ルール（投げ売りの広がり＋25日線乖離-10%以下）で買い、売りは10日線（早めの利確）", "breadth": 15, "ext25": -10, "stop": 0.08, "exit": "ma10", "hold": 10},
    # ---- 2段階の売り（本命ルールで買い、半分ずつ売る）----
    "split":     {"label": "本命ルールで買い、半分を10日線・残りを25日線で売り（損切り-8%は両方）", "breadth": 15, "ext25": -10, "stop": 0.08, "exit": "split", "ex1": "ma10", "ex2": "ma25", "hold": 15},
    "split_be":  {"label": "本命ルールで買い、半分を10日線で売ったら、残りの損切りを買値に引き上げて25日線で売り", "breadth": 15, "ext25": -10, "stop": 0.08, "exit": "split", "ex1": "ma10", "ex2": "ma25", "hold": 15, "be": True},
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
    ma5, ma10, ma20, ma25, ma40, ma200 = (c.rolling(n).mean() for n in (5, 10, 20, 25, 40, 200))
    sd20 = c.rolling(20).std()
    dlt = c.diff()
    gain, loss = dlt.clip(lower=0), (-dlt).clip(lower=0)
    rsi2 = 100 - 100 / (1 + gain.ewm(alpha=1 / 2, adjust=False).mean() / loss.ewm(alpha=1 / 2, adjust=False).mean().replace(0, np.nan))
    rsi2 = rsi2.fillna(100)
    down = (dlt < 0).astype(int)
    down3 = (down.rolling(3).sum() == 3) & ((c / c.shift(3) - 1) * 100 <= 0)
    return {
        "ma5": ma5.to_numpy(float), "ma20": ma20.to_numpy(float), "ma25": ma25.to_numpy(float),
        "ma40": ma40.to_numpy(float), "ext40": ((c / ma40 - 1) * 100).to_numpy(float),
        "ma10": ma10.to_numpy(float), "ext10": ((c / ma10 - 1) * 100).to_numpy(float),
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
    if v["exit"] == "split":
        return split_exit(a, ei, entry, stop, v)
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


def split_exit(a: dict, ei: int, entry: float, stop: float, v: dict):
    """2段階の売り：半分を ex1（10日線）で、残りを ex2（25日線）で売る。損益は2つの平均。
    be=True なら、半分を売った後の残りの損切りを買値（建値）に引き上げる。"""
    first = None                                          # (売った価格, 日) 半分目
    last = ei + v["hold"]
    for k in range(ei, last + 1):
        lo, hi, op = a["low"][k], a["high"][k], a["open"][k]
        cur_stop = entry if (first and v.get("be")) else stop
        if lo <= cur_stop:                                # 損切り（同じ日なら損切り優先）
            px = min(cur_stop, op) if k > ei else cur_stop
            if first is None:
                return {"traded": True, "ret": px / entry - 1, "why": "stop", "days": k - ei}, k
            ret = (first[0] + px) / 2 / entry - 1
            return {"traded": True, "ret": ret, "why": "half+" + ("be" if v.get("be") else "stop"), "days": k - ei}, k
        if first is None and hi >= a[v["ex1"]][k]:
            first = (max(a[v["ex1"]][k], op) if k > ei else a[v["ex1"]][k], k)
        if first is not None and hi >= a[v["ex2"]][k]:
            px = max(a[v["ex2"]][k], op) if k > ei else a[v["ex2"]][k]
            return {"traded": True, "ret": (first[0] + px) / 2 / entry - 1, "why": "both", "days": k - ei}, k
    px = a["close"][last]
    if first is None:
        return {"traded": True, "ret": px / entry - 1, "why": "time", "days": last - ei}, last
    return {"traded": True, "ret": (first[0] + px) / 2 / entry - 1, "why": "half+time", "days": last - ei}, last


def signal(a: dict, t: int, v: dict) -> bool:
    """その日の終値時点で、ルールの買いシグナルが出ているか。"""
    if "thr" in v and not (a["ext"][t] <= v["thr"]):
        return False
    if "ext25" in v and not (a["ext25"][t] <= v["ext25"]):
        return False
    if "ext40" in v and not (a["ext40"][t] <= v["ext40"]):
        return False
    if "ext10" in v and not (a["ext10"][t] <= v["ext10"]):
        return False
    if "breadth10" in v and not (a["breadth10"][t] >= v["breadth10"]):
        return False
    if "breadth40" in v and not (a["breadth40"][t] >= v["breadth40"]):
        return False
    if "breadth40_15" in v and not (a["breadth40_15"][t] >= v["breadth40_15"]):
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
    if "m_ret3" in v and not (a["m_ret3"][t] <= v["m_ret3"]):
        return False
    if "m_rsi2" in v and not (a["m_rsi2"][t] < v["m_rsi2"]):
        return False
    if "breadth" in v and not (a["breadth"][t] >= v["breadth"]):
        return False
    return True


def robustness(trades: list[dict], cal: pd.DatetimeIndex) -> dict:
    """出来事（シグナル日が5営業日以内に続く局面）ごとの成績と、1日に最も売られすぎた TOP_N 銘柄だけ買った成績。"""
    tr = [x for x in trades if x and x.get("traded")]
    if not tr:
        return {}
    pos = {d: i for i, d in enumerate(cal)}
    days = sorted({x["_d"] for x in tr})
    events, cur = [], [days[0]]
    for d in days[1:]:
        if pos.get(d, 0) - pos.get(cur[-1], 0) <= 5:
            cur.append(d)
        else:
            events.append(cur); cur = [d]
    events.append(cur)
    ev_out = []
    for ev in events:
        sel = [x for x in tr if ev[0] <= x["_d"] <= ev[-1]]
        r = np.array([x["ret"] for x in sel]) * 100
        ev_out.append({"from": ev[0].strftime("%Y-%m-%d"), "to": ev[-1].strftime("%Y-%m-%d"), "days": len(ev),
                       "trades": len(sel), "win": round((r > 0).mean() * 100), "avg": round(r.mean(), 2)})
    by_day = {}
    for x in tr:
        by_day.setdefault(x["_d"], []).append(x)
    top = [y for xs in by_day.values() for y in sorted(xs, key=lambda z: z["_x"])[:TOP_N]]
    ev_avg = np.array([e["avg"] for e in ev_out])
    return {"events": len(ev_out), "eventsWon": int((ev_avg > 0).sum()),
            "eventAvgMean": round(float(ev_avg.mean()), 2), "eventAvgMedian": round(float(np.median(ev_avg)), 2),
            "eventList": ev_out, f"top{TOP_N}PerDay": summarize(top)}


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

    # 市場全体の状態：TOPIX の3日騰落率・RSI(2)、25日線から-10%以下に離れた銘柄の割合（投げ売りの広がり）
    m_ret3 = (mc / mc.shift(3) - 1) * 100
    md = mc.diff()
    m_rsi2 = (100 - 100 / (1 + md.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
                         / (-md).clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean().replace(0, np.nan))).fillna(100)
    E = pd.DataFrame({tk: pd.Series(a["ext25"], index=a["idx"]) for tk, a in A.items()})
    breadth = ((E <= -10).sum(axis=1) / E.notna().sum(axis=1).replace(0, np.nan) * 100).fillna(0)
    E40 = pd.DataFrame({tk: pd.Series(a["ext40"], index=a["idx"]) for tk, a in A.items()})
    n40 = E40.notna().sum(axis=1).replace(0, np.nan)
    breadth40 = ((E40 <= -10).sum(axis=1) / n40 * 100).fillna(0)
    breadth40_15 = ((E40 <= -15).sum(axis=1) / n40 * 100).fillna(0)
    E10 = pd.DataFrame({tk: pd.Series(a["ext10"], index=a["idx"]) for tk, a in A.items()})
    breadth10 = ((E10 <= -7).sum(axis=1) / E10.notna().sum(axis=1).replace(0, np.nan) * 100).fillna(0)
    for a in A.values():
        a["m_ret3"] = m_ret3.reindex(a["idx"]).to_numpy(float)
        a["m_rsi2"] = m_rsi2.reindex(a["idx"]).to_numpy(float)
        a["breadth"] = breadth.reindex(a["idx"]).to_numpy(float)
        a["breadth40"] = breadth40.reindex(a["idx"]).to_numpy(float)
        a["breadth40_15"] = breadth40_15.reindex(a["idx"]).to_numpy(float)
        a["breadth10"] = breadth10.reindex(a["idx"]).to_numpy(float)
    years = max(1e-9, (len(mc) - 60) / 245)
    mkt_days = {"TOPIX3日で-3%以下": int((m_ret3.iloc[60:] <= -3).sum()),
                "TOPIXのRSI(2)<10": int((m_rsi2.iloc[60:] < 10).sum()),
                "投げ売りの広がり15%以上": int((breadth.iloc[60:] >= 15).sum()),
                "40日線基準の広がり15%以上": int((breadth40.iloc[60:] >= 15).sum()),
                "40日線-15%以下が10%以上": int((breadth40_15.iloc[60:] >= 10).sum()),
                "10日線-7%以下が20%以上": int((breadth10.iloc[60:] >= 20).sum())}
    log("市場の条件を満たした日数（年あたり）:", {k: round(x / years, 1) for k, x in mkt_days.items()})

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
        sig_dates = set()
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
                d = a["idx"][t]
                res["_d"], res["_x"] = d, float(a["ext25"][t])
                trades.append(res)
                sig_dates.add(d)
                up = bool(mkt_up.asof(d)) if len(mkt_up) else False
                by_mkt["up" if up else "down"].append(res)
                by_period.setdefault(f"{d.year}年{'前半' if d.month <= 6 else '後半'}", []).append(res)
                depth = ("50日線乖離 -20%未満" if not ext[t] <= -20 else "-20〜-25%" if ext[t] > -25
                         else "-25〜-30%" if ext[t] > -30 else "-30%以下")
                by_depth.setdefault(depth, []).append(res)
        out_v[vk] = {"label": v["label"], "all": {**summarize(trades), "perMonth": round(len(trades) / months, 1),
                                                  "signalDaysPerYear": round(len(sig_dates) / years, 1)},
                     "byMarket": {"TOPIXが200日線の上": summarize(by_mkt["up"]), "TOPIXが200日線の下": summarize(by_mkt["down"])},
                     "byPeriod": {k: summarize(x) for k, x in sorted(by_period.items())},
                     "byDepth": {k: summarize(x) for k, x in sorted(by_depth.items())}}
        if vk in ROBUST:
            out_v[vk]["robust"] = robustness(trades, mc.index)
        g = out_v[vk]["all"]
        log(f"{v['label']}: {g.get('trades')}回（月{g.get('perMonth')}回・年{g.get('signalDaysPerYear')}日） 勝率{g.get('win')}% 平均{g.get('avg')}% PF{g.get('pf')} 平均{g.get('days')}日")

    out = {"updated": datetime.now(JST).isoformat(timespec="minutes"), "universe": len(A),
           "from": str(mc.index[60].date()), "to": str(mc.index[-1].date()),
           "baseline20d": baseline, "baseline5d": baseline5,
           "marketDaysPerYear": {k: round(x / years, 1) for k, x in mkt_days.items()},
           "note": "手数料・スリッページ・貸借の制約は考慮していない。今の構成銘柄で計算（上場廃止は含まれない）。",
           "variants": out_v, "openSignals": recent[-40:]}
    (DATA / "backtest_oversold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"基準（全銘柄を20日保有）の平均: {baseline}% ／ 5日保有: {baseline5}%")


if __name__ == "__main__":
    main()
