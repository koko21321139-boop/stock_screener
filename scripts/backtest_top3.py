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
さらに、地合い（指数が上昇トレンドか。日本はTOPIX連動ETF、米国はSPY）別にも集計する。

制約（アプリとの違い）:
  - 過去の決算データは取れないので、業績の配点は全銘柄一律5点（中間点）、
    決算前14日以内の除外もしていない
  - 構成銘柄は今のもの（上場廃止などで消えた銘柄は含まれない）
  - 手数料・スリッページ・貸株料は考慮していない

売買ルールは複数（VARIANTS）を同時に計算し、半年ごとの成績も出す。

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
HOLD = 63                                          # 最長保有日数（約3か月、基本ルール）
# 比べる売買ルール：損切り（atr2=ATR×2で3〜8%／atr3=ATR×3で4〜12%／fix8=8%固定）、
# 手仕舞い（target=利確％と最長日数／ma50=終値が50日線を割ったら翌日寄りで売る、最長126日）
VARIANTS = {
    "base":      {"label": "基本：ATR×2損切り・+20%利確・最長3か月", "stop": "atr2", "exit": "target", "tp": 0.20, "hold": 63},
    "short1m":   {"label": "短期：ATR×2損切り・+10%利確・最長1か月", "stop": "atr2", "exit": "target", "tp": 0.10, "hold": 21},
    "short2m":   {"label": "中期：ATR×2損切り・+15%利確・最長2か月", "stop": "atr2", "exit": "target", "tp": 0.15, "hold": 42},
    "wide":      {"label": "損切り広め：ATR×3（4〜12%）・+20%・最長3か月", "stop": "atr3", "exit": "target", "tp": 0.20, "hold": 63},
    "fix8":      {"label": "損切り8%固定・+20%・最長3か月", "stop": "fix8", "exit": "target", "tp": 0.20, "hold": 63},
    "trend":     {"label": "トレンド追従：ATR×2損切り・50日線割れまで保有", "stop": "atr2", "exit": "ma50", "hold": 126},
    "trend8":    {"label": "トレンド追従：8%損切り・50日線割れまで保有", "stop": "fix8", "exit": "ma50", "hold": 126},
}
MAX_HOLD = max(v["hold"] for v in VARIANTS.values())
WAIT = 10                                          # ピボットを超えるのを待つ日数
TARGET = 0.20                                      # 利確 +20%
MIN_TURNOVER = float(getattr(screen, "MIN_TURNOVER", None) or os.environ.get("MIN_TURNOVER") or 1e8)  # 各版の判定スクリプトの設定に合わせる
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
    rng = row["high"] - row["low"]
    close_pos = (c - row["low"]) / rng if rng > 0 else 0.5
    return {
        "close": c, "pivot": row["pivot"], "con": con, "dryUp": dry, "volRatio": vol_ratio,
        # 判定スクリプト（screen.py）と同じ定義
        "vcp": bool(len(con) == 3 and con[0] > con[1] > con[2] and con[2] <= 10 and dry < 0.8
                    and abs(c / row["pivot"] - 1) <= 0.05),
        "breakout": bool(row["pivot"] < c <= row["pivot"] * 1.05 and close_pos >= 0.5 and vol_ratio >= 1.5),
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
def stop_pct(mode: str, atr_pct: float) -> float:
    if mode == "fix8" or pd.isna(atr_pct):
        return 8.0 if mode == "fix8" else 7.0
    if mode == "atr3":
        return float(np.clip(atr_pct * 3, 4, 12))
    return float(np.clip(atr_pct * 2, 3, 8))


def entry_of(a: dict, t: int, pivot: float):
    """買いの約定（日付位置と価格）。約定しなければ (None, None)。"""
    n = len(a["close"])
    if a["close"][t] >= pivot:                           # すでにピボット超え：翌日の寄り付きで買う
        return (t + 1, float(a["open"][t + 1])) if t + 1 < n else (None, None)
    for k in range(t + 1, min(t + 1 + WAIT, n)):        # ピボット超えを10日まで待つ（逆指値買い）
        if a["high"][k] >= pivot:
            return k, float(max(a["open"][k], pivot))
    return None, None


def simulate(a: dict, t: int, pivot: float, atr_pct: float, v: dict) -> dict | None:
    n = len(a["close"])
    ei, entry = entry_of(a, t, pivot)
    if ei is None:
        return {"traded": False}
    if ei + v["hold"] > n - 1:
        return None                                      # 結果がまだ出ていない
    sp = stop_pct(v["stop"], atr_pct)
    stop = entry * (1 - sp / 100)
    target = entry * (1 + v["tp"]) if v["exit"] == "target" else None
    last = ei + v["hold"]
    k = ei
    while k <= last:
        lo, hi, op = a["low"][k], a["high"][k], a["open"][k]
        if lo <= stop:                                   # 同じ日に両方なら損切りを優先（保守的）
            ex, why = (min(stop, op) if k > ei else stop), "stop"
            break
        if target is not None and hi >= target:
            ex, why = (max(target, op) if k > ei else target), "target"
            break
        if v["exit"] == "ma50" and k > ei and a["close"][k] < a["ma50"][k] and k + 1 < n:
            k += 1                                        # 50日線割れ：翌日の寄り付きで売る
            ex, why = float(a["open"][k]), "ma50"
            break
        k += 1
    else:
        k = last
        ex, why = float(a["close"][last]), "time"
    ret = ex / entry - 1
    return {"traded": True, "ret": ret, "R": ret / (sp / 100), "why": why, "days": k - ei}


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

    P, A = {}, {}
    for tk in tickers:
        df = prices.get(tk)
        if df is None or df.empty:
            continue
        p = prepare(df, mc)
        if p is not None:
            P[tk] = p
            A[tk] = {k: p[k].to_numpy(dtype=float) for k in ["open", "high", "low", "close", "ma50"]}
    log(f"計算できた銘柄 {len(P)}")
    if len(P) < len(tickers) * 0.5:
        sys.exit("株価の取得に失敗した銘柄が多すぎます。時間をおいて再実行してください。")

    dates = mc.index[260: len(mc) - MAX_HOLD - WAIT: STEP]
    GK = ["top3", "top1", "eligible", "ttpass"]
    res = {vk: {g: [] for g in GK} for vk in VARIANTS}       # ルール別・グループ別の取引結果
    sig = {g: 0 for g in GK}
    buckets = {vk: [] for vk in VARIANTS}                     # (点数, 結果)
    period = {vk: {} for vk in VARIANTS}                      # 半年ごと：{期間: {グループ: [結果]}}
    by_mkt = {vk: {"up": [], "notup": []} for vk in VARIANTS}
    mkt_n = {"up": 0, "notup": 0}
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

        half = f"{d.year}年{'前半' if d.month <= 6 else '後半'}"

        def add(group, x, k=None):
            for vk, v in VARIANTS.items():
                r = simulate(A[x["tk"]], x["t"], x["pivot"], x["atrPct"], v)
                res[vk][group].append(r)
                period[vk].setdefault(half, {g: [] for g in GK})[group].append(r)
                if group == "eligible":
                    buckets[vk].append((x["score"], r))
                if group == "top3":
                    by_mkt[vk]["up" if up else "notup"].append(r)
                if group == "top3" and vk == "base":
                    picks_log.append({"date": d.strftime("%Y-%m-%d"), "code": x["tk"].replace(SUFFIX, "") if SUFFIX else x["tk"],
                                      "score": x["score"], "rank": k + 1, "marketUp": up,
                                      "result": None if not r or not r.get("traded") else
                                      {"ret": round(r["ret"] * 100, 1), "exit": r["why"]}})
            sig[group] += 1

        for x in passers:
            add("ttpass", x)
        for k, x in enumerate(elig):
            add("eligible", x)
            if k < 3:
                add("top3", x, k)
                mkt_n["up" if up else "notup"] += 1
            if k == 0:
                add("top1", x, k)

    def by_score(bs):
        if not bs:
            return []
        sc = pd.Series([b[0] for b in bs])
        edges = [-1] + sc.quantile([0.2, 0.4, 0.6, 0.8]).tolist() + [101]
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [b[1] for b in bs if lo < b[0] <= hi]
            out.append({"range": f"{max(lo, 0):.0f}〜{min(hi, 100):.0f}点", **summarize(sel, len(sel))})
        return out

    variants = {}
    for vk, v in VARIANTS.items():
        variants[vk] = {
            "label": v["label"],
            "groups": {g: summarize(res[vk][g], sig[g]) for g in GK},
            "byScore": by_score(buckets[vk]),
            "byMarket": {m: summarize(by_mkt[vk][m], mkt_n[m]) for m in ["up", "notup"]},
            "byPeriod": {h: {g: summarize(x[g], len(x[g])) for g in ["top3", "eligible", "ttpass"]}
                         for h, x in sorted(period[vk].items())},
        }
    out = {
        "updated": datetime.now(JST).isoformat(timespec="minutes"),
        "from": dates[0].strftime("%Y-%m-%d") if len(dates) else None,
        "to": dates[-1].strftime("%Y-%m-%d") if len(dates) else None,
        "dates": len(dates), "universe": len(P), "market": MARKET,
        "rules": {"entry": "ピボットで買い（すでに超えていれば翌日寄り付き、手前なら10日以内に超えたら）",
                  "note": "業績は一律5点・決算前除外なし。手数料・スリッページ考慮なし。今の構成銘柄で計算。"},
        "variants": variants,
        # 互換：基本ルールの結果を従来の場所にも置く
        "groups": variants["base"]["groups"], "byScore": variants["base"]["byScore"],
        "byMarket": variants["base"]["byMarket"],
        "recentPicks": picks_log[-60:],
    }
    (DATA / "backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for vk, v in variants.items():
        g = v["groups"]
        log(f"{v['label']}: トップ3 期待値{g['top3'].get('expR')} 勝率{g['top3'].get('win')}% ／ 候補全体 {g['eligible'].get('expR')} ／ 通過全体 {g['ttpass'].get('expR')}")


if __name__ == "__main__":
    main()
