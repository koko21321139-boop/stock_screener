"""
地合い回復の合図（オニールのフォロースルーデー）を判定する

考え方（オニール／IBD）:
  1. 指数が調整（直近の高値から5%以上下落）して安値をつける
  2. 安値の後、最初に上昇した日が「反発の試み1日目」
     （その後、安値を下回ったら試みは失敗で、数え直し）
  3. 反発の試み4日目以降に、指数が +1.2% 以上上昇し、出来高が前日を上回った日
     ＝ フォロースルーデー（新規の買いを再開してよい合図）
  4. その後に売り抜け日（-0.2%以上の下落＋出来高増）が重なると、合図は弱まる

指数ごとの結果を data/market_signal.json に保存する。
対象の指数は環境変数 SIGNAL_TICKERS で指定（例 "SPY:S&P500（SPY）,QQQ:NASDAQ100（QQQ）"）。
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JST = timezone(timedelta(hours=9))

TICKERS = [x.split(":", 1) for x in os.environ.get("SIGNAL_TICKERS", "1306.T:TOPIX（1306）").split(",")]
LOOKBACK = 60          # 安値を探す期間（営業日）
MIN_DEPTH = 0.05       # 調整とみなす下落率（直近高値から5%以上）
FTD_GAIN = 0.012       # フォロースルーデーの上昇率
FTD_FROM_DAY = 4       # 反発の試み何日目から有効か
FRESH_DAYS = 25        # フォロースルーデーを「最近の合図」として扱う日数
DIST_DROP = 0.002      # 売り抜け日の下落率


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fetch(ticker: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            df = yf.download(ticker, period="1y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close"])
            if len(df) > LOOKBACK + 10:
                return df
        except Exception as e:
            log("download error:", ticker, e)
        time.sleep(20 * (attempt + 1))
    return None


def analyze(df: pd.DataFrame) -> dict:
    c, v = df["Close"], df["Volume"]
    chg = c.pct_change()
    n = len(c)
    d = lambda i: c.index[i].strftime("%Y-%m-%d")
    ma50, ma200 = c.rolling(50).mean(), c.rolling(200).mean()
    base = {"close": round(float(c.iloc[-1]), 2), "chg": round(float(chg.iloc[-1]) * 100, 2),
            "asof": d(n - 1), "above50": bool(c.iloc[-1] > ma50.iloc[-1]),
            "above200": bool(c.iloc[-1] > ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else None}

    # 直近 LOOKBACK 日の最安値（＝反発の試みの起点）
    start = n - LOOKBACK
    li = start + int(c.iloc[start:].values.argmin())
    low = float(c.iloc[li])
    prior_high = float(c.iloc[max(0, li - LOOKBACK): li + 1].max())
    depth = prior_high / low - 1
    base.update({"low": round(low, 2), "lowDate": d(li), "depth": round(depth * 100, 1)})

    if depth < MIN_DEPTH:
        return {**base, "state": "no_correction",
                "label": "調整なし（直近の下げが5%未満）",
                "detail": "大きな調整が起きていないため、フォロースルーデーの判定は対象外です。地合いの判定（50日線・200日線）をそのまま使ってください。"}

    # 反発の試み1日目：安値の後、最初に終値が前日を上回った日
    day1 = next((i for i in range(li + 1, n) if c.iloc[i] > c.iloc[i - 1]), None)
    if day1 is None:
        return {**base, "state": "falling", "label": "下落中（反発の試みはまだ）",
                "detail": f"{d(li)}の安値（高値から-{depth * 100:.1f}%）の後、まだ上昇した日がありません。新規の買いは控える局面です。"}

    attempt_day = n - day1                               # 今日が反発の試み何日目か
    ftd = None
    for i in range(day1 + FTD_FROM_DAY - 1, n):
        if chg.iloc[i] >= FTD_GAIN and v.iloc[i] > v.iloc[i - 1]:
            ftd = i
            break

    if ftd is None:
        hint = ("フォロースルーデーは4〜7日目に出ることが多く、" if attempt_day <= 10
                else "反発の試みが長引いているのに合図が出ておらず、力強さに欠けます。")
        return {**base, "state": "attempt", "attemptDay": attempt_day, "day1": d(day1),
                "label": f"反発の試み {attempt_day}日目（フォロースルーデー待ち）",
                "detail": f"{d(li)}の安値から反発中です。{hint}"
                          f"4日目以降に+{FTD_GAIN * 100:.1f}%以上の上昇と出来高増がそろえば合図点灯です。"
                          f"{d(li)}の安値（{low:,.2f}）を割ると、試みは失敗で数え直しになります。"}

    # フォロースルーデー点灯後：売り抜け日を数える
    dist = sum(1 for i in range(ftd + 1, n) if chg.iloc[i] <= -DIST_DROP and v.iloc[i] > v.iloc[i - 1])
    since = n - 1 - ftd
    fresh = since <= FRESH_DAYS
    res = {**base, "state": "ftd", "ftdDate": d(ftd), "ftdGain": round(float(chg.iloc[ftd]) * 100, 2),
           "ftdDay": ftd - day1 + 1, "daysSince": since, "distAfter": dist, "fresh": fresh}
    if dist >= 4:
        res.update(label=f"フォロースルーデー（{d(ftd)}）の後に売り抜けが増加",
                   detail=f"合図の後に売り抜け日が{dist}日あり、上昇の力が弱まっています。新規の買いは慎重に、損切りを厳格に。")
    elif fresh:
        res.update(label=f"フォロースルーデー点灯（{d(ftd)}、+{res['ftdGain']}%）",
                   detail=f"反発の試み{res['ftdDay']}日目に出た合図です（{since}営業日前）。オニールは、ここから主導株のブレイクを少しずつ買い始めることを勧めています。"
                          "合図の後に失敗することもあるので、最初は少額から。")
    else:
        res.update(label=f"フォロースルーデー（{d(ftd)}）から{since}営業日経過",
                   detail="合図から時間がたっています。今の地合いは50日線・200日線の判定を優先してください。")
    return res


def main():
    out = {"updated": datetime.now(JST).isoformat(timespec="minutes"), "indices": []}
    for tk, name in TICKERS:
        df = fetch(tk.strip())
        if df is None:
            log("取得失敗:", tk)
            continue
        out["indices"].append({"ticker": tk.strip(), "name": name.strip(), **analyze(df)})
    if not out["indices"]:
        sys.exit("指数のデータが取得できませんでした")
    # 総合：どれか1つでも最近の合図が点灯していれば「点灯」
    states = [x["state"] for x in out["indices"]]
    if any(x["state"] == "ftd" and x.get("fresh") and x.get("distAfter", 0) < 4 for x in out["indices"]):
        out["overall"] = "go"
    elif "attempt" in states:
        out["overall"] = "attempt"
    elif "falling" in states:
        out["overall"] = "wait"
    else:
        out["overall"] = "neutral"
    (DATA / "market_signal.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
