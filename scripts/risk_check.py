"""銘柄どうしの連動と下落の大きさを計算する。
定義は gs-quant (timeseries/econometrics.py) に合わせる:
  収益率=単純収益率 / 年率ボラ=日次の標本標準偏差×sqrt(252) / 最大下落率=価格÷それまでの高値-1 の最小値
相関は日米の取引時間のずれを避けるため週次で計算する。通貨は各市場の現地通貨のまま。
"""
import json, datetime as dt
import numpy as np, pandas as pd

GROUPS = {
    "日本・半導体ロボ": ["285A.T", "4062.T", "7012.T", "6324.T"],
    "日本・医療": ["4519.T", "4894.T", "8086.T"],
    "米国・AI創薬": ["ABCL", "ABSI", "RLAY", "RXRX", "SDGR"],
    "米国・脳の薬": ["ARWR", "DNLI", "ALEC", "LLY"],
}
PROXY = "SMH"  # AI・半導体の動きの代わりに使う米国のETF
STOCKS = [t for g in GROUPS.values() for t in g]


SAFE = ["4519.T", "8086.T", "LLY"]


def basket(px: pd.DataFrame, share=0.4, limit=0.10) -> dict:
    """値動きの大きい銘柄を毎日均等に持つ枠。枠以外は値動きゼロと仮定する。"""
    cols = [t for t in STOCKS if t not in SAFE and t in px]
    r = px[cols].ffill(limit=5).pct_change(fill_method=None).mean(axis=1).fillna(0)
    v = (1 + r).cumprod()
    dd = v / v.cummax() - 1
    need = -limit / share
    hits, inside = [], False
    for d, x in dd.items():
        if not inside and x <= need:
            hits.append(str(d.date())); inside = True
        elif x == 0:
            inside = False
    return {"n": len(cols), "max_dd_pct": round(float(dd.min() * 100), 1),
            "now_dd_pct": round(float(dd.iloc[-1] * 100), 1),
            "trigger_drop_pct": round(need * 100, 1), "trigger_dates": hits,
            "worst_20d_pct": round(float(v.pct_change(20).min() * 100), 1)}


def analyze(px: pd.DataFrame) -> dict:
    px = px.sort_index()
    weekly = px.ffill(limit=5).resample("W-FRI").last()
    wr = weekly.pct_change(fill_method=None)
    corr = wr.corr(min_periods=40)
    bad = wr[PROXY][wr[PROXY] <= wr[PROXY].quantile(0.10)].index
    good = wr.index.difference(bad)
    stocks = {}
    for t in px.columns:
        p = px[t].dropna()
        if len(p) < 60:
            continue
        r = p.pct_change().dropna()
        b = wr.loc[bad, t].dropna()
        stocks[t] = {
            "worst_day": [str(r.idxmin().date()), round(float(r.min() * 100), 1)],
            "peak": [str(p.idxmax().date()), round(float(p.max()), 1)], "last": round(float(p.iloc[-1]), 1),
            "from": str(p.index[0].date()), "to": str(p.index[-1].date()),
            "vol_pct": round(float(r.std() * np.sqrt(252) * 100), 1),
            "max_dd_pct": round(float((p / p.expanding().max() - 1).min() * 100), 1),
            "now_dd_pct": round(float((p.iloc[-1] / p.max() - 1) * 100), 1),
            "corr_proxy": None if pd.isna(corr.loc[t, PROXY]) else round(float(corr.loc[t, PROXY]), 2),
            "bad_week_mean_pct": round(float(b.mean() * 100), 1) if len(b) >= 5 else None,
            "bad_week_n": int(len(b)),
            "other_week_mean_pct": round(float(wr.loc[good, t].dropna().mean() * 100), 1),
        }

    def mean_corr(a, b):
        v = [corr.loc[x, y] for x in a for y in b if x != y and x in corr and y in corr]
        v = [float(x) for x in v if not pd.isna(x)]
        return round(sum(v) / len(v), 2) if v else None

    names = list(GROUPS)
    return {
        "basket": basket(px), "proxy": PROXY, "bad_weeks": len(bad), "stocks": stocks,
        "group_corr": {a: {b: mean_corr(GROUPS[a], GROUPS[b]) for b in names} for a in names},
        "missing": [t for t in STOCKS + [PROXY] if t not in stocks],
    }


def main():
    import yfinance as yf
    px = yf.download(STOCKS + [PROXY], period="3y", interval="1d", auto_adjust=True, progress=False)["Close"]
    out = analyze(px)
    out["updated"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="minutes")
    with open("data/risk.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
