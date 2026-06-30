"""
Forecast June hour-by-hour, per branch.

For each branch:
  1. Send ALL of the branch's group names to the API (gruppa=[...])
  2. Aggregate Mar-May hourly data (incoming + workload)
  3. Train a GBM (calendar + Fourier seasonality)
  4. Predict June 1-30 hour by hour: call count and required operators
  5. Save the result to predictions.json

Run:  KONTAKT_API_TOKEN=... python3 train_predict.py
"""
import json, os, time
from collections import defaultdict
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

API_BASE = "http://api.auto-sov.kontaktmarkazi.uz"
# Read the API token from the environment (never hardcode secrets)
TOKEN = os.environ.get("KONTAKT_API_TOKEN", "")
USABLE_MIN = 50

TRAIN_FROM = "2026-03-01"
TRAIN_TO   = "2026-05-31"
PRED_FROM  = "2026-06-01"
PRED_TO    = "2026-06-30"


def dur_to_min(s):
    if not isinstance(s, str) or not s:
        return np.nan
    p = [float(x) for x in s.split(":")]
    if len(p) == 3:
        return p[0] * 60 + p[1] + p[2] / 60
    if len(p) == 2:
        return p[0] + p[1] / 60
    return np.nan


def fetch(date_from, date_to, groups, retries=3):
    for i in range(retries):
        try:
            r = requests.post(
                f"{API_BASE}/reports/PeriodReportBy-groupHourly",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"date_from": date_from, "date_to": date_to, "gruppa": groups},
                timeout=180,
            )
            r.raise_for_status()
            return r.json().get("rows", [])
        except Exception as e:
            print(f"    retry {i+1}/{retries}: {e}")
            time.sleep(3)
    return []


def make_features(idx):
    f = pd.DataFrame(index=idx)
    h = idx.hour.values
    dow = idx.dayofweek.values
    f["hour"] = h
    f["dow"] = dow
    f["is_weekend"] = (dow >= 5).astype(int)
    f["trend"] = (idx - idx[0]).total_seconds().values / 86400.0
    for k in range(1, 5):
        f[f"sin_d{k}"] = np.sin(2 * np.pi * k * h / 24)
        f[f"cos_d{k}"] = np.cos(2 * np.pi * k * h / 24)
    dowh = dow + h / 24.0
    for k in range(1, 4):
        f[f"sin_w{k}"] = np.sin(2 * np.pi * k * dowh / 7)
        f[f"cos_w{k}"] = np.cos(2 * np.pi * k * dowh / 7)
    return f


def fit_gbm(X, y_log):
    m = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=6,
        l2_regularization=1.0, random_state=0,
    )
    m.fit(X, y_log)
    return m


def aggregate_hourly(rows):
    """Sum branch metrics per hour.

    - demand = served_total + missed_calls   (calls offered to agents — what we must staff for)
    - served = served_total                  (answered; used for the AHT profile)
    - tcd    = total_call_duration (minutes) (served talk time; outbound fallback)
    """
    agg = defaultdict(lambda: {"demand": 0.0, "served": 0.0, "tcd": 0.0})
    for r in rows:
        ts = r["stat_datetime"]
        st = r.get("served_total") or 0
        ms = r.get("missed_calls") or 0
        agg[ts]["demand"] += st + ms
        agg[ts]["served"] += st
        cm = dur_to_min(r.get("total_call_duration"))
        if not np.isnan(cm):
            agg[ts]["tcd"] += cm
    if not agg:
        return pd.DataFrame()
    return pd.DataFrame(
        [{"ts": pd.Timestamp(k), **v} for k, v in agg.items()]
    ).set_index("ts").sort_index()


def aht_profile(ser):
    """Average handle time (min/call) per hour-of-day, from served talk time.

    Stable assumption (not forecast). Falls back to the overall mean for hours
    with no served calls. Returns (dict hour->aht, overall_aht).
    """
    hod = ser.index.hour
    tcd_by = ser["tcd"].groupby(hod).sum()
    srv_by = ser["served"].groupby(hod).sum()
    overall = ser["tcd"].sum() / max(ser["served"].sum(), 1)
    prof = {}
    for h in range(24):
        s = srv_by.get(h, 0)
        prof[h] = (tcd_by.get(h, 0) / s) if s > 0 else overall
    return prof, overall


def calibrated_band(y, X_all, X_fut, n_folds=3, fold_h=24 * 7):
    """Point forecast + 80% band sized from rolling-backtest log residuals.

    Returns (point, low, high) workload arrays for X_fut. If there is not
    enough history to backtest, the band collapses to the point forecast.
    """
    resid = []
    starts = [y.index.max() + pd.Timedelta(hours=1) - pd.Timedelta(days=7 * k)
              for k in range(n_folds, 0, -1)]
    for fs in starts:
        tr = y[y.index < fs]
        te = pd.date_range(fs, periods=fold_h, freq="h")
        te = te[te <= y.index.max()]
        if len(tr) < 24 * 14 or len(te) == 0:
            continue
        m = fit_gbm(X_all.loc[tr.index], np.log1p(tr.values))
        resid.extend(np.log1p(y.reindex(te).values) - m.predict(X_all.loc[te]))

    plog = fit_gbm(X_all, np.log1p(y.values)).predict(X_fut)
    point = np.maximum(np.expm1(plog), 0)
    if len(resid) < fold_h:
        return point, point.copy(), point.copy()
    qlo, qhi = np.quantile(resid, [0.10, 0.90])
    low = np.maximum(np.expm1(plog + qlo), 0)
    high = np.maximum(np.expm1(plog + qhi), 0)
    return point, low, high


def main():
    groups_meta = json.load(open("branches.json"))
    branches = defaultdict(list)
    for g in groups_meta:
        branches[g["branch"]].append(g["name"])

    fut_idx = pd.date_range(f"{PRED_FROM} 00:00", f"{PRED_TO} 23:00", freq="h")
    X_fut = make_features(fut_idx)

    result = {"generated_at": pd.Timestamp.now().isoformat(),
              "train_from": TRAIN_FROM, "train_to": TRAIN_TO,
              "pred_from": PRED_FROM, "pred_to": PRED_TO,
              "usable_min": USABLE_MIN, "branches": {}}

    for branch, names in branches.items():
        print(f"\n[{branch}] {len(names)} groups...")
        rows = fetch(TRAIN_FROM, TRAIN_TO, names)
        ser = aggregate_hourly(rows)
        if ser.empty or len(ser) < 24 * 7:
            print(f"    not enough data ({0 if ser.empty else len(ser)} hours) - skipped")
            continue

        # full hourly grid; observed-hour count, then fill missing hours with 0
        full = pd.date_range(ser.index.min().normalize(),
                             ser.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
        ser = ser.reindex(full)
        train_hours = int(ser["demand"].notna().sum())
        ser = ser.fillna(0.0)
        X_all = make_features(ser.index)

        # AHT (min/call): forecast with a GBM on hours that had served calls;
        # fall back to the hour-of-day profile if there is too little signal.
        aht_hourly = ser["tcd"] / ser["served"].replace(0, np.nan)
        aht_mask = (aht_hourly.notna() & (ser["served"] > 0)).values
        if aht_mask.sum() >= 24 * 7:
            aht_mdl = fit_gbm(X_all[aht_mask], np.log1p(aht_hourly.values[aht_mask]))
            aht_fut = np.clip(np.expm1(aht_mdl.predict(X_fut)), 0.5, 30.0)
        else:
            prof, _ = aht_profile(ser)
            aht_fut = np.array([prof[h] for h in fut_idx.hour])

        if ser["demand"].sum() < 24:
            # outbound / no inbound demand -> forecast served talk minutes directly
            mode = "outbound"
            cm_pt, cm_lo, cm_hi = calibrated_band(ser["tcd"], X_all, X_fut)
            calls = np.zeros(len(fut_idx), dtype=int)
        else:
            # inbound -> forecast demand (calls to handle), workload = demand x AHT
            mode = "demand"
            dem, dem_lo, dem_hi = calibrated_band(ser["demand"], X_all, X_fut)
            calls = np.round(dem).astype(int)
            cm_pt, cm_lo, cm_hi = dem * aht_fut, dem_lo * aht_fut, dem_hi * aht_fut

        operators      = np.ceil(cm_pt / USABLE_MIN).astype(int)
        operators_low  = np.ceil(cm_lo / USABLE_MIN).astype(int)
        operators_high = np.ceil(cm_hi / USABLE_MIN).astype(int)

        hours = [
            {"datetime": ts.strftime("%Y-%m-%dT%H:00:00"),
             "calls": int(c), "operators": int(o),
             "operators_low": int(lo), "operators_high": int(hi)}
            for ts, c, o, lo, hi in zip(fut_idx, calls, operators, operators_low, operators_high)
        ]
        result["branches"][branch] = {
            "groups": names,
            "train_hours": train_hours,
            "total_calls": int(calls.sum()),
            "avg_operators": round(float(operators.mean()), 1),
            "peak_operators": int(operators.max()),
            "peak_operators_high": int(operators_high.max()),
            "hours": hours,
        }
        print(f"    OK [{mode}] - June calls: {int(calls.sum())}, "
              f"avg op: {operators.mean():.1f}, peak: {operators.max()}, "
              f"peak(high): {operators_high.max()}")

    json.dump(result, open("predictions.json", "w"), ensure_ascii=False)
    print(f"\nSaved: predictions.json | branches: {len(result['branches'])}")


if __name__ == "__main__":
    main()
