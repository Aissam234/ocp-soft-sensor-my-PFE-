"""Test live predictions through the Flask API + validate the saved models in isolation."""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from advanced_ensemble_v7 import engineer, BASE_UI, BASE_DAILY

BASE_URL = "http://localhost:5000"

print("=" * 55)
print("  LIVE API PREDICTION TESTS")
print("=" * 55)

# Typical healthy operating inputs
healthy_inputs = {
    "T 1 Entrante de gaz catalyseur": 410.0,
    "T 2 Entrante gaz catalyseur":   431.0,
    "T 4 Entrante de gaz catalyseur": 392.0,
    "P 1 Entrante de gaz catalyseur": 2537.0,
    "P 2 Entrante de gaz catalyseur": 2171.0,
    "P 3 Entrante de gaz catalyseur": 1841.0,
    "P4 Entrante de gaz catalyseur":  462.0,
    "DP_total":     375.0,
    "DP_lit_1":     132.0,
    "DP_lit_2":      99.0,
    "DP_lit_3":      81.8,
    "Cadence":       12.8,
    "Débit d'air": 150159.0,
    "RPM turbine":   9113.0,
}

# Low-conversion inputs (out-of-range sensors)
bad_inputs = {**healthy_inputs,
    "T 1 Entrante de gaz catalyseur": 395.0,
    "Cadence": 8.0,
    "Débit d'air": 80000.0,
}

for label, inputs in [("HEALTHY (median sensors)", healthy_inputs),
                       ("STRESSED (out-of-range)",  bad_inputs)]:
    print(f"\n  ── {label} ──")
    for model in ["6h", "daily"]:
        payload = {"model": model, "inputs": inputs}
        try:
            r = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
            d = r.json()
            if "error" in d:
                print(f"    {model}: ERROR — {d['error']}")
            else:
                pred   = d["prediction"]
                status = d["insights"]["status"]
                issues = len(d["insights"].get("issues", []))
                ok     = "OK" if 90 < pred <= 100 else "INVALID"
                print(f"    {model}: {pred:.4f}%  [{status}]  {issues} issue(s)  [{ok}]")
        except Exception as e:
            print(f"    {model}: FAILED — {e}")

# Validate saved model outputs directly (no API)
print("\n" + "=" * 55)
print("  SAVED MODEL VALIDATION (direct inference)")
print("=" * 55)

from xgboost import XGBRegressor
import lightgbm as lgb

TARGET = "Taux_conv_global"

for mode, feat_file, data_file, xf, lf, is_6h, tmin in [
    ("6h",    "xgboost_soft_sensor_features.json", "result_book2_clean.xlsx",
     "xgboost_soft_sensor.json", "lgbm_6h.txt",    True,  98.0),
    ("Daily", "xgboost_daily_features.json",        "xgboost_training_data.xlsx",
     "xgboost_daily.json",       "lgbm_daily.txt",  True,  99.0),
]:
    fm   = json.load(open(os.path.join(ROOT, feat_file), encoding="utf-8"))
    sel  = fm["selected"]
    lo   = fm.get("logit_lo")

    df = pd.read_excel(os.path.join(ROOT, data_file))
    for c in df.columns:
        if c != "Date": df[c] = pd.to_numeric(df[c], errors="coerce")
    base = BASE_UI if is_6h else BASE_DAILY
    avail = [c for c in base if c in df.columns]
    df = df[df[TARGET] >= tmin].dropna(subset=avail).copy()
    df = engineer(df, is_6h=is_6h)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for f in sel:
        if f not in df.columns: df[f] = 0.0
    X = df[sel].fillna(df[sel].median())
    y = df[TARGET].values

    # Sample 5 random rows for spot-check
    idx = np.random.RandomState(99).choice(len(X), 5, replace=False)
    X_s = X.iloc[idx]
    y_s = y[idx]

    # XGBoost
    xgb_m = XGBRegressor(); xgb_m.load_model(os.path.join(ROOT, xf))
    p_xgb = xgb_m.predict(X_s)
    if lo is not None:
        p_xgb = 1/(1+np.exp(-p_xgb)) * (100-lo) + lo
    p_xgb = np.clip(p_xgb, 90, 100)

    # LGBM
    bst  = lgb.Booster(model_file=os.path.join(ROOT, lf))
    p_lgbm = bst.predict(X_s.values)
    if lo is not None:
        p_lgbm = 1/(1+np.exp(-p_lgbm)) * (100-lo) + lo
    p_lgbm = np.clip(p_lgbm, 90, 100)

    print(f"\n  {mode} model  (logit_lo={lo})  — spot check 5 rows:")
    print(f"  {'Row':<5} {'y_true':>8} {'XGB pred':>10} {'LGBM pred':>11} {'|XGB-y|':>9} {'|LGBM-y|':>9}")
    print("  " + "─" * 54)
    for i in range(5):
        print(f"  {idx[i]:<5} {y_s[i]:>8.4f}% {p_xgb[i]:>10.4f}% {p_lgbm[i]:>11.4f}%  {abs(y_s[i]-p_xgb[i]):>8.5f}%  {abs(y_s[i]-p_lgbm[i]):>8.5f}%")

    overall_xgb  = np.mean(np.abs(y - np.clip(
        (1/(1+np.exp(-xgb_m.predict(X)))*(100-lo)+lo if lo else xgb_m.predict(X)), 90, 100) - y))
    print(f"  Full dataset XGB  MAE = {np.mean(np.abs(np.clip((1/(1+np.exp(-xgb_m.predict(X)))*(100-lo)+lo if lo else xgb_m.predict(X)),90,100)-y)):.5f}%")
    print(f"  Full dataset LGBM MAE = {np.mean(np.abs(np.clip((1/(1+np.exp(-bst.predict(X.values)))*(100-lo)+lo if lo else bst.predict(X.values)),90,100)-y)):.5f}%")

print("\n" + "=" * 55)
print("  ALL VALIDATION CHECKS COMPLETE")
print("=" * 55)
