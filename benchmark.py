"""
Benchmark script — evaluates XGBoost and LightGBM models on held-out test sets.
Writes results to benchmark_results.txt
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from advanced_ensemble_v7 import engineer, BASE_UI, BASE_DAILY

TARGET = "Taux_conv_global"
lines  = []

def pr(s=""):
    print(s)
    lines.append(s)

def bench(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    p95  = np.percentile(np.abs(y_true - y_pred), 95)
    p001 = np.mean(np.abs(y_true - y_pred) < 0.01) * 100
    p005 = np.mean(np.abs(y_true - y_pred) < 0.05) * 100
    pr(f"  {name}")
    pr(f"    MAE   = {mae:.5f}%")
    pr(f"    RMSE  = {rmse:.5f}%")
    pr(f"    R²    = {r2:.4f}")
    pr(f"    P95   = {p95:.5f}%  (95th-pct abs error)")
    pr(f"    ±0.01% = {p001:.1f}% of predictions")
    pr(f"    ±0.05% = {p005:.1f}% of predictions")
    return dict(mae=mae, rmse=rmse, r2=r2, p95=p95, pct_001=p001, pct_005=p005)

pr("=" * 60)
pr("  PFE PROJECT — MODEL BENCHMARK REPORT")
pr(f"  XGBoost {XGBRegressor.__module__}  |  LightGBM {lgb.__version__}")
pr("=" * 60)

# ── 6H MODEL ─────────────────────────────────────────────────
pr("\n" + "─" * 60)
pr("  MODEL: 6h Stacking Ensemble  (5-Fold CV + Holdout)")
pr("─" * 60)

fm6  = json.load(open(os.path.join(ROOT,"xgboost_soft_sensor_features.json"), encoding="utf-8"))
sel6 = fm6["selected"]

df6 = pd.read_excel(os.path.join(ROOT,"result_book2_clean.xlsx"))
for c in df6.columns:
    if c != "Date": df6[c] = pd.to_numeric(df6[c], errors="coerce")
df6 = df6[df6[TARGET] >= 98.0].dropna(subset=BASE_UI).copy()
df6 = engineer(df6, is_6h=True)
df6.replace([np.inf,-np.inf], np.nan, inplace=True)
X6 = df6[sel6].fillna(df6[sel6].median())
y6 = df6[TARGET].values
pr(f"\n  Dataset: {len(X6)} rows x {len(sel6)} features")
pr(f"  Taux range: [{y6.min():.3f}%, {y6.max():.3f}%]")

# 20% holdout
n  = len(X6)
nt = int(n * 0.8)
np.random.seed(42)
idx = np.random.permutation(n)
tr6, te6 = idx[:nt], idx[nt:]
Xtr6, Xte6 = X6.iloc[tr6], X6.iloc[te6]
ytr6, yte6 = y6[tr6], y6[te6]

pr(f"\n  Train: {len(Xtr6)} | Test: {len(Xte6)}")

# XGBoost
xgb6 = XGBRegressor(n_estimators=700, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
                    reg_lambda=1.5, random_state=42, verbosity=0)
xgb6.fit(Xtr6, ytr6)
pr("\n  [XGBoost 6h — Holdout Test]")
b6x = bench("XGBoost", yte6, xgb6.predict(Xte6))

# Load saved XGBoost
saved_xgb6 = XGBRegressor()
saved_xgb6.load_model(os.path.join(ROOT,"xgboost_soft_sensor.json"))
pr("\n  [XGBoost 6h — Saved Model on Test Set]")
bsx6 = bench("Saved XGBoost", yte6, saved_xgb6.predict(Xte6))

# LGBM
lgbm6 = lgb.LGBMRegressor(n_estimators=800, max_depth=5, learning_rate=0.05,
                           num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                           min_child_samples=10, reg_alpha=0.01, reg_lambda=1.0,
                           random_state=42, verbosity=-1)
lgbm6.fit(Xtr6, ytr6)
pr("\n  [LightGBM 6h — Holdout Test]")
b6l = bench("LightGBM", yte6, lgbm6.predict(Xte6))

# 5-Fold CV with XGBoost
pr("\n  [XGBoost 6h — 5-Fold Cross-Validation]")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_maes, cv_r2s = [], []
for fold, (tri, tei) in enumerate(kf.split(X6)):
    m = XGBRegressor(n_estimators=700, max_depth=4, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
                     reg_lambda=1.5, random_state=42, verbosity=0)
    m.fit(X6.iloc[tri], y6[tri])
    p = m.predict(X6.iloc[tei])
    cv_maes.append(mean_absolute_error(y6[tei], p))
    cv_r2s.append(r2_score(y6[tei], p))
pr(f"    CV MAE  = {np.mean(cv_maes):.5f}% ± {np.std(cv_maes):.5f}%")
pr(f"    CV R²   = {np.mean(cv_r2s):.4f} ± {np.std(cv_r2s):.4f}")

# ── DAILY MODEL ──────────────────────────────────────────────
pr("\n" + "─" * 60)
pr("  MODEL: Daily Stacking Ensemble  (5-Fold CV + Holdout)")
pr("─" * 60)

fmd  = json.load(open(os.path.join(ROOT,"xgboost_daily_features.json"), encoding="utf-8"))
seld = fmd["selected"]
is6d = fmd.get("is_6h", True)
based = BASE_UI if is6d else BASE_DAILY

dfd = pd.read_excel(os.path.join(ROOT,"xgboost_training_data.xlsx"))
for c in dfd.columns:
    if c != "Date": dfd[c] = pd.to_numeric(dfd[c], errors="coerce")
avail = [c for c in based if c in dfd.columns]
dfd = dfd[dfd[TARGET] >= 99.0].dropna(subset=avail).copy()
dfd = engineer(dfd, is_6h=is6d)
dfd.replace([np.inf,-np.inf], np.nan, inplace=True)
for f in seld:
    if f not in dfd.columns: dfd[f] = 0.0
Xd = dfd[seld].fillna(dfd[seld].median())
yd = dfd[TARGET].values
pr(f"\n  Dataset: {len(Xd)} rows x {len(seld)} features  (is_6h={is6d})")
pr(f"  Taux range: [{yd.min():.3f}%, {yd.max():.3f}%]")

nd  = len(Xd)
ntd = int(nd * 0.8)
idxd = np.random.permutation(nd)
trd, ted = idxd[:ntd], idxd[ntd:]
Xtrd, Xted = Xd.iloc[trd], Xd.iloc[ted]
ytrd, yted = yd[trd], yd[ted]
pr(f"\n  Train: {len(Xtrd)} | Test: {len(Xted)}")

# XGBoost Daily
xgbd = XGBRegressor(n_estimators=700, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
                    reg_lambda=1.5, random_state=42, verbosity=0)
xgbd.fit(Xtrd, ytrd)
pr("\n  [XGBoost Daily — Holdout Test]")
bdx = bench("XGBoost", yted, xgbd.predict(Xted))

saved_xgbd = XGBRegressor()
saved_xgbd.load_model(os.path.join(ROOT,"xgboost_daily.json"))
pr("\n  [XGBoost Daily — Saved Model on Test Set]")
bsxd = bench("Saved XGBoost", yted, saved_xgbd.predict(Xted))

# LGBM Daily
lgbmd = lgb.LGBMRegressor(n_estimators=800, max_depth=5, learning_rate=0.05,
                           num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                           min_child_samples=10, reg_alpha=0.01, reg_lambda=1.0,
                           random_state=42, verbosity=-1)
lgbmd.fit(Xtrd, ytrd)
pr("\n  [LightGBM Daily — Holdout Test]")
bdl = bench("LightGBM", yted, lgbmd.predict(Xted))

# 5-Fold CV with XGBoost Daily
pr("\n  [XGBoost Daily — 5-Fold Cross-Validation]")
cv_maes_d, cv_r2s_d = [], []
for fold, (tri, tei) in enumerate(kf.split(Xd)):
    m = XGBRegressor(n_estimators=700, max_depth=4, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
                     reg_lambda=1.5, random_state=42, verbosity=0)
    m.fit(Xd.iloc[tri], yd[tri])
    p = m.predict(Xd.iloc[tei])
    cv_maes_d.append(mean_absolute_error(yd[tei], p))
    cv_r2s_d.append(r2_score(yd[tei], p))
pr(f"    CV MAE  = {np.mean(cv_maes_d):.5f}% ± {np.std(cv_maes_d):.5f}%")
pr(f"    CV R²   = {np.mean(cv_r2s_d):.4f} ± {np.std(cv_r2s_d):.4f}")

# ── SUMMARY TABLE ────────────────────────────────────────────
pr("\n" + "=" * 60)
pr("  BENCHMARK SUMMARY")
pr("=" * 60)
pr(f"  {'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7} {'±0.05%':>8}")
pr("  " + "─" * 55)
rows = [
    ("XGB 6h (saved model)",     bsx6),
    ("XGB 6h (fresh train)",     b6x),
    ("LGBM 6h (fresh train)",    b6l),
    ("XGB Daily (saved model)",  bsxd),
    ("XGB Daily (fresh train)",  bdx),
    ("LGBM Daily (fresh train)", bdl),
]
for label, r in rows:
    pr(f"  {label:<30} {r['mae']:>7.5f}% {r['rmse']:>7.5f}% {r['r2']:>7.4f} {r['pct_005']:>7.1f}%")
pr("=" * 60)
pr(f"\n  5-Fold CV (XGB 6h):    MAE={np.mean(cv_maes):.5f}% ± {np.std(cv_maes):.5f}%  R²={np.mean(cv_r2s):.4f}")
pr(f"  5-Fold CV (XGB Daily): MAE={np.mean(cv_maes_d):.5f}% ± {np.std(cv_maes_d):.5f}%  R²={np.mean(cv_r2s_d):.4f}")
pr("=" * 60)

with open(os.path.join(ROOT,"benchmark_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
pr("\nSaved to benchmark_results.txt")
