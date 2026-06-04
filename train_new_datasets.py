"""
train_new_datasets.py
Retrains both 6H and Daily stacking ensembles on the new clean datasets:
  - 6h_training_set_clean.xlsx   (4,273 rows after filter, sheet=ML_Ready)
  - daily_training_set_clean.xlsx (1,080 rows after filter, sheet=ML_Ready)
Both datasets have identical 14-feature schema + Taux_conv_global target.
"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")

# Patch advanced_ensemble_v7 to use new dataset paths before import
import importlib
import advanced_ensemble_v7 as v7

# ── Override dataset paths inline ────────────────────────────────────────────
import time
t0 = time.time()

print("=" * 65)
print("  RETRAINING ON NEW CLEAN DATASETS")
print("  6H  : 6h_training_set_clean.xlsx    (sheet=ML_Ready)")
print("  Daily: daily_training_set_clean.xlsx (sheet=ML_Ready)")
print("=" * 65)

# ── 6H Model ─────────────────────────────────────────────────────────────────
mae_6h, r2_6h = v7.train(
    path        = "6h_training_set_clean.xlsx",
    sheet       = "ML_Ready",
    target      = "Taux_conv_global",
    min_taux    = 98.5,          # keeps 4,273 rows
    is_6h       = True,          # full 14-feature set (incl. DP_lit_1/2)
    suffix      = "6h",
    bounds_file = "optimal_bounds.json",
    label       = "6H Stacking Ensemble (new dataset)",
    lo_transform= 98.0,
)

# ── Daily Model ───────────────────────────────────────────────────────────────
mae_d, r2_d = v7.train(
    path        = "daily_training_set_clean.xlsx",
    sheet       = "ML_Ready",
    target      = "Taux_conv_global",
    min_taux    = 98.5,          # keeps 1,080 rows
    is_6h       = True,          # daily dataset also has all 14 features
    suffix      = "daily",
    bounds_file = "optimal_bounds_daily.json",
    label       = "Daily Stacking Ensemble (new dataset)",
    lo_transform= 98.0,
)

elapsed = time.time() - t0
print()
print("=" * 65)
print(f"  FINAL BENCHMARK  (total: {elapsed/60:.1f} min)")
print(f"  {'Model':<30}  {'MAE':>10}  {'R2':>8}")
print(f"  {'6H  Ensemble':<30}  {mae_6h:>10.6f}  {r2_6h:>8.4f}")
print(f"  {'Daily Ensemble':<30}  {mae_d:>10.6f}  {r2_d:>8.4f}")
print("=" * 65)
print("  Restart app.py to activate the new models.")
