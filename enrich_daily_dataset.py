"""
enrich_daily_dataset.py
═══════════════════════
Merge xgboost_training_data.xlsx with Book3.xlsx to add DP_lit_1 and DP_lit_2
to the daily dataset by computing them from inlet/outlet pressure pairs.

Strategy:
  - Start from xgboost_training_data.xlsx (547 rows, already filtered & computed Taux)
  - Left-join Book3 on Date to get outlet pressure columns
  - Compute DP_lit_1 = P1_in - P1_out, DP_lit_2 = P2_in - P2_out
  - Validate: DP_lit_3 computed matches existing DP_lit_3 (exact cross-check)
  - Output: xgboost_training_data_enriched.xlsx (547 rows × 16 cols)

Output can be used by advanced_ensemble_v7.py with is_6h=True (14 sensors).
"""
import pandas as pd
import numpy as np
import sys
sys.stdout.reconfigure(encoding="utf-8")

SEP = "=" * 60

# ─── Load ────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  DAILY DATASET ENRICHMENT")
print(f"{SEP}")

print("\n[1/4] Loading datasets ...")
xd = pd.read_excel("xgboost_training_data.xlsx")
b3 = pd.read_excel("Book3.xlsx")

# Book3 has numeric data stored as objects (Excel formatting artifact)
for c in b3.columns:
    if c == "Date":
        continue
    if b3[c].dtype == object:
        b3[c] = pd.to_numeric(b3[c].astype(str).str.replace(",", "."), errors="coerce")

print(f"  xgboost_training_data: {xd.shape[0]} rows × {xd.shape[1]} cols")
print(f"  Book3:                  {b3.shape[0]} rows × {b3.shape[1]} cols")

# ─── Merge on Date ───────────────────────────────────────────────────────
print("\n[2/4] Merging on Date ...")

# Only pull the outlet pressure columns we need from Book3
b3_subset = b3[[
    "Date",
    "P1 Sortante de gaz catalyseur",
    "P2 Sortante de gaz catalyseur",
    "P3 Sortante de gaz catalyseur",
    "P4 Sortante de gaz catalyseur",
]].copy()

merged = xd.merge(b3_subset, on="Date", how="left")
print(f"  Merged: {merged.shape[0]} rows (should be {xd.shape[0]})")
print(f"  NaN in outlet pressures: {merged[['P1 Sortante de gaz catalyseur','P2 Sortante de gaz catalyseur']].isna().sum().to_dict()}")

# ─── Compute DP_lit_1 and DP_lit_2 ──────────────────────────────────────
print("\n[3/4] Computing DP_lit_1 and DP_lit_2 ...")

merged["DP_lit_1"] = merged["P 1 Entrante de gaz catalyseur"] - merged["P1 Sortante de gaz catalyseur"]
merged["DP_lit_2"] = merged["P 2 Entrante de gaz catalyseur"] - merged["P2 Sortante de gaz catalyseur"]

# Cross-validate: computed DP_lit_3 must match existing
merged["DP_lit_3_check"] = merged["P 3 Entrante de gaz catalyseur"] - merged["P3 Sortante de gaz catalyseur"]
diff = (merged["DP_lit_3"] - merged["DP_lit_3_check"]).abs()
print(f"  DP_lit_3 cross-check: max_diff={diff.max():.6f}  ✅ EXACT MATCH" if diff.max() < 0.01 else f"  DP_lit_3 MISMATCH: max_diff={diff.max():.6f}  ❌")

# Drop temp columns
merged.drop(columns=["P1 Sortante de gaz catalyseur", "P2 Sortante de gaz catalyseur",
                       "P3 Sortante de gaz catalyseur", "P4 Sortante de gaz catalyseur",
                       "DP_lit_3_check"], inplace=True)

# Reorder columns to match 6h convention
final_cols = [
    "Date",
    "T 1 Entrante de gaz catalyseur",
    "T 2 Entrante gaz catalyseur",
    "T 4 Entrante de gaz catalyseur",
    "P 1 Entrante de gaz catalyseur",
    "P 2 Entrante de gaz catalyseur",
    "P 3 Entrante de gaz catalyseur",
    "P4 Entrante de gaz catalyseur",
    "DP_total",
    "DP_lit_1",
    "DP_lit_2",
    "DP_lit_3",
    "Cadence",
    "Débit d'air",
    "RPM turbine",
    "Taux_conv_global",
]
merged = merged[final_cols]

print(f"\n  DP_lit_1: mean={merged['DP_lit_1'].mean():.1f}  range=[{merged['DP_lit_1'].min():.1f}, {merged['DP_lit_1'].max():.1f}]")
print(f"  DP_lit_2: mean={merged['DP_lit_2'].mean():.1f}  range=[{merged['DP_lit_2'].min():.1f}, {merged['DP_lit_2'].max():.1f}]")

# ─── Save ────────────────────────────────────────────────────────────────
print(f"\n[4/4] Saving enriched dataset ...")
out = "xgboost_training_data_enriched.xlsx"
merged.to_excel(out, index=False)

print(f"\n{SEP}")
print(f"  ✅ DONE: {out}")
print(f"  Rows: {merged.shape[0]}  |  Cols: {merged.shape[1]}")
print(f"  Before: 12 raw sensors (missing DP_lit_1, DP_lit_2)")
print(f"  After:  14 raw sensors (matches 6h feature set)")
print(f"{SEP}")
