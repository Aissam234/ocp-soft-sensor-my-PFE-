"""
Regenerate optimal_bounds.json from the new 6h_training_set_clean.xlsx (4,279 rows).
Also regenerates optimal_bounds_daily.json from daily_training_set_clean.xlsx (1,081 rows).
"""
import json
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

FEATURE_COLS = [
    'T 1 Entrante de gaz catalyseur',
    'T 2 Entrante gaz catalyseur',
    'T 4 Entrante de gaz catalyseur',
    'P 1 Entrante de gaz catalyseur',
    'P 2 Entrante de gaz catalyseur',
    'P 3 Entrante de gaz catalyseur',
    'P4 Entrante de gaz catalyseur',
    'DP_total',
    'DP_lit_1',
    'DP_lit_2',
    'DP_lit_3',
    'Cadence',
    "Débit d'air",
    'RPM turbine',
]

# Keep human-readable advice messages from the original bounds file as a base
ADVICE = {
    'T 1 Entrante de gaz catalyseur': "Adjust Bed 1 heat exchanger flow.",
    'T 2 Entrante gaz catalyseur':    "Regulate cooling air injection to Bed 2.",
    'T 4 Entrante de gaz catalyseur': "Monitor economizer limits for Bed 4.",
    'P 1 Entrante de gaz catalyseur': "Inspect Bed 1 gas supply pressure.",
    'P 2 Entrante de gaz catalyseur': "Inspect Bed 2 pressure drop anomalies.",
    'P 3 Entrante de gaz catalyseur': "Review inter-bed pressure drops.",
    'P4 Entrante de gaz catalyseur':  "Check Bed 4 structural resistance.",
    'DP_total':   "Monitor overall catalyst bed compaction.",
    'DP_lit_1':   "Bed 1 differential pressure out of range.",
    'DP_lit_2':   "Bed 2 differential pressure out of range.",
    'DP_lit_3':   "Bed 3 differential pressure out of range.",
    'Cadence':    "Synchronize sulfur burn rate to target.",
    "Débit d'air": "Adjust blower flow to balance stoichiometry.",
    'RPM turbine': "Turbine speed is outside optimal range.",
}


def compute_bounds(xlsx_path, sheet='ML_Ready'):
    df = pd.read_excel(xlsx_path, sheet_name=sheet)
    # filter only rows with good conversion (in training range)
    if 'Taux_conv_global' in df.columns:
        df = df[df['Taux_conv_global'] >= 98.0]
    present = [c for c in FEATURE_COLS if c in df.columns]
    q = df[present].quantile([0.10, 0.90])
    bounds = {}
    for feat in present:
        p10 = round(float(q.loc[0.10, feat]), 3)
        p90 = round(float(q.loc[0.90, feat]), 3)
        bounds[feat] = {
            "p10":    p10,
            "p90":    p90,
            "advice": ADVICE.get(feat, "Parameter outside optimal range."),
        }
    return bounds, len(df), present


print("=" * 65)
print("  REGENERATING optimal_bounds.json — 6H model")
print("=" * 65)
bounds_6h, n_6h, feats_6h = compute_bounds('6h_training_set_clean.xlsx')
print(f"  Dataset: 6h_training_set_clean.xlsx")
print(f"  Rows used (Taux >= 98%): {n_6h}")
print(f"  Features: {len(feats_6h)}")
print()
for feat, v in bounds_6h.items():
    print(f"  {feat:<45}  P10={v['p10']:.3f}   P90={v['p90']:.3f}")
with open('optimal_bounds.json', 'w', encoding='utf-8') as f:
    json.dump(bounds_6h, f, ensure_ascii=False, indent=2)
print()
print("[DONE] optimal_bounds.json saved.")

print()
print("=" * 65)
print("  REGENERATING optimal_bounds_daily.json — Daily model")
print("=" * 65)
bounds_daily, n_daily, feats_daily = compute_bounds('daily_training_set_clean.xlsx')
print(f"  Dataset: daily_training_set_clean.xlsx")
print(f"  Rows used (Taux >= 98%): {n_daily}")
print(f"  Features: {len(feats_daily)}")
print()
for feat, v in bounds_daily.items():
    print(f"  {feat:<45}  P10={v['p10']:.3f}   P90={v['p90']:.3f}")
with open('optimal_bounds_daily.json', 'w', encoding='utf-8') as f:
    json.dump(bounds_daily, f, ensure_ascii=False, indent=2)
print()
print("[DONE] optimal_bounds_daily.json saved.")
print()
print("✅ Both bounds files updated. Restart app.py to apply.")
