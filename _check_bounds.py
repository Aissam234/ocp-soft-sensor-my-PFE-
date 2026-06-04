import json
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('optimal_bounds.json', encoding='utf-8') as f:
    bounds = json.load(f)

# The actual row pasted by the user into the UI
values_map = {
    'T 1 Entrante de gaz catalyseur': 414.4,
    'T 2 Entrante gaz catalyseur':    436.8,
    'T 4 Entrante de gaz catalyseur': 421.2966,
    'P 1 Entrante de gaz catalyseur': 4047.41,
    'P 2 Entrante de gaz catalyseur': 3524.771,
    'P 3 Entrante de gaz catalyseur': 2961.272,
    'P4 Entrante de gaz catalyseur':  868.4851,
    'DP_total':   500.5676,
    'DP_lit_1':   129.665,
    'DP_lit_2':   201.0242,
    'DP_lit_3':   100.7966,
    'Cadence':    18.2789,
    "Débit d'air": 192665.2,
    'RPM turbine': 11827.32
}

print("=" * 90)
print("  DIAGNOSTIC BOUNDS CHECK — Actual Values vs optimal_bounds.json")
print("  (These bounds were computed from the OLD 6h_training_set.xlsx, ~1,036 rows)")
print("=" * 90)
print()

rows = []
for feat, bdata in bounds.items():
    p10 = float(bdata['p10'])
    p90 = float(bdata['p90'])
    val = values_map.get(feat)
    if val is None:
        continue
    if val < p10:
        status = 'TOO LOW'
    elif val > p90:
        status = 'TOO HIGH'
    else:
        status = 'OK'
    rows.append({'Feature': feat, 'Value': val, 'P10 (lo)': p10, 'P90 (hi)': p90, 'Status': status})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print()
print(f"Total OK       : {(df['Status']=='OK').sum()}")
print(f"Total WARNINGS : {(df['Status']!='OK').sum()}")
print()

# Now recompute bounds from the NEW clean dataset
print("=" * 90)
print("  RECOMPUTED BOUNDS from NEW 6h_training_set_clean.xlsx  (4,279 rows)")
print("=" * 90)
print()
try:
    df_new = pd.read_excel('6h_training_set_clean.xlsx', sheet_name='ML_Ready')
    feat_cols = list(values_map.keys())
    col_map = {c: c for c in feat_cols if c in df_new.columns}
    if col_map:
        stats = df_new[list(col_map.values())].quantile([0.10, 0.90])
        new_rows = []
        for feat in feat_cols:
            if feat not in df_new.columns:
                continue
            p10_new = stats.loc[0.10, feat]
            p90_new = stats.loc[0.90, feat]
            val = values_map[feat]
            if val < p10_new:
                status_new = 'TOO LOW'
            elif val > p90_new:
                status_new = 'TOO HIGH'
            else:
                status_new = 'OK'
            new_rows.append({
                'Feature': feat,
                'Value': val,
                'NEW P10': round(p10_new, 3),
                'NEW P90': round(p90_new, 3),
                'Status (NEW)': status_new
            })
        df_new_stats = pd.DataFrame(new_rows)
        print(df_new_stats.to_string(index=False))
        print()
        print(f"Total OK (new bounds)       : {(df_new_stats['Status (NEW)']=='OK').sum()}")
        print(f"Total WARNINGS (new bounds) : {(df_new_stats['Status (NEW)']!='OK').sum()}")
        print()
        print("==> CONCLUSION: If warnings drop significantly, you MUST regenerate optimal_bounds.json")
        print("    from the NEW 4,279-row dataset using percentiles from 6h_training_set_clean.xlsx")
except Exception as e:
    print(f"Could not load new dataset: {e}")
