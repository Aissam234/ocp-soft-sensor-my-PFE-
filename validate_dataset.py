"""
Comprehensive validation of result_book2_clean.xlsx
Checks physical plausibility and compares to reference result_clean.xlsx
"""
import pandas as pd
import numpy as np

df  = pd.read_excel('result_book2_clean.xlsx', sheet_name='ML_Ready')
ref = pd.read_excel('result_clean.xlsx',       sheet_name='ML_Ready')

SEP = '='*65

# ─────────────────────────────────────────────────────────────────────
# CHECK 1 - Shape and columns
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 1 - Dataset shape & column alignment')
print(SEP)
print(f'  New dataset : {df.shape[0]} rows x {df.shape[1]} cols')
print(f'  Reference   : {ref.shape[0]} rows x {ref.shape[1]} cols')
print(f'  Columns match: {list(df.columns) == list(ref.columns)}')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 2 - Taux conv global
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 2 - Taux_conv_global')
print(SEP)
t = df['Taux_conv_global']
print(f'  Min  = {t.min():.4f}%')
print(f'  Max  = {t.max():.4f}%')
print(f'  Mean = {t.mean():.4f}%')
print(f'  Std  = {t.std():.4f}%')
print(f'  Impossible (>101%) : {(t>101).sum()} rows')
print(f'  Shutdown   (<80%)  : {(t<80).sum()} rows')
print(f'  Realistic (80-101%): {((t>=80)&(t<=101)).sum()} rows  <-- main regime')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 3 - Delta Temperature per bed
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 3 - DeltaT per bed  (expected: DT_lit_1 > 0, others vary)')
print(SEP)
print(f'  {"Feature":<22} {"Min":>8} {"Max":>8} {"Mean":>8} {"Neg%":>7}   {"REF_Mean":>10}')
for bed in ['DT_lit_1','DT_lit_2','DT_lit_3','DT_lit_4','Total_DeltaT']:
    col   = df[bed].dropna()
    r_col = ref[bed].dropna()
    neg_pct = (col < 0).sum() / len(col) * 100
    print(f'  {bed:<22} {col.min():>8.2f} {col.max():>8.2f} {col.mean():>8.2f} {neg_pct:>6.1f}%   {r_col.mean():>10.2f}')
print()
print('  NOTE: DT_lit_3 is often negative (heat extracted before bed 3/4 recycle)')
print('        This matches the reference dataset behaviour.')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 4 - Delta Pressure per bed
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 4 - Delta Pressure per bed  (expected: mostly positive)')
print(SEP)
print(f'  {"Feature":<22} {"Min":>9} {"Max":>9} {"Mean":>9} {"Neg%":>7}   {"REF_Mean":>10}')
for bed in ['DP_lit_1','DP_lit_2','DP_lit_3','DP_lit_4','DP_total']:
    col   = df[bed].dropna()
    r_col = ref[bed].dropna()
    neg_pct = (col < 0).sum() / len(col) * 100
    print(f'  {bed:<22} {col.min():>9.2f} {col.max():>9.2f} {col.mean():>9.2f} {neg_pct:>6.1f}%   {r_col.mean():>10.2f}')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 5 - Refroidissement
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 5 - Cooling between beds  (expected: mostly positive)')
print(SEP)
print(f'  {"Feature":<25} {"Min":>8} {"Max":>8} {"Mean":>8} {"Neg%":>7}   {"REF_Mean":>10}')
for col_name in ['Refroid_lit1_lit2','Refroid_lit2_lit3','Refroid_lit3_lit4']:
    col   = df[col_name].dropna()
    r_col = ref[col_name].dropna()
    neg_pct = (col < 0).sum() / len(col) * 100
    print(f'  {col_name:<25} {col.min():>8.2f} {col.max():>8.2f} {col.mean():>8.2f} {neg_pct:>6.1f}%   {r_col.mean():>10.2f}')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 6 - Temperature ranges
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 6 - Temperature sensors  (expected: 380-700 C range typical)')
print(SEP)
temp_cols = [
    'T 1 Entrante de gaz catalyseur', 'T1 Sortante de gaz catalyseur',
    'T 2 Entrante gaz catalyseur',    'T2 Sortante de gaz catalyseur',
    'T 3 Entrante de gaz catalyseur', 'T3 Sortante gaz catalyseur',
    'T 4 Entrante de gaz catalyseur', 'T4 Sortante de gaz catalyseur',
]
print(f'  {"Sensor":<40} {"Min":>7} {"Max":>7} {"Mean":>7}  REF_Mean')
for c in temp_cols:
    col   = df[c].dropna()
    r_col = ref[c].dropna()
    print(f'  {c:<40} {col.min():>7.1f} {col.max():>7.1f} {col.mean():>7.1f}  {r_col.mean():>7.1f}')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 7 - Pressure ranges
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 7 - Pressure sensors (mbar)  (expected: 500-5000 range)')
print(SEP)
p_cols = [
    'P 1 Entrante de gaz catalyseur', 'P1 Sortante de gaz catalyseur',
    'P 2 Entrante de gaz catalyseur', 'P2 Sortante de gaz catalyseur',
    'P 3 Entrante de gaz catalyseur', 'P3 Sortante de gaz catalyseur',
    'P4 Entrante de gaz catalyseur',  'P4 Sortante de gaz catalyseur',
]
print(f'  {"Sensor":<40} {"Min":>8} {"Max":>8} {"Mean":>8}  REF_Mean')
for c in p_cols:
    col   = df[c].dropna()
    r_col = ref[c].dropna()
    print(f'  {c:<40} {col.min():>8.1f} {col.max():>8.1f} {col.mean():>8.1f}  {r_col.mean():>8.1f}')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 8 - NaN per column
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 8 - Missing values per column')
print(SEP)
nan_counts = df.isnull().sum()
if nan_counts.sum() == 0:
    print('  No NaN values in any column. Clean!')
else:
    print(nan_counts[nan_counts > 0].to_string())
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 9 - Spot-check one row manually
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 9 - Manual spot-check on Row 0')
print(SEP)
row = df.iloc[0]
print(f'  Date            : {row["Date"]}')
print(f'  T1 entrante     : {row["T 1 Entrante de gaz catalyseur"]:.2f} C')
print(f'  T1 sortante     : {row["T1 Sortante de gaz catalyseur"]:.2f} C')
print(f'  DT_lit_1        : {row["DT_lit_1"]:.2f} C  (should = sortante - entrante)')
expected_dt1 = row['T1 Sortante de gaz catalyseur'] - row['T 1 Entrante de gaz catalyseur']
print(f'  Cross-check DT1 : {expected_dt1:.2f} C  --> {"OK" if abs(expected_dt1 - row["DT_lit_1"]) < 0.01 else "MISMATCH!"}')
print()
print(f'  P1 entrante     : {row["P 1 Entrante de gaz catalyseur"]:.2f} mbar')
print(f'  P1 sortante     : {row["P1 Sortante de gaz catalyseur"]:.2f} mbar')
print(f'  DP_lit_1        : {row["DP_lit_1"]:.2f} mbar  (should = entrante - sortante)')
expected_dp1 = row['P 1 Entrante de gaz catalyseur'] - row['P1 Sortante de gaz catalyseur']
print(f'  Cross-check DP1 : {expected_dp1:.2f} mbar  --> {"OK" if abs(expected_dp1 - row["DP_lit_1"]) < 0.01 else "MISMATCH!"}')
print()
taux = row['Taux_conv_global']
print(f'  Taux_conv_global: {taux:.4f}%')
print()

# ─────────────────────────────────────────────────────────────────────
# CHECK 10 - Date continuity
# ─────────────────────────────────────────────────────────────────────
print(SEP)
print('  CHECK 10 - Date range & time sampling')
print(SEP)
dates = pd.to_datetime(df['Date'])
print(f'  Start : {dates.min()}')
print(f'  End   : {dates.max()}')
diffs = dates.diff().dt.total_seconds().dropna() / 3600
print(f'  Time step - Min: {diffs.min():.1f}h  Max: {diffs.max():.1f}h  Mode: {diffs.mode()[0]:.1f}h')
print(f'  Expected: 6h intervals (Book2 data)')
print()

print(SEP)
print('  VALIDATION COMPLETE')
print(SEP)
