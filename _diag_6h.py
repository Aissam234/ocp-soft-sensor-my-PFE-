"""
Diagnostic: trace exactly where rows are lost in the 6H pipeline
"""
import pandas as pd
import numpy as np
import sys
sys.stdout.reconfigure(encoding='utf-8')

SENSOR_BOUNDS = {
    'T 1 Entrante de gaz catalyseur': (300, 480),
    'T 2 Entrante gaz catalyseur':    (300, 500),
    'T 4 Entrante de gaz catalyseur': (300, 470),
    'T1 Sortante de gaz catalyseur':  (380, 650),
    'T2 Sortante de gaz catalyseur':  (380, 620),
    'T3 Sortante gaz catalyseur':     (380, 600),
    'T4 Sortante de gaz catalyseur':  (350, 500),
    'T 3 Entrante de gaz catalyseur': (300, 540),
    'P 1 Entrante de gaz catalyseur': (500, 7000),
    'P1 Sortante de gaz catalyseur':  (500, 7000),
    'P 2 Entrante de gaz catalyseur': (500, 7000),
    'P2 Sortante de gaz catalyseur':  (500, 7000),
    'P 3 Entrante de gaz catalyseur': (100, 5500),
    'P3 Sortante de gaz catalyseur':  (100, 5500),
    'P4 Entrante de gaz catalyseur':  (50,  2500),
    'P4 Sortante de gaz catalyseur':  (50,  2500),
    'Cadence':                        (3,   35),
    'RPM turbine':                    (3000, 17000),
    "Débit d'air":                    (80000, 350000),
    'Temperature HRS':                (80,  250),
    'Tamperature tour finale':        (50,  136),
    "Concentration d'acide sulfurique HRS":             (96.0, 99.99),
    "Concentration d'acide sulfurique dans la tour finale": (95.0, 101.0),
    'Concentration O2':               (2,   15),
}

COLUMN_RENAMES = {
    "D\xe9bit d'air": "Débit d'air",
    "D?bit d'air":    "Débit d'air",
    "Dbit d'air":     "Débit d'air",
}

# ── LOAD ──────────────────────────────────────────────────────────────────────
df = pd.read_excel('Book1_6h.xlsx')
df.columns = df.columns.str.strip()
df.rename(columns=COLUMN_RENAMES, inplace=True)
df['Date'] = pd.Timestamp('1899-12-30') + pd.to_timedelta(df['Date'], unit='D')
df['Date'] = df['Date'].dt.round('h')
for col in df.columns:
    if col == 'Date':
        continue
    if df[col].dtype == object:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.strip().str.replace(',', '.', regex=False),
            errors='coerce')
    else:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
print(f"[STEP 1 LOAD]      {len(df):>5} rows")

# ── UNDERSTAND TIME INTERVALS ─────────────────────────────────────────────────
dt_hours = df['Date'].diff().dt.total_seconds() / 3600
print(f"\nTime interval (dt_hours) distribution:")
print(dt_hours.value_counts().sort_index().head(20).to_string())
print(f"  dt_hours > 8:  {(dt_hours > 8).sum()} rows")
print(f"  dt_hours <= 0: {(dt_hours <= 0).sum()} rows")

# ── CLIP SENSORS (count NaN introduced per row) ────────────────────────────────
df2 = df.copy()
for col, (lo, hi) in SENSOR_BOUNDS.items():
    if col not in df2.columns:
        continue
    mask = (df2[col] < lo) | (df2[col] > hi)
    df2.loc[mask, col] = np.nan
print(f"\n[STEP 2 CLIP]      {len(df2):>5} rows (clipping sets NaN, no row drop)")

# Count how many rows have NaN in each ML feature after clipping
ml_features = [
    'T 1 Entrante de gaz catalyseur', 'T 2 Entrante gaz catalyseur',
    'T 4 Entrante de gaz catalyseur', 'P 1 Entrante de gaz catalyseur',
    'P 2 Entrante de gaz catalyseur', 'P 3 Entrante de gaz catalyseur',
    'P4 Entrante de gaz catalyseur',
    'P1 Sortante de gaz catalyseur', 'P2 Sortante de gaz catalyseur',
    'P3 Sortante de gaz catalyseur', 'P4 Sortante de gaz catalyseur',
    'Cadence', "Débit d'air", 'RPM turbine',
]
nan_per_col = df2[ml_features].isnull().sum().sort_values(ascending=False)
print(f"\nNaN counts per ML feature column after clipping:")
print(nan_per_col[nan_per_col > 0].to_string())
rows_with_any_nan = df2[ml_features].isnull().any(axis=1).sum()
print(f"\nRows with at least 1 NaN in ML features: {rows_with_any_nan} out of {len(df2)}")
rows_all_ok = len(df2) - rows_with_any_nan
print(f"Rows with ALL ML features present:       {rows_all_ok}")

# ── ANALYZE CLIPPING PER COLUMN ───────────────────────────────────────────────
print(f"\nBreakdown: which sensors cause the most row-level damage:")
for col in ml_features:
    n = int(df2[col].isnull().sum())
    if n > 0:
        print(f"  {col}: {n} NaN ({n/len(df2)*100:.1f}%)")

# ── TAUX COMPUTATION ANALYSIS ─────────────────────────────────────────────────
col_soufre = [c for c in df2.columns if 'soufre' in c.lower()][0]
col_so2    = [c for c in df2.columns if 'so2' in c.lower() and 'finale' in c.lower()][0]
col_air    = "Débit d'air"

soufre_diff = df2[col_soufre].diff()
dt_hours2   = df2['Date'].diff().dt.total_seconds() / 3600

bad_neg    = (soufre_diff < 0)
bad_dt_lo  = (dt_hours2 <= 0)
bad_dt_hi  = (dt_hours2 > 8)
bad_too_hi = (soufre_diff > 100)
bad_air    = df2[col_air].isna()

print(f"\n[TAUX bad masks breakdown]:")
print(f"  soufre_diff < 0    (meter reset):       {bad_neg.sum():>5}")
print(f"  dt_hours <= 0      (timestamp error):   {bad_dt_lo.sum():>5}")
print(f"  dt_hours > 8       (shutdown gap):      {bad_dt_hi.sum():>5}")
print(f"  soufre_diff > 100  (impossible value):  {bad_too_hi.sum():>5}")
print(f"  Debit air is NaN   (clipped to NaN):    {bad_air.sum():>5}")
combined_bad = bad_neg | bad_dt_lo | bad_dt_hi | bad_too_hi | bad_air
print(f"  TOTAL bad intervals:                    {combined_bad.sum():>5}")
print(f"  Valid taux-computable rows:             {(~combined_bad).sum():>5}")

# ── CHECK NaN only from air ────────────────────────────────────────────────────
only_air_bad = (~bad_neg) & (~bad_dt_lo) & (~bad_dt_hi) & (~bad_too_hi) & bad_air
print(f"\n  Rows bad ONLY because Debit air is NaN: {only_air_bad.sum()}")
print(f"  Rows bad ONLY because dt_hours > 8:     {(bad_dt_hi & ~bad_neg & ~bad_dt_lo & ~bad_too_hi & ~bad_air).sum()}")

# ── WHAT PERCENT OF ALL ROWS HAVE VALID AIR AFTER CLIPPING ───────────────────
print(f"\n  Debit air after clipping: {df2[col_air].notna().sum()} valid / {len(df2)} total")
print(f"  Debit air clipped to NaN: {df2[col_air].isna().sum()} rows")

# Peek at the actual debit air values that were clipped
raw_air = df[col_air].copy()  # before clipping
clipped_air_mask = (raw_air < 80000) | (raw_air > 350000)
print(f"\n  Raw Debit air values that caused clipping (sample):")
print(raw_air[clipped_air_mask].describe().to_string())
print(f"\n  Raw Debit air full distribution:")
print(raw_air.describe().to_string())
