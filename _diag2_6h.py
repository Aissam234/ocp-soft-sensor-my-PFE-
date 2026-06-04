"""
Fix analysis: find correct thresholds for soufre_diff and Debit d'air
"""
import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')

COLUMN_RENAMES = {"D\xe9bit d'air": "Débit d'air"}

df = pd.read_excel('Book1_6h.xlsx')
df.columns = df.columns.str.strip()
df.rename(columns=COLUMN_RENAMES, inplace=True)
df['Date'] = pd.Timestamp('1899-12-30') + pd.to_timedelta(df['Date'], unit='D')
df['Date'] = df['Date'].dt.round('h')
for col in df.columns:
    if col == 'Date': continue
    if df[col].dtype == object:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip().str.replace(',','.', regex=False), errors='coerce')
    else:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

col_soufre = [c for c in df.columns if 'soufre' in c.lower()][0]

# ── Soufre diff analysis ─────────────────────────────────────────────────────
soufre_diff = df[col_soufre].diff()
dt_hours = df['Date'].diff().dt.total_seconds() / 3600

valid_diff = soufre_diff[(soufre_diff >= 0) & (dt_hours > 0) & (dt_hours <= 8)]
print("=== SOUFRE DIFF (valid: >=0, dt in (0,8h]) ===")
print(valid_diff.describe().to_string())
print(f"\nPercentiles:")
for p in [90, 95, 99, 99.5, 100]:
    print(f"  p{p}: {np.percentile(valid_diff.dropna(), p):.2f} m3/interval")
print(f"\nCount > 100:  {(valid_diff > 100).sum()}")
print(f"Count > 50:   {(valid_diff > 50).sum()}")
print(f"Count > 30:   {(valid_diff > 30).sum()}")
print(f"Count > 25:   {(valid_diff > 25).sum()}")

# ── Compare to daily Book1 ───────────────────────────────────────────────────
daily_df = pd.read_excel('Book1.xlsx')
daily_df.rename(columns=COLUMN_RENAMES, inplace=True)
daily_df['Date'] = pd.Timestamp('1899-12-30') + pd.to_timedelta(daily_df['Date'], unit='D')
daily_df.sort_values('Date', inplace=True)
daily_diff = daily_df[col_soufre].diff()
valid_daily = daily_diff[daily_diff >= 0]
print(f"\n=== DAILY soufre diff (for comparison) ===")
print(valid_daily.describe().to_string())
print(f"  Daily max: {valid_daily.max():.2f}")
print(f"  6H max (valid): {valid_diff.max():.2f}")
print(f"  Ratio daily/6h avg: {valid_daily.mean()/valid_diff.mean():.2f}x (expected ~4x)")

# ── Debit d'air analysis ─────────────────────────────────────────────────────
col_air = "Débit d'air"
air = pd.to_numeric(df[col_air], errors='coerce').dropna()
print(f"\n=== DEBIT D'AIR full distribution ===")
print(air.describe().to_string())
print(f"\nPercentiles of absolute values:")
for p in [1, 5, 10, 90, 95, 99]:
    print(f"  p{p}: {np.percentile(air, p):.0f}")
print(f"\nValues in normal operational range [100k, 400k]: {((air>=100000) & (air<=400000)).sum()}")
print(f"Values in wider range [50k, 500k]:               {((air>=50000) & (air<=500000)).sum()}")
print(f"Total valid (not NaN):                           {len(air)}")
