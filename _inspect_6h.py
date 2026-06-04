"""
Deep inspection of Book1_6h.xlsx vs 6h_training_set.xlsx
"""
import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')

# ─── Inspect reference training set ───────────────────────────────────────────
print('=' * 70)
print('6h_training_set.xlsx  (REFERENCE — what we want to produce)')
print('=' * 70)
ref = pd.read_excel('6h_training_set.xlsx')
print(f'Shape: {ref.shape}')
print(f'Columns ({len(ref.columns)}):')
for i, c in enumerate(ref.columns):
    print(f'  [{i:02d}] {repr(c)}')
print()
print('First 3 rows:')
print(ref.head(3).to_string())
print()
tgt_col = [c for c in ref.columns if 'taux' in c.lower() or 'conv' in c.lower()]
print(f'Target columns: {tgt_col}')
for c in tgt_col:
    print(f'  {c}: min={ref[c].min():.4f}  max={ref[c].max():.4f}  mean={ref[c].mean():.4f}  std={ref[c].std():.4f}')
print()
print('Full numeric stats:')
print(ref.describe().to_string())

print()
print()
print('=' * 70)
print('Book1_6h.xlsx  (NEW RAW DATA TO CLEAN)')
print('=' * 70)
raw = pd.read_excel('Book1_6h.xlsx')
print(f'Shape: {raw.shape}')
print(f'Columns ({len(raw.columns)}):')
for i, c in enumerate(raw.columns):
    print(f'  [{i:02d}] {repr(c)}  dtype={raw[c].dtype}')
print()
print('First 5 rows (all cols):')
print(raw.head(5).to_string())
print()
print('Missing values per column:')
print(raw.isnull().sum().to_string())
print()
print('Data types:')
print(raw.dtypes.to_string())
print()
# For each column show min/max/nulls after forcing to numeric
print('Numeric range after coercion (str.replace comma):')
for col in raw.columns:
    if col == 'Date' or col == raw.columns[0]:
        continue
    vals = pd.to_numeric(raw[col].astype(str).str.strip().str.replace(',', '.', regex=False), errors='coerce')
    print(f'  {repr(col)}: min={vals.min():.3f}  max={vals.max():.3f}  nulls={vals.isnull().sum()}')
