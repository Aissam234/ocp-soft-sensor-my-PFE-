import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')

for fname, label in [('6h_training_set_clean.xlsx','6H'), ('daily_training_set_clean.xlsx','Daily')]:
    df = pd.read_excel(fname, sheet_name='ML_Ready')
    t = df['Taux_conv_global']
    print(f'=== {label} ({len(df)} rows) ===')
    for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f'  P{pct:2d}: {t.quantile(pct/100):.4f}%')
    print(f'  Rows < 98.0%  : {(t<98.0).sum()}')
    print(f'  Rows < 98.5%  : {(t<98.5).sum()}')
    print(f'  Rows < 99.0%  : {(t<99.0).sum()}')
    print(f'  Rows >= 98.0% : {(t>=98.0).sum()}')
    print(f'  Rows >= 98.5% : {(t>=98.5).sum()}')
    print(f'  Rows >= 99.0% : {(t>=99.0).sum()}')

    ACTUAL = [c for c in df.columns if c not in ('Date', 'Taux_conv_global')]
    nan_counts = df[ACTUAL].isna().sum()
    if nan_counts.any():
        print('  NaN counts:', nan_counts[nan_counts > 0].to_dict())
    else:
        print('  No NaN in any feature column.')
    print()
