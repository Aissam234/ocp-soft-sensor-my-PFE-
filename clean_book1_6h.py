"""
=============================================================================
  clean_book1_6h.py — Book1_6h.xlsx 6H Dataset Cleaning Pipeline
=============================================================================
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
    "Débit d'air":                    (50000, 450000),
    'Temperature HRS':                (80,  250),
    'Tamperature tour finale':        (50,  136),
    "Concentration d'acide sulfurique HRS":             (96.0, 99.99),
    "Concentration d'acide sulfurique dans la tour finale": (95.0, 101.0),
    'Concentration O2':               (2,   15),
}

COLUMN_RENAMES = {
    "D\xe9bit d'air":   "Débit d'air",
    "D?bit d'air":      "Débit d'air",
    "Dbit d'air":       "Débit d'air",
}

def load_book1_6h(path='Book1_6h.xlsx'):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df.rename(columns=COLUMN_RENAMES, inplace=True)

    df['Date'] = pd.Timestamp('1899-12-30') + pd.to_timedelta(df['Date'], unit='D')
    df['Date'] = df['Date'].dt.round('h')

    for col in df.columns:
        if col == 'Date': continue
        if df[col].dtype == object:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.strip().str.replace(',', '.', regex=False),
                errors='coerce'
            )
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    print(f"[LOAD] {len(df)} 6h rows loaded — Date range: {df['Date'].min()} → {df['Date'].max()}")
    return df

def clip_sensors(df):
    clipped = 0
    for col, (lo, hi) in SENSOR_BOUNDS.items():
        if col not in df.columns: continue
        mask = (df[col] < lo) | (df[col] > hi)
        c = mask.sum()
        if c > 0:
            df.loc[mask, col] = np.nan
            clipped += c
    print(f"[CLIP] Total {clipped} out-of-range sensor readings set to NaN.")
    return df

def compute_dp_features(df):
    df['DP_lit_1'] = df['P 1 Entrante de gaz catalyseur'] - df['P1 Sortante de gaz catalyseur']
    df['DP_lit_2'] = df['P 2 Entrante de gaz catalyseur'] - df['P2 Sortante de gaz catalyseur']
    df['DP_lit_3'] = df['P 3 Entrante de gaz catalyseur'] - df['P3 Sortante de gaz catalyseur']
    df['DP_lit_4'] = df['P4 Entrante de gaz catalyseur']  - df['P4 Sortante de gaz catalyseur']
    df['DP_total'] = df[['DP_lit_1', 'DP_lit_2', 'DP_lit_3', 'DP_lit_4']].sum(axis=1)

    for dp_col in ['DP_lit_1', 'DP_lit_2', 'DP_lit_3', 'DP_lit_4', 'DP_total']:
        df.loc[df[dp_col] < -50, dp_col] = np.nan
    return df

def compute_taux_conv_6h(df):
    M_S, VM, RHO_S = 32.06, 0.022414, 1800.0

    col_soufre = [c for c in df.columns if 'soufre' in c.lower()][0]
    col_so2    = [c for c in df.columns if 'so2' in c.lower() and 'finale' in c.lower()][0]
    col_air    = "Débit d'air"

    dt_hours = df['Date'].diff().dt.total_seconds() / 3600.0
    soufre_diff_m3 = df[col_soufre].diff()

    # FIX: Increased valid soufre_diff limit from 100 to 500
    bad = (
        (soufre_diff_m3 < 0) |
        (dt_hours <= 0) |
        (dt_hours > 8) |
        (soufre_diff_m3 > 500) |  
        df[col_air].isna()
    )
    
    soufre_diff_m3 = soufre_diff_m3.where(~bad, np.nan)
    dt_clean       = dt_hours.where(~bad, np.nan)

    debit_soufre_kgh = (soufre_diff_m3 / dt_clean) * RHO_S
    moles_SO2_h      = debit_soufre_kgh * 1000.0 / M_S
    vol_SO2_Nm3h     = moles_SO2_h * VM
    
    total_gas        = df[col_air] + vol_SO2_Nm3h
    SO2_pct_in       = (vol_SO2_Nm3h / total_gas) * 100.0
    SO2_pct_stack    = df[col_so2] / 10000.0
    
    taux = (1.0 - SO2_pct_stack / SO2_pct_in) * 100.0

    df['_SO2_pct_in']      = SO2_pct_in
    df['_SO2_pct_stack']   = SO2_pct_stack
    df['Taux_conv_global'] = taux
    return df

def apply_physical_filters(df):
    df_valid = df.dropna(subset=['Taux_conv_global'])

    mask_neg_so2 = df_valid['_SO2_pct_stack'] < 0
    mask_low_in  = df_valid['_SO2_pct_in']    < 2.5
    mask_taux_lo = df_valid['Taux_conv_global'] < 90.0
    mask_taux_hi = df_valid['Taux_conv_global'] > 100.0

    bad = mask_neg_so2 | mask_low_in | mask_taux_lo | mask_taux_hi
    print(f"[PHYSICAL FILTERS] {bad.sum()} invalid physical states removed.")
    return df_valid[~bad].copy()

def build_output(df):
    ml_cols = [
        'Date', 'T 1 Entrante de gaz catalyseur', 'T 2 Entrante gaz catalyseur',
        'T 4 Entrante de gaz catalyseur', 'P 1 Entrante de gaz catalyseur',
        'P 2 Entrante de gaz catalyseur', 'P 3 Entrante de gaz catalyseur',
        'P4 Entrante de gaz catalyseur', 'DP_total', 'DP_lit_1',
        'DP_lit_2', 'DP_lit_3', 'Cadence', "Débit d'air", 'RPM turbine',
        'Taux_conv_global',
    ]
    present = [c for c in ml_cols if c in df.columns]
    return df[present].reset_index(drop=True)

def main():
    print("="*65)
    print("  BOOK1 6H CLEANING PIPELINE - FIXED THRESHOLDS")
    print("="*65)

    df = load_book1_6h('Book1_6h.xlsx')
    df = clip_sensors(df)
    df = compute_dp_features(df)
    
    df = compute_taux_conv_6h(df)
    
    interim_valid = df['Taux_conv_global'].dropna()
    print(f"  Taux valid computable rows: {len(interim_valid)}")
    
    df_clean = apply_physical_filters(df)
    df_clean = df_clean.drop(columns=[c for c in df_clean.columns if c.startswith('_')], errors='ignore')
    
    feature_cols = [
        'T 1 Entrante de gaz catalyseur', 'T 2 Entrante gaz catalyseur',
        'T 4 Entrante de gaz catalyseur', 'P 1 Entrante de gaz catalyseur',
        'P 2 Entrante de gaz catalyseur', 'P 3 Entrante de gaz catalyseur',
        'P4 Entrante de gaz catalyseur', 'DP_total', 'DP_lit_1', 'DP_lit_2',
        'DP_lit_3', 'Cadence', "Débit d'air", 'RPM turbine', 'Taux_conv_global',
    ]
    df_clean = df_clean.dropna(subset=feature_cols)
    df_out = build_output(df_clean)

    print(f"\n[RESULT] Final clean 6h dataset: {len(df_out)} rows × {len(df_out.columns)} columns")
    print(f"  Taux_conv_global: min={df_out['Taux_conv_global'].min():.4f}% | mean={df_out['Taux_conv_global'].mean():.4f}% | max={df_out['Taux_conv_global'].max():.4f}%")
    
    try:
        with pd.ExcelWriter('6h_training_set_clean.xlsx', engine='openpyxl') as writer:
            df_out.to_excel(writer, sheet_name='ML_Ready', index=False)
        print("\n[DONE] Saved → 6h_training_set_clean.xlsx")
    except PermissionError:
        with pd.ExcelWriter('6h_training_set_clean_new.xlsx', engine='openpyxl') as writer:
            df_out.to_excel(writer, sheet_name='ML_Ready', index=False)
        print("\n[DONE] Original file was open in Excel! Saved → 6h_training_set_clean_new.xlsx instead.")

if __name__ == '__main__':
    main()
