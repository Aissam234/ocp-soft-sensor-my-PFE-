"""
=============================================================================
  CORRECTED Book2 Data Pipeline v3
=============================================================================
  Problems found in the original clean_book2.py:
    1. SCADA sensor spikes were not removed before computing Taux
       (T2 max = 439551°C, P1 max = 265450 mmCE → data corruption)
    2. The Débit d'air column has erratic readings due to sensor resets
       (values range from -17M to +47M Nm³/h, median is ~208k)
    3. The SO2 entree formula uses air-only as denominator, but SO2
       volume (~16k Nm³/h) is non-negligible vs air (~150k Nm³/h)

  FIXES APPLIED:
    1. Clip each sensor to physically valid ranges FIRST
    2. Filter rows where key sensors are outside plausible operational ranges
    3. Correct denominator: total_gas = air + vol_SO2_produced
    4. Cap Taux at [90%, 100%]: physically, DCDA cannot exceed 100%
       and below 90% = startup/fault, not permanent regime
=============================================================================
"""
import pandas as pd
import numpy as np
import sys
sys.stdout.reconfigure(encoding='utf-8')

M_SULFUR_G_MOL = 32.06
VM_NM3_MOL     = 0.022414
SULFUR_DENSITY  = 1800.0   # kg/m3  — soufre cumulatif IS in m³

# ── Physical plausibility bounds (from domain knowledge + percentile analysis) ──
SENSOR_BOUNDS = {
    'T 1 Entrante de gaz catalyseur': (350, 480),
    'T2 Sortante de gaz catalyseur' : (400, 620),
    'T 2 Entrante gaz catalyseur'   : (350, 500),
    'T3 Sortante gaz catalyseur'    : (400, 600),
    'T 3 Entrante de gaz catalyseur': (350, 540),
    'T4 Sortante de gaz catalyseur' : (350, 500),
    'T 4 Entrante de gaz catalyseur': (340, 470),
    'T1 Sortante de gaz catalyseur' : (400, 650),
    'P 1 Entrante de gaz catalyseur': (500,  7000),
    'P1 Sortante de gaz catalyseur' : (500,  7000),
    'P 2 Entrante de gaz catalyseur': (500,  7000),
    'P2 Sortante de gaz catalyseur' : (500,  7000),
    'P 3 Entrante de gaz catalyseur': (100,  5500),
    'P3 Sortante de gaz catalyseur' : (100,  5500),
    'P4 Entrante de gaz catalyseur' : ( 50,  2500),
    'P4 Sortante de gaz catalyseur' : ( 50,  2500),
    "Concentration d'acide sulfurique HRS"           : (96, 99),
    "Concentration d'acide sulfurique dans la tour finale": (96, 99),
    'Temperature HRS'               : (80,  250),
    'Tamperature tour finale'        : (50,  120),
    'Cadence'                       : (3,   35),      # t/day, valid range
    'RPM turbine'                   : (3000, 17000),
    "Débit d'air"                   : (80000, 350000),  # Nm³/h valid range
    'Concentration O2'              : (11, 22),          # % O2 in air is 21%, process slightly lower
}


def load_book2(path='Book2.xlsx'):
    df = pd.read_excel(path, header=3)
    df = df.iloc[:, :27].copy()
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    print(f"[LOAD] {len(df)} raw rows loaded.")
    return df


def clip_sensors(df):
    """Replace out-of-range sensor values with NaN (not zero — that would corrupt data)."""
    clipped = 0
    for col, (lo, hi) in SENSOR_BOUNDS.items():
        if col in df.columns:
            mask = (df[col] < lo) | (df[col] > hi)
            c = mask.sum()
            if c > 0:
                df.loc[mask, col] = np.nan
                clipped += c
    print(f"[CLIP] {clipped} out-of-range sensor readings replaced with NaN.")
    return df


def compute_taux_conv_v3(df):
    """
    Compute Taux_conv_global with corrected formula:
    - soufre cumulatif in m³ (correct original interpretation)
    - density 1800 kg/m³ applied
    - denominator = total gas = air + SO2 produced (not air alone)
    - strict 6h validity window
    """
    col_soufre  = [c for c in df.columns if 'soufre' in c.lower() and 'cumul' in c.lower()][0]
    col_so2_ppm = [c for c in df.columns if 'so2'   in c.lower() and 'finale' in c.lower()][0]
    col_air     = [c for c in df.columns if 'air'   in c.lower() and 'bit'   in c.lower()][0]

    dt_hours        = df['Date'].diff().dt.total_seconds() / 3600.0
    soufre_diff_m3  = df[col_soufre].diff()

    # Validity mask: reject sensor resets, large gaps, or abnormal soufre flow
    bad = (
        (soufre_diff_m3 < 0)       |   # meter reset
        (dt_hours <= 0)            |   # timestamp error
        (dt_hours > 8)             |   # any gap > 8h = shutdown boundary
        (soufre_diff_m3 > 100)     |   # > 100 m³ in 6h = impossible (would be ~300 t/h)
        df[col_air].isna()             # air flow clipped to NaN above
    )
    soufre_diff_m3 = soufre_diff_m3.where(~bad, np.nan)
    dt_clean       = dt_hours.where(~bad, np.nan)

    # Step 1: debit soufre m³/h → kg/h
    debit_soufre_kgh = (soufre_diff_m3 / dt_clean) * SULFUR_DENSITY

    # Step 2: moles SO2 per hour (S → SO2, 1:1 stoichiometry)
    moles_SO2_h = debit_soufre_kgh * 1000.0 / M_SULFUR_G_MOL   # g/h / g/mol

    # Step 3: Volume SO2 produced (Nm³/h)
    vol_SO2_Nm3h = moles_SO2_h * VM_NM3_MOL

    # Step 4: SO2 % at converter inlet — CORRECTED DENOMINATOR
    # Total gas = blower air + SO2 produced from furnace
    total_gas     = df[col_air] + vol_SO2_Nm3h
    SO2_pct_entree = (vol_SO2_Nm3h / total_gas) * 100.0

    # Step 5: SO2 % at stack (ppm → %)
    SO2_stack_pct = df[col_so2_ppm] / 10000.0

    # Step 6: Conversion rate
    taux = (1.0 - SO2_stack_pct / SO2_pct_entree) * 100.0

    # Store intermediates
    df['_debit_soufre_kgh']  = debit_soufre_kgh
    df['_vol_SO2_Nm3h']      = vol_SO2_Nm3h
    df['_SO2_pct_entree']    = SO2_pct_entree
    df['_SO2_stack_pct']     = SO2_stack_pct
    df['Taux_conv_global']   = taux
    return df


def compute_engineering_features(df):
    df['DT_lit_1'] = df['T1 Sortante de gaz catalyseur']  - df['T 1 Entrante de gaz catalyseur']
    df['DT_lit_2'] = df['T2 Sortante de gaz catalyseur']  - df['T 2 Entrante gaz catalyseur']
    df['DT_lit_3'] = df['T3 Sortante gaz catalyseur']     - df['T 3 Entrante de gaz catalyseur']
    df['DT_lit_4'] = df['T4 Sortante de gaz catalyseur']  - df['T 4 Entrante de gaz catalyseur']
    df['Total_DeltaT'] = df[['DT_lit_1','DT_lit_2','DT_lit_3','DT_lit_4']].sum(axis=1)

    df['Refroid_lit1_lit2'] = df['T1 Sortante de gaz catalyseur'] - df['T 2 Entrante gaz catalyseur']
    df['Refroid_lit2_lit3'] = df['T2 Sortante de gaz catalyseur'] - df['T 3 Entrante de gaz catalyseur']
    df['Refroid_lit3_lit4'] = df['T3 Sortante gaz catalyseur']    - df['T 4 Entrante de gaz catalyseur']

    df['DP_lit_1'] = df['P 1 Entrante de gaz catalyseur'] - df['P1 Sortante de gaz catalyseur']
    df['DP_lit_2'] = df['P 2 Entrante de gaz catalyseur'] - df['P2 Sortante de gaz catalyseur']
    df['DP_lit_3'] = df['P 3 Entrante de gaz catalyseur'] - df['P3 Sortante de gaz catalyseur']
    df['DP_lit_4'] = df['P4 Entrante de gaz catalyseur']  - df['P4 Sortante de gaz catalyseur']
    df['DP_total'] = df[['DP_lit_1','DP_lit_2','DP_lit_3','DP_lit_4']].sum(axis=1)

    col_hrs   = [c for c in df.columns if 'acide' in c.lower() and 'hrs'   in c.lower()][0]
    col_final = [c for c in df.columns if 'acide' in c.lower() and 'finale' in c.lower()][0]
    df['Delta_conc_acide'] = df[col_final] - df[col_hrs]
    return df


def build_output_df(df):
    col_so2_ppm     = [c for c in df.columns if 'so2'   in c.lower() and 'finale' in c.lower()][0]
    col_air         = [c for c in df.columns if 'air'   in c.lower() and 'bit'   in c.lower()][0]
    col_acide_hrs   = [c for c in df.columns if 'acide' in c.lower() and 'hrs'   in c.lower()][0]
    col_acide_final = [c for c in df.columns if 'acide' in c.lower() and 'finale' in c.lower()][0]

    ordered = [
        'Date', col_so2_ppm, 'Cadence', 'Concentration O2', col_air, 'RPM turbine',
        'T 1 Entrante de gaz catalyseur', 'T1 Sortante de gaz catalyseur',
        'T 2 Entrante gaz catalyseur',   'T2 Sortante de gaz catalyseur',
        'T 3 Entrante de gaz catalyseur', 'T3 Sortante gaz catalyseur',
        'T 4 Entrante de gaz catalyseur', 'T4 Sortante de gaz catalyseur',
        'P 1 Entrante de gaz catalyseur', 'P1 Sortante de gaz catalyseur',
        'P 2 Entrante de gaz catalyseur', 'P2 Sortante de gaz catalyseur',
        'P 3 Entrante de gaz catalyseur', 'P3 Sortante de gaz catalyseur',
        'P4 Entrante de gaz catalyseur',  'P4 Sortante de gaz catalyseur',
        col_acide_hrs, col_acide_final,
        'Temperature HRS', 'Tamperature tour finale',
        'Taux_conv_global',
        'DT_lit_1','DT_lit_2','DT_lit_3','DT_lit_4','Total_DeltaT',
        'Refroid_lit1_lit2','Refroid_lit2_lit3','Refroid_lit3_lit4',
        'DP_lit_1','DP_lit_2','DP_lit_3','DP_lit_4','DP_total','Delta_conc_acide',
    ]
    col_map = {
        col_so2_ppm:     "Concentration de SO2 dans la tour finale",
        col_air:         "Débit d'air",
        col_acide_hrs:   "Concentration d'acide sulfurique HRS",
        col_acide_final: "Concentration d'acide sulfurique dans la tour finale",
    }
    return df[ordered].rename(columns=col_map).copy()


def main():
    print("=" * 65)
    print("  CLEAN PIPELINE v3 — Spike-filtered, Corrected Denominator")
    print("=" * 65)

    df = load_book2('Book2.xlsx')

    # STEP 1: clip sensor spikes FIRST
    df = clip_sensors(df)

    # STEP 2: compute Taux with corrected formula
    df = compute_taux_conv_v3(df)

    # STEP 3: validate intermediates
    valid = df.dropna(subset=['Taux_conv_global', '_SO2_pct_entree'])
    print(f"\n[INTERMEDIATE DIAGNOSTICS] ({len(valid)} rows with valid Taux):")
    print(f"  Debit soufre:   {df['_debit_soufre_kgh'].dropna().describe()[['min','mean','max']].round(1).to_string()}")
    print(f"  SO2 entree:     min={df['_SO2_pct_entree'].min():.3f}%  mean={df['_SO2_pct_entree'].mean():.3f}%  max={df['_SO2_pct_entree'].max():.3f}%")
    print(f"  SO2 stack:      min={df['_SO2_stack_pct'].min():.5f}%  mean={df['_SO2_stack_pct'].mean():.5f}%  max={df['_SO2_stack_pct'].max():.5f}%")
    print(f"  Taux (all):     min={valid['Taux_conv_global'].min():.4f}%  mean={valid['Taux_conv_global'].mean():.4f}%  max={valid['Taux_conv_global'].max():.4f}%")

    # STEP 4: engineering features
    df = compute_engineering_features(df)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # STEP 5: build output
    df_out = build_output_df(df)
    n_total = len(df_out)
    df_out = df_out.dropna(subset=['Taux_conv_global'])

    # STEP 6: physical filters
    diag = df[['Date','_SO2_stack_pct','_SO2_pct_entree','_debit_soufre_kgh']].set_index('Date')
    df_out = df_out.join(diag, on='Date', how='left')
    mask_neg    = df_out['_SO2_stack_pct'] < 0
    mask_low_in = df_out['_SO2_pct_entree'] < 3.0    # < 3% SO2 inlet unrealistic for DCDA burner
    mask_taux_lo= df_out['Taux_conv_global'] < 90     # exclude transient/fault
    mask_taux_hi= df_out['Taux_conv_global'] > 100    # physically impossible
    bad = mask_neg | mask_low_in | mask_taux_lo | mask_taux_hi

    print(f"\n[PHYSICAL FILTERS]:")
    print(f"   Neg SO2 sensor:     {mask_neg.sum()}")
    print(f"   SO2 inlet < 3%:     {mask_low_in.sum()}")
    print(f"   Taux < 90%:         {mask_taux_lo.sum()}")
    print(f"   Taux > 100%:        {mask_taux_hi.sum()}")
    print(f"   Total bad:          {bad.sum()} / {len(df_out)}")

    df_out = df_out[~bad].drop(columns=['_SO2_stack_pct','_SO2_pct_entree','_debit_soufre_kgh'])

    print(f"\n[RESULT] {len(df_out)} clean rows")
    print(f"  Taux_conv_global: min={df_out['Taux_conv_global'].min():.4f}%  "
          f"mean={df_out['Taux_conv_global'].mean():.4f}%  "
          f"max={df_out['Taux_conv_global'].max():.4f}%  "
          f"std={df_out['Taux_conv_global'].std():.4f}%")

    # STEP 7: spot check
    print("\n[SPOT CHECK] First 15 rows:")
    print(df_out[['Date','_SO2_pct_entree' if '_SO2_pct_entree' in df_out.columns else 'Taux_conv_global',
                  'Taux_conv_global']].head(15).to_string(index=False)
          if '_SO2_pct_entree' not in df_out.columns else
          df_out[['Date','Taux_conv_global']].head(15).to_string(index=False))

    # STEP 8: save
    debug_df = df[['Date','_debit_soufre_kgh','_vol_SO2_Nm3h',
                   '_SO2_pct_entree','_SO2_stack_pct','Taux_conv_global']].dropna(subset=['Taux_conv_global'])
    with pd.ExcelWriter('result_book2_clean.xlsx', engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='ML_Ready', index=False)
        debug_df.to_excel(writer, sheet_name='Taux_Diagnostics', index=False)

    print(f"\n[DONE] result_book2_clean.xlsx saved — {len(df_out)} rows × {len(df_out.columns)} cols")
    print("=" * 65)


if __name__ == '__main__':
    main()
