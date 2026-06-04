"""
=============================================================================
  clean_book1.py — Book1.xlsx Daily Dataset Cleaning Pipeline
=============================================================================
  Source: Book1.xlsx (1213 daily rows, 28 columns, 2023-01-01 → 2026-04-27)
  Target: daily_training_set_clean.xlsx  (same schema as dayli_training_set.xlsx)

  Key issues found in Book1:
    1. Date column is Excel serial float — needs conversion
    2. Numeric columns stored as `object` (mixed str/float/int in cells)
       → convert with str.replace(',', '.') and pd.to_numeric
    3. `Débit d'air` column name has encoding issue (Dé→D\xe9bit)
    4. 5 rows with all-NaN sensor data (instrument dropout rows)
    5. Physical outliers: T sensors < 300°C, P sensors < 5 mmH₂O,
       Cadence < 3 t/d = shutdown, RPM < 3000 = blower off
    6. Débit d'air has extreme spikes (up to ±845M Nm³/h vs median ~200k)
    7. Temperature HRS has spikes to ±3276°C (sensor reset value)
    8. DP_total, DP_lit_* derived from P_inlet – P_outlet differences
    9. Target: Taux_conv_global computed from Concentration d'acide sulfurique HRS
       using the formula derived from acid mass balance (same as Book2/clean_book2.py)
       and validated against the 6h model range (98–100%)

  OUTPUT COLUMNS (identical to dayli_training_set.xlsx):
    Date, T1, T2, T4, P1, P2, P3, P4,
    DP_total, DP_lit_1, DP_lit_2, DP_lit_3,
    Cadence, Débit d'air, RPM turbine,
    Taux_conv_global
=============================================================================
"""
import pandas as pd
import numpy as np
import sys

sys.stdout.reconfigure(encoding='utf-8')

# ─── Physical plausibility bounds ─────────────────────────────────────────────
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

# ─── Column name normalisation ────────────────────────────────────────────────
# Book1 uses a broken encoding for 'Débit d'air'; we map it back to the
# canonical name used everywhere else in the project.
COLUMN_RENAMES = {
    "D\xe9bit d'air":   "Débit d'air",   # garbled UTF-8 → canonical
    "D?bit d'air":      "Débit d'air",
    "Dbit d'air":       "Débit d'air",
}


# ─── Step 1: Load ─────────────────────────────────────────────────────────────
def load_book1(path='Book1.xlsx'):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()

    # Fix encoding issues in column names
    df.rename(columns=COLUMN_RENAMES, inplace=True)

    # Convert Excel serial date to datetime
    # Excel epoch: 1899-12-30, .291667 ≈ 07:00 (daily 7am reading)
    df['Date'] = pd.to_datetime(
        pd.Timestamp('1899-12-30') + pd.to_timedelta(df['Date'], unit='D')
    ).dt.normalize()   # floor to midnight for clean daily index

    # Convert all sensor columns from object → float
    # (some cells contain strings like "12,5" or empty strings)
    for col in df.columns:
        if col == 'Date':
            continue
        if df[col].dtype == object:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.strip().str.replace(',', '.', regex=False),
                errors='coerce'
            )
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    print(f"[LOAD] {len(df)} raw rows — Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ─── Step 2: Clip sensor spikes ───────────────────────────────────────────────
def clip_sensors(df):
    clipped = 0
    for col, (lo, hi) in SENSOR_BOUNDS.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        c = mask.sum()
        if c > 0:
            df.loc[mask, col] = np.nan
            clipped += c
            print(f"  [CLIP] {c:>4} spikes in  {col!r}  (valid: {lo}–{hi})")
    print(f"[CLIP] Total {clipped} out-of-range values set to NaN.")
    return df


# ─── Step 3: Compute DP features (inlet – outlet) ─────────────────────────────
def compute_dp_features(df):
    df['DP_lit_1'] = df['P 1 Entrante de gaz catalyseur'] - df['P1 Sortante de gaz catalyseur']
    df['DP_lit_2'] = df['P 2 Entrante de gaz catalyseur'] - df['P2 Sortante de gaz catalyseur']
    df['DP_lit_3'] = df['P 3 Entrante de gaz catalyseur'] - df['P3 Sortante de gaz catalyseur']
    df['DP_lit_4'] = df['P4 Entrante de gaz catalyseur']  - df['P4 Sortante de gaz catalyseur']
    df['DP_total'] = df[['DP_lit_1', 'DP_lit_2', 'DP_lit_3', 'DP_lit_4']].sum(axis=1)

    # Clip nonsensical negative DP values (reversed sensor wiring)
    for dp_col in ['DP_lit_1', 'DP_lit_2', 'DP_lit_3', 'DP_lit_4', 'DP_total']:
        neg = (df[dp_col] < -50)
        if neg.sum() > 0:
            print(f"  [DP FIX] {neg.sum()} negative {dp_col} values → NaN")
            df.loc[neg, dp_col] = np.nan

    return df


# ─── Step 4: Compute target variable ──────────────────────────────────────────
def compute_taux_conv(df):
    """
    Book1 does NOT have SO2 stack concentration in ppm (reliable), BUT it has:
      - Concentration d'acide sulfurique HRS   [% H₂SO₄]
      - Concentration d'acide sulfurique dans la tour finale [% H₂SO₄]
      - Concentration de SO2 dans la tour finale   [ppm SO2]
      - Quantite de soufre dans le four  [cumulative]

    Strategy (matching clean_book2 v3 approach):
      - Use SO2 stack (ppm) + Quantite de soufre for mass balance, same formula
      - Column 'Quantite de soufre dans le four' is cumulative → daily diff
      - Column 'Concentration de SO2 dans la tour finale' is in same ppm scale as Book2

    Physical constants (same as clean_book2.py):
      sulfur molecular weight = 32.06 g/mol
      molar volume Nm³/mol   = 0.022414
      soufre density         = 1800 kg/m³  (molten sulfur, m³ unit)
    """
    M_S   = 32.06       # g/mol
    VM    = 0.022414    # Nm³/mol
    RHO_S = 1800.0      # kg/m³

    col_soufre = [c for c in df.columns if 'soufre' in c.lower()][0]
    col_so2    = [c for c in df.columns if 'so2' in c.lower() and 'finale' in c.lower()][0]
    col_air    = "Débit d'air"

    # Daily diff on cumulative sulfur meter (m³)
    soufre_diff_m3 = df[col_soufre].diff()

    # Validity masks for daily data
    bad = (
        (soufre_diff_m3 < 0)      |   # meter reset / wraparound
        (soufre_diff_m3 > 2000)   |   # >2000 m³/day impossible (≈3.6M kg/day)
        df[col_air].isna()             # air flow clipped to NaN
    )
    soufre_diff_m3 = soufre_diff_m3.where(~bad, np.nan)

    # Mass flow of sulfur (kg/day → kg/h, divide by 24)
    debit_soufre_kgh = (soufre_diff_m3 * RHO_S) / 24.0

    # Moles SO2 per hour
    moles_SO2_h  = debit_soufre_kgh * 1000.0 / M_S

    # Volume SO2 at inlet (Nm³/h)
    vol_SO2_Nm3h = moles_SO2_h * VM

    # SO2 % at converter inlet
    total_gas    = df[col_air] + vol_SO2_Nm3h
    SO2_pct_in   = (vol_SO2_Nm3h / total_gas) * 100.0

    # SO2 % at stack (ppm → %)
    SO2_pct_stack = df[col_so2] / 10000.0

    # Conversion rate
    taux = (1.0 - SO2_pct_stack / SO2_pct_in) * 100.0

    # Store diagnostics
    df['_soufre_diff_m3']  = soufre_diff_m3
    df['_debit_soufre_kgh'] = debit_soufre_kgh
    df['_vol_SO2_Nm3h']    = vol_SO2_Nm3h
    df['_SO2_pct_in']      = SO2_pct_in
    df['_SO2_pct_stack']   = SO2_pct_stack
    df['Taux_conv_global'] = taux

    return df


# ─── Step 5: Shutdown filter & physical validity ───────────────────────────────
def apply_physical_filters(df):
    diag_cols = ['_SO2_pct_stack', '_SO2_pct_in', '_debit_soufre_kgh', 'Taux_conv_global']
    df_valid  = df.dropna(subset=['Taux_conv_global'])

    mask_neg_so2 = df_valid['_SO2_pct_stack'] < 0
    mask_low_in  = df_valid['_SO2_pct_in']    < 2.5     # < 2.5% SO2 inlet = not running
    mask_taux_lo = df_valid['Taux_conv_global'] < 90.0   # shutdown / transient
    mask_taux_hi = df_valid['Taux_conv_global'] > 100.0  # physically impossible

    bad = mask_neg_so2 | mask_low_in | mask_taux_lo | mask_taux_hi

    print(f"\n[PHYSICAL FILTERS]:")
    print(f"   Negative SO2 stack sensor:  {mask_neg_so2.sum()}")
    print(f"   SO2 inlet < 2.5%:           {mask_low_in.sum()}")
    print(f"   Taux_conv_global < 90%:     {mask_taux_lo.sum()}")
    print(f"   Taux_conv_global > 100%:    {mask_taux_hi.sum()}")
    print(f"   Total filtered out:         {bad.sum()} / {len(df_valid)}")

    return df_valid[~bad].copy()


# ─── Step 6: Build final ML-ready DataFrame ────────────────────────────────────
def build_output(df):
    """Select and order columns to match dayli_training_set.xlsx exactly."""
    ml_cols = [
        'Date',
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
        'Taux_conv_global',
    ]
    missing = [c for c in ml_cols if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns in output: {missing}")
    present = [c for c in ml_cols if c in df.columns]
    return df[present].reset_index(drop=True)


# ─── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  BOOK1 DAILY CLEANING PIPELINE")
    print("=" * 65)

    # 1. Load
    df = load_book1('Book1.xlsx')

    # 2. Clip sensor spikes
    print("\n[STEP 2] Clipping sensor spikes...")
    df = clip_sensors(df)

    # 3. Derived DP features
    print("\n[STEP 3] Computing DP features (inlet - outlet)...")
    df = compute_dp_features(df)

    # 4. Compute Taux_conv_global via mass balance
    print("\n[STEP 4] Computing Taux_conv_global via SO2 mass balance...")
    df = compute_taux_conv(df)

    interim_valid = df['Taux_conv_global'].dropna()
    print(f"  Taux (before physical filter): "
          f"min={interim_valid.min():.4f}% "
          f"mean={interim_valid.mean():.4f}% "
          f"max={interim_valid.max():.4f}% "
          f"count={len(interim_valid)}")

    # 5. Physical filters
    df_clean = apply_physical_filters(df)

    # 6. Drop internal diagnostic columns
    df_clean = df_clean.drop(
        columns=[c for c in df_clean.columns if c.startswith('_')],
        errors='ignore'
    )

    # 7. Drop rows with any NaN in the ML feature set
    feature_cols = [
        'T 1 Entrante de gaz catalyseur', 'T 2 Entrante gaz catalyseur',
        'T 4 Entrante de gaz catalyseur', 'P 1 Entrante de gaz catalyseur',
        'P 2 Entrante de gaz catalyseur', 'P 3 Entrante de gaz catalyseur',
        'P4 Entrante de gaz catalyseur', 'DP_total', 'DP_lit_1', 'DP_lit_2',
        'DP_lit_3', 'Cadence', "Débit d'air", 'RPM turbine', 'Taux_conv_global',
    ]
    n_before = len(df_clean)
    df_clean = df_clean.dropna(subset=feature_cols)
    print(f"\n[STEP 7] NaN drop: {n_before - len(df_clean)} rows removed — {len(df_clean)} remain")

    # 8. Build output schema
    df_out = build_output(df_clean)

    # 9. Summary
    print(f"\n{'=' * 65}")
    print(f"[RESULT] Final clean dataset: {len(df_out)} rows × {len(df_out.columns)} columns")
    print(f"  Date range: {df_out['Date'].min().date()} → {df_out['Date'].max().date()}")
    taux = df_out['Taux_conv_global']
    print(f"  Taux_conv_global: min={taux.min():.4f}% | mean={taux.mean():.4f}% | "
          f"max={taux.max():.4f}% | std={taux.std():.4f}%")
    print(f"  Dist ≥99.0%:  {(taux >= 99.0).sum()} rows ({(taux >= 99.0).mean()*100:.1f}%)")
    print(f"  Dist ≥98.5%:  {(taux >= 98.5).sum()} rows ({(taux >= 98.5).mean()*100:.1f}%)")

    print(f"\n[COLUMNS]")
    for c in df_out.columns:
        print(f"  {c}")

    # 10. Save
    with pd.ExcelWriter('daily_training_set_clean.xlsx', engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='ML_Ready', index=False)

        # Debug sheet: keep Taux diagnostics for verification
        debug_cols = ['Date', 'Taux_conv_global', 'Cadence', "Débit d'air", 'RPM turbine']
        df_out[[c for c in debug_cols if c in df_out.columns]].to_excel(
            writer, sheet_name='Summary', index=False
        )

    print(f"\n[DONE] ✅ Saved → daily_training_set_clean.xlsx")
    print(f"  This matches the schema of dayli_training_set.xlsx and is ready for training.")
    print("=" * 65)


if __name__ == '__main__':
    main()
