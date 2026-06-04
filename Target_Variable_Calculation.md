# Step-by-step Mathematical Calculation of the Target Variable (`Taux_conv_global`)

This document outlines the strict thermodynamic and stoichiometric pipeline used to dynamically resolve the converter's global conversion efficiency (`Taux_conv_global`) directly from the OCP industrial SCADA infrastructure. This derived mathematical label was used to train the Soft-Sensor ML models for both 6-hour and Daily datasets.

> **Implementation reference:** `clean_book1_6h.py` → `compute_taux_conv_6h()` (6H model) and `clean_book2.py` → `compute_taux_conv_daily()` (Daily model).

---

## 1. Context & Rationale 
The conversion rate of a DCDA (Double Contact Double Absorption) sulfuric acid converter represents the percentage of $SO_2$ gas entering the converter that successfully oxidizes into $SO_3$ gas. 

Since $SO_2$ concentration at the inlet ($SO_2 \% \text{ in}$) cannot be measured directly due to the extreme heat (approx. 1050°C) inside the sulfur furnace, it must be inferred backwards dynamically using mass and molar balances tracked from the liquid sulfur feed pumps and the main combustion air blowers.

---

## 2. Calculation Steps (6-Hour Intevals)

The pipeline uses the timestamped deltas of the SCADA `soufre cumulatif (m³)` sensor across exactly 6 hours to find the true reaction rate. 

### Step 1: Mass Flow Rate of Liquid Sulfur
The SCADA system tracks the cumulative volume of liquid sulfur injected into the burner. We extract the volumetric flow rate and convert it to mass flow.
* **Density of Liquid Sulfur:** $\rho = 1800.0 \text{ kg/m}^3$
* **Delta time:** $\Delta t \approx 6 \text{ hours}$
* **Volume pumped:** $\Delta V_{sulfur} = V(t) - V(t-6)$
* **Calculation:** 
  $$ \text{Mass\_Flow}_{sulfur} (\text{kg/h}) = \left( \frac{\Delta V_{sulfur}}{\Delta t} \right) \times 1800.0 $$

### Step 2: Molar Production of $SO_2$
In the sulfur burner, combustion occurs following $S + O_2 \rightarrow SO_2$. Assuming 100% complete combustion kinetics (standard industrial assumption due to excess air):
* **Molar Mass of Sulfur (S):** $M_S = 32.06 \text{ g/mol}$
* **Calculation:** 
  $$ \text{Moles\_SO}_2(\text{mol/h}) = \left( \text{Mass\_Flow}_{sulfur} \times 1000 \right) / 32.06 $$

### Step 3: Volumetric Gas Flow of $SO_2$ (Standard Conditions)
We convert the molar production back into standard volumetric gas flow ($Nm^3/h$) to match the plant's air blower units.
* **Molar Volume of Ideal Gas at STP:** $V_m = 0.022414 \text{ Nm}^3/\text{mol}$
* **Calculation:**
  $$ \text{Vol\_SO}_2 (\text{Nm}^3/\text{h}) = \text{Moles\_SO}_2 \times 0.022414 $$

### Step 4: $SO_2$ Concentration at Converter Inlet ($SO_2 \% \text{ IN}$)
The total volume of gas entering the first catalyst bed is the sum of the combustion air supplied by the main blower and the newly generated $SO_2$ gas volume.
* **SCADA Sensor:** `Débit d'air` ($Nm^3/h$)
* **Calculation:**
  $$ \text{Total\_Gas\_Entering} = \text{Débit d'air} + \text{Vol\_SO}_2 $$
  $$ SO_2 \%_{inlet} = \left( \frac{\text{Vol\_SO}_2}{\text{Total\_Gas\_Entering}} \right) \times 100 $$

### Step 5: Unconverted $SO_2$ at Stack ($SO_2 \% \text{ OUT}$)
The SCADA gas analyzer at the final stack measures escaping unconverted $SO_2$ emissions in Parts Per Million (PPM). We must normalize it to a percentage format.
* **SCADA Sensor:** `Concentration de SO2 dans la tour finale (ppm)`
* **Calculation:**
  $$ SO_2 \%_{stack} = \frac{SO_2 \text{ (ppm)}}{10000} $$

### Step 6: Global Conversion Efficiency (`Taux_conv_global`)
Finally, the conversion rate is the physical ratio defining how much $SO_2$ was destroyed relative to how much was injected.
* **Calculation:**
  $$ \text{Taux\_conv\_global } (\%) = \left( 1 - \frac{SO_2 \%_{stack}}{SO_2 \%_{inlet}} \right) \times 100 $$

---

## 3. Daily Calculation Alterations
The methodology for the Daily models (`daily_training_set_clean.xlsx`) precisely parallels the 6-hour kinetic calculation. The only mathematical divergence is the integration window:
* Instead of comparing a 6-hour rolling differential ($\Delta V = V_T - V_{T-6}$), the daily records capture the **24-hour mathematical continuous integral** from midnight to midnight.
* Daily sums for `Débit d'air` and `Soufre` volume are aggregated to execute the exact identical stoichiometric pipeline.
* The ML quality threshold is tightened for daily data: only rows with $\text{Taux\_conv\_global} \geq 99.0\%$ are retained for model training (vs. 98.5% for the 6H model).

---

## 4. Pipeline Validity Guardrails

Because SCADA sensors occasionally reset or suffer telemetry drops, the target engineering pipeline executes strict rejection filters **before** label assignment. All five filters are implemented in the actual production cleaning code:

### 4.1 Meter Reset Elimination
Discards rows where the cumulative sulfur meter registers a **negative delta** — indicating a SCADA counter reset or a data transmission artifact:
$$\Delta V_{sulfur} < 0 \implies \text{row rejected}$$

### 4.2 Temporal Gap Rejection
Rejects time spans where the elapsed time between consecutive readings exceeds 8 hours — indicating a plant shutdown, a maintenance window, or a logging gap:
$$\Delta t > 8 \text{ hours} \implies \text{row rejected}$$

### 4.3 Cumulative Sulfur Meter Anomaly
Rejects rows where the 6-hour cumulative sulfur volume exceeds 500 m³ — a physically impossible consumption rate that indicates a meter spike, telemetry corruption, or a counter overflow:
$$\Delta V_{sulfur} > 500 \text{ m}^3 \implies \text{row rejected}$$

> **Note:** Earlier versions of the pipeline used a threshold of 100 m³, which incorrectly discarded valid high-throughput operating points. The threshold was corrected to 500 m³ after dataset validation.

### 4.4 SO₂ Inlet Plausibility Check
Rejects rows where the computed $SO_2\%_{inlet}$ falls below 2.5% — indicating negligible sulfur combustion, a cold-start transient, or a sensor fault on the air flow meter:
$$SO_2\%_{inlet} < 2.5\% \implies \text{row rejected}$$

This filter is critical because a near-zero $SO_2\%_{inlet}$ would produce a mathematically valid but physically meaningless conversion rate (division by a very small number).

### 4.5 Physical Impossibility Bounds
Excludes any calculated efficiency outside the physically achievable range:
* $\text{Taux\_conv\_global} < 90.0\%$: indicates heavy unit upset, cold catalyst, or a transient shutdown state.
* $\text{Taux\_conv\_global} > 100.0\%$: mathematically impossible — caused by sensor miscalibration or extreme transients.
$$\text{Taux\_conv\_global} \notin [90\%, 100\%] \implies \text{row rejected}$$

---

## 5. Physical Constants Summary

| Constant | Symbol | Value | Unit | Source |
|---|---|---|---|---|
| Density of liquid sulfur | $\rho_S$ | 1800.0 | kg/m³ | Industrial standard |
| Molar mass of sulfur | $M_S$ | 32.06 | g/mol | IUPAC |
| Molar volume at STP | $V_m$ | 0.022414 | Nm³/mol | Ideal gas law |
| Combustion assumption | $S + O_2 \to SO_2$ | 100% | — | Excess air in furnace |
| PPM to % conversion | — | ÷ 10,000 | — | Unit normalization |

---

## 6. Code Implementation Reference

The exact Python implementation in `clean_book1_6h.py` (function `compute_taux_conv_6h`, lines 90–125):

```python
M_S, VM, RHO_S = 32.06, 0.022414, 1800.0

dt_hours        = df['Date'].diff().dt.total_seconds() / 3600.0
soufre_diff_m3  = df[col_soufre].diff()

# Guardrails 4.1 / 4.2 / 4.3
bad = (
    (soufre_diff_m3 < 0)   |   # meter reset
    (dt_hours <= 0)         |   # zero-length interval
    (dt_hours > 8)          |   # shutdown gap
    (soufre_diff_m3 > 500)  |   # meter spike (> 500 m³ in 6h)
    df[col_air].isna()          # missing air flow
)

debit_soufre_kgh = (soufre_diff_m3 / dt_clean) * RHO_S       # Step 1
moles_SO2_h      = debit_soufre_kgh * 1000.0 / M_S            # Step 2
vol_SO2_Nm3h     = moles_SO2_h * VM                           # Step 3

total_gas        = df[col_air] + vol_SO2_Nm3h
SO2_pct_in       = (vol_SO2_Nm3h / total_gas) * 100.0         # Step 4
SO2_pct_stack    = df[col_so2] / 10000.0                      # Step 5

taux = (1.0 - SO2_pct_stack / SO2_pct_in) * 100.0             # Step 6

# Guardrail 4.4 — SO2 inlet plausibility
mask_low_in  = df_valid['_SO2_pct_in'] < 2.5

# Guardrail 4.5 — physical bounds
mask_taux_lo = df_valid['Taux_conv_global'] < 90.0
mask_taux_hi = df_valid['Taux_conv_global'] > 100.0
```
