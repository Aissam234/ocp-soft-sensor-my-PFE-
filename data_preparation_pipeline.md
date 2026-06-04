# 🏭 Data Preparation Pipeline
> **From Raw SCADA Export to ML-Ready Training Datasets**  
> *Covers both the **Daily Ensemble** and the **6H Ensemble** models of the Sulfuric Acid Soft-Sensor project.*

---

## 📋 Pipeline Overview

The data preparation process cleans raw plant data, scrubs sensor anomalies, derives physical features, and computes the target conversion rate using a strict thermodynamic mass balance.

| Component | ☀️ Daily Pipeline | 🕒 6-Hour Pipeline |
| :--- | :--- | :--- |
| **Source Data** | `Book1.xlsx` | `Book1_6h.xlsx` |
| **Processor Script** | `clean_book1.py` | `clean_book1_6h.py` |
| **Cleaned Output** | `daily_training_set_clean.xlsx` | `6h_training_set_clean.xlsx` |
| **Target Schema** | `dayli_training_set.xlsx` | `6h_training_set.xlsx` |
| **Raw Samples** | 1,213 *(1 row/day)* | 4,849 *(1 row/6h)* |
| **Final Retained** | **1,081** | **4,279** |
| **Features/Cols** | 16 | 16 |
| **Date Range** | 2023-01-01 → 2026-04-27 | 2023-01-01 → 2026-04-27 |

> [!IMPORTANT]
> **Schema Synchronization:** The output schema of both pipelines is exactly identical (16 columns in the same order). This allows the master `advanced_ensemble_v7.py` script to train on either resolution seamlessly by simply changing the dataset path.

---

## 🏗️ Pipeline Architecture

```mermaid
graph TD
    A[(Raw SCADA Data\nBook1 / Book1_6h)] -->|1. Parse Dates & Coerce Types| B[Raw DataFrame]
    B -->|2. Apply Sensor Bounds| C[Clipped DataFrame]
    C -->|3. Derive Features| D[Added DP Features]
    D -->|4. SO2 Mass Balance| E[Computed Target:\nTaux_conv_global]
    E -->|5. Thermodynamic Check| F[Physically Filtered]
    F -->|6. ML Validation| G[Dropped Residual NaNs]
    G -->|7. Enforce Schema| H[(ML-Ready Dataset\nClean Excel)]
    
    style A fill:#2d3436,stroke:#dfe6e9,color:#fff
    style H fill:#00b894,stroke:#55efc4,color:#fff
    style E fill:#0984e3,stroke:#74b9ff,color:#fff
```

---

## 🗂️ Raw Dataset Structure

Both input files share the same **28-column DCS historian export** format.

| Index | Column Name | Description | Unit |
| :---: | :--- | :--- | :--- |
| `0` | `Date` | Excel serial float (days since 1899-12-30) | — |
| `1` | `Quantite de soufre dans le four` | Cumulative sulfur burned in furnace | m³ |
| `2` | `Concentration de SO2 dans la tour finale` | SO₂ concentration in final absorption tower | ppm |
| `3` | `Cadence` | Production rate (plant load) | t/day |
| `4` | `Concentration O2` | O₂ concentration in process gas | % |
| `5` | `Débit d'air` | Main process air flow (blower) | Nm³/h |
| `6` | `RPM turbine` | Gas blower turbine speed | RPM |
| `7-14` | `T1…T4 Entrante / Sortante` | Inlet & outlet temperatures for each of the 4 beds | °C |
| `15-22`| `P1…P4 Entrante / Sortante` | Inlet & outlet pressures for each of the 4 beds | mmH₂O |
| `23-24`| `Concentration d'acide (HRS / finale)` | Acid concentration at HRS and final tower | % H₂SO₄ |
| `25-26`| `Temperature (HRS / finale)` | Process temperatures at HRS and final tower | °C |

> [!NOTE]
> **Derived Features:** The raw dataset does **not** contain `DP_lit_*`, `DP_total`, or `Taux_conv_global`. These ML-critical features are dynamically derived during the cleaning pipeline.

---

## 🔬 Step-by-Step Execution

### 1️⃣ Load & Parse (`load_book1`)
Raw DCS data contains multiple structural problems that are resolved on load:
- **Date Conversion:** Converts Excel's raw serial float (`44927.291667`) into clean `datetime64` objects (flooring to midnight for daily, rounding to nearest hour for 6H).
- **Encoding Fixes:** Corrects corrupted UTF-8 column headers (e.g., `D\xe9bit d'air` → `Débit d'air`).
- **Type Coercion:** Converts numbers stored as text (e.g., `"12,5"`) by replacing commas with dots and forcing a cast to `float`. Unparseable strings become `NaN`.

### 2️⃣ Sensor Spike Clipping (`clip_sensors`)
Every sensor has a physically plausible operating range based on thermodynamics and historical bounds. Extreme values (sensor faults) are replaced with `NaN`.

> [!WARNING]
> **Missing Data Strategy:** Out-of-bound values are replaced with `NaN`, **never** interpolated or zeroed. Zeroing a broken temperature sensor would falsely instruct the ML model that the reactor is freezing.

<details>
<summary><strong>👉 View Full Sensor Operating Bounds</strong></summary>

| Sensor | Min | Max | Unit | Technical Justification |
| :--- | :--- | :--- | :--- | :--- |
| `T1 Entrante` | 300 | 480 | °C | Reaction window; <300°C indicates a cold startup |
| `T2 Entrante` | 300 | 500 | °C | |
| `T3 Entrante` | 300 | 540 | °C | |
| `T4 Entrante` | 300 | 470 | °C | Deep bed operates slightly cooler |
| `T1-T4 Sortante`| 350 | 650 | °C | Exothermic reaction drives outlet temp significantly higher |
| `P1-P2` | 500 | 7000 | mmH₂O | High pressure in the early processing stages |
| `P3` | 100 | 5500 | mmH₂O | Lower mid-stage pressure |
| `P4` | 50 | 2500 | mmH₂O | Low back-pressure at the final catalyst bed |
| `Cadence` | 3 | 35 | t/day | <3t indicates plant shutdown / standby mode |
| `RPM turbine` | 3000 | 17000 | RPM | <3000 RPM means main blower is deactivated |
| `Débit d'air` | 50k | 450k | Nm³/h | Widened bounds to capture operational peaks without clipping |
| `Temp HRS` | 80 | 250 | °C | Protects against known ±3276°C DCS instrument fault code |
| `Temp finale` | 50 | 136 | °C | |
| `Conc. HRS` | 96.0| 99.99 | % | Standard operational acid band |
| `Conc. finale` | 95.0| 101.0 | % | |
| `Conc. O2` | 2 | 15 | % | Rejects negative values from sensor faults |

</details>

### 3️⃣ Differential Pressure Derivation (`compute_dp_features`)
The resistance to gas flow across the catalyst beds (Differential Pressure or ΔP) is a crucial predictor of catalyst fouling and conversion efficiency.
* $DP_{bed\_i} = P_{inlet\_i} - P_{outlet\_i}$
* $DP_{total} = \Sigma DP_{bed}$

*(Any resulting negative ΔP below -50 mmH₂O is rejected as a reversed sensor wire.)*

### 4️⃣ Target Mass Balance (`compute_taux_conv`)
Because conversion efficiency isn't directly measured, it is mathematically derived via SO₂ mass balance using the following constants:
* $M_S = 32.06$ g/mol *(Molar mass of sulfur)*
* $V_M = 0.022414$ Nm³/mol *(Molar volume at STP)*
* $\rho_S = 1,800$ kg/m³ *(Density of molten sulfur)*

**The Calculation Flow:**
1. **Sulfur Consumption:** $\dot{m}_S = \frac{\Delta V_S \times \rho_S}{\Delta t}$ (Validates against meter resets or wraparounds. Limit: 500m³/6h).
2. **SO₂ Inlet Volume:** $\dot{V}_{SO_2} = \left(\frac{\dot{m}_S \times 1000}{M_S}\right) \times V_M$
3. **SO₂ Inlet %:** $\%SO_{2,in} = \frac{\dot{V}_{SO_2}}{\dot{V}_{air} + \dot{V}_{SO_2}} \times 100$
4. **Target Conversion Rate:** $\text{Taux\_conv\_global} = \left(1 - \frac{\%SO_{2,stack}}{\%SO_{2,in}}\right) \times 100$

### 5️⃣ Physical & ML Validation (`apply_physical_filters`)
After computing the conversion rate, rows are subjected to a final thermodynamic filter:
* Reject if **SO₂ Stack < 0** *(Sensor fault)*
* Reject if **SO₂ Inlet < 2.5%** *(Plant not fully in production)*
* Reject if **Taux < 90%** *(Startup/Shutdown transient state)*
* Reject if **Taux > 100%** *(Mathematical impossibility due to sensor drift)*

Finally, any row still containing a `NaN` in any of the required 15 ML features is dropped to create a 100% dense matrix.

---

## 📊 Row-Count Audit Trail

### ☀️ Daily Model
| Stage | Rows Remaining | Notes |
| :--- | :--- | :--- |
| **Raw Input** | 1,213 | Parsed & sorted |
| **Sensor Clipping** | 1,213 | *1,991 anomalous readings set to NaN* |
| **Taux Computation** | 1,090 | *Lost 123 rows due to meter wraparounds / resets* |
| **Physical Filters** | 1,082 | *Lost 8 rows (thermodynamically impossible states)* |
| **NaN Drop** | 1,081 | *Lost 1 row missing a residual feature* |
| **FINAL OUTPUT** | **1,081** | ✨ **Ready for ML** |

### 🕒 6-Hour Model
| Stage | Rows Remaining | Notes |
| :--- | :--- | :--- |
| **Raw Input** | 4,849 | Parsed & sorted |
| **Sensor Clipping** | 4,849 | *8,508 anomalous readings set to NaN* |
| **Taux Computation** | 4,324 | *Dropped invalid sulfur diffs & missing airflow gaps* |
| **Physical Filters** | 4,285 | *Lost 39 rows (thermodynamically impossible states)* |
| **NaN Drop** | 4,279 | *Lost 6 rows with residual NaN* |
| **FINAL OUTPUT** | **4,279** | ✨ **Ready for ML** |

> [!TIP]
> **Performance Breakthrough:** Previously, the 6H pipeline experienced severe data loss (retaining only ~1,000 rows). This was identified as overly aggressive clipping limits (`Débit d'air` max 350k, `soufre_diff` max 100). By recalibrating these bounds to realistic physical maximums (`Débit d'air` max 450k, `soufre` max 500), the dataset now successfully retains **>88%** of high-quality samples.

---

## 🚀 Running the Pipelines

To re-generate the ML datasets from the raw source files, simply execute the standalone python scripts:

```bash
# Generate daily_training_set_clean.xlsx
python clean_book1.py

# Generate 6h_training_set_clean.xlsx
python clean_book1_6h.py
```

*Requirements: `pandas`, `numpy`, and `openpyxl`.*
