# 🧮 Soft-Sensor Feature Dictionary
*Comprehensive documentation of the machine learning feature engineering pipeline for the Sulfuric Acid Conversion Soft-Sensor.*

---

## 🏗️ 1. Raw SCADA Sensor Inputs
These are the physical process variables collected directly from the DCS/SCADA historians. They form the base dataset prior to any mathematical augmentation.

### Base Variables (All Models)
| Feature Name | Description | Physical Unit |
|--------------|-------------|---------------|
| `T 1 Entrante de gaz catalyseur` | Temperature entering catalytic bed 1 | °C |
| `T 2 Entrante gaz catalyseur` | Temperature entering catalytic bed 2 | °C |
| `T 4 Entrante de gaz catalyseur` | Temperature entering catalytic bed 4 | °C |
| `P 1 Entrante de gaz catalyseur` | Pressure entering catalytic bed 1 | mmH2O |
| `P 2 Entrante de gaz catalyseur` | Pressure entering catalytic bed 2 | mmH2O |
| `P 3 Entrante de gaz catalyseur` | Pressure entering catalytic bed 3 | mmH2O |
| `P4 Entrante de gaz catalyseur` | Pressure entering catalytic bed 4 | mmH2O |
| `DP_total` | Total differential pressure across the entire converter | mmH2O |
| `DP_lit_3` | Differential pressure specifically across bed 3 (used across all bases) | mmH2O |
| `Cadence` | Production rate / plant load | % |
| `Débit d'air` | Main combustion/process air flow rate | Nm³/h |
| `RPM turbine` | Speed of the main gas blower turbine | RPM |

### High-Resolution Sub-Bed Variables (6h Ensemble & Enriched Daily Model)
| Feature Name | Description | Physical Unit |
|--------------|-------------|---------------|
| `DP_lit_1` | Differential pressure specifically across bed 1 | mmH2O |
| `DP_lit_2` | Differential pressure specifically across bed 2 | mmH2O |

*(Note: The standard Daily formulation initially masked `DP_lit_1` and `DP_lit_2`, relying only on the 12 base features. The Enriched Daily formulation inherits all 14 features.)*

---

## 🧬 2. Global Engineered Features (v6 Core)
These features mathematically capture the physical dynamics (thermodynamics, fluid mechanics) inside the catalytic converter, helping tree-based models learn relationship geometries without needing deep splits.

| Engineered Feature | Mathematical Formula | Physical Insight Captured |
|--------------------|----------------------|---------------------------|
| **`P_ratio_1_4`** | `P1 / P4` | Overall compression ratio driving the gas through the beds. |
| **`P_ratio_2_3`** | `P2 / P3` | Pressure transition ratio through the middle converter stages. |
| **`Pressure_drop_pct`** | `((P1 - P4) / P1) * 100` | Percentage of inlet pressure consumed by flow resistance across all beds. |
| **`T_delta_12`** | `T2 - T1` | Temperature gradient between beds 1 and 2, acting as a proxy for exothermic SO2 oxidation progression early in the reactor. |
| **`T_delta_14`** | `T4 - T1` | Overall thermal gradient across the measured beds. |
| **`T_sum_beds12`** | `T1 + T2` | Measurement of early-stage thermal mass loading. |
| **`T_mean_all`** | `(T1 + T2 + T4) / 3` | Average bulk operating temperature of the reactor. |
| **`T_range`** | `max(T1, T2, T4) - min(T1, T2, T4)` | Maximum thermal disparity across beds. Acts as a proxy for cooling efficiency or uneven catalyst aging. |
| **`Air_Cadence_ratio`** | `Air / Cadence` | Evaluates stoichiometric air availability relative to sulfur loading. Crucial for determining if oxidation is O2-limited. |
| **`Air_per_DP`** | `Air / DP_total` | Plant permeability index. Lower values indicate increased resistance (dust fouling, catalyst crusting). |
| **`Cadence_RPM`** | `Cadence * RPM` | Power/Load coupling factor to detect blower efficiency. |
| **`T1_x_P1`** | `(T1 * P1) / 1e6` | Early bed kinetic energy proxy (pressure × temperature). |
| **`T2_x_Air`** | `(T2 * Air) / 1e8` | Mid-stage heat removal capacity surrogate. |
| **`Cadence_sq`** | `Cadence²` | Polynomial term representing the non-linear relationship between production load and kinetic reaction constraints (residence time). |

---

## 🔬 3. Advanced Engineered Features (v7 Proxies)
Introduced in the latest model iteration to further untangle complex collinearities, explicitly encoding gradients and domain-knowledge proxies for SO2 loading.

| Engineered Feature | Mathematical Formula | Physical Insight Captured |
|--------------------|----------------------|---------------------------|
| **`SO2_load_proxy`** | `(Cadence * Air) / 1e6` | A surrogate for total volumetric SO2 gas mass flowing into the reactor per unit of time. |
| **`T_gradient_24`** | `T4 - T2` | Thermal behavior of the deeper catalytic layers where final thermodynamic equilibrium constraints dominate. |
| **`P_gradient_12`** | `(P1 - P2) / P1` | Fractional pressure loss specifically isolated heavily to the first bed (high dust, high stress area). |
| **`P_gradient_23`** | `(P2 - P3) / P2` | Fractional pressure loss isolated to the intermediate reaction stages. |
| **`RPM_per_cadence`** | `RPM / Cadence` | Blower workload per unit of production. Identifies flow anomalies. |
| **`T1_sq`** | `T1² / 1e4` | Captures non-linear thermal runaway or equilibrium impacts originating at the inlet bed. |
| **`P1_x_cadence`** | `(P1 * Cadence) / 1e4` | Inlet momentum and load stress metric. |
| **`air_sqrt`** | `sqrt(Air)` | Damps large variance in air blower volumes, helping tree algorithms make more stable node splits at high altitudes. |
| **`T_mean_x_pressure`** | `(T_mean_all * P1) / 1e6` | Bulk thermodynamic state variable approximating total internal reactor energy density. |

---

## 🎯 4. Bed-Specific Resolution (6H / Enriched Models Only)
Because `DP_lit_1` and `DP_lit_2` represent high-resolution sub-bed metrics, the models that include them calculate additional derived geometry.

| Engineered Feature | Mathematical Formula | Physical Insight Captured |
|--------------------|----------------------|---------------------------|
| **`DP_ratio_13`** | `DP_lit_1 / DP_lit_3` | Structural resistance balance comparing the highly-fouled inlet bed to the deep bed. |
| **`DP_ratio_12`** | `DP_lit_1 / DP_lit_2` | Early-stage bed fouling ratio. Often indicates specific crusting events isolated to Bed 1. |
| **`DP_pct_bed1`** | `(DP_lit_1 / DP_total) * 100` | Percentage of total pressure drop belonging exclusively to Bed 1. A key indicator of when Bed 1 needs screening/cleaning. |
| **`DP_per_air`** | `DP_total / Air` | Absolute resistance profile across the reactor. |
| **`DP_total_per_cadence`** | `DP_total / Cadence` | Tracks if pressure drop is scaling linearly with production load. |
| **`DP3_x_T4`** | `(DP_lit_3 * T4) / 1e4` | Combines deep-bed pressure resistance with deep-bed temperature. Can signal late-stage vanadium sintering or channeling. |

---

## 🛠️ Summary Matrix by Model

The resulting models dynamically compose different numbers of features based on input availability during inference:

| Context | Base Raw Inputs | v6 Features | v7 Features | Sub-Bed Features | Total Features |
|---------|-----------------|-------------|-------------|------------------|----------------|
| **6h Ensemble (Standard)** | 14 | 14 | 9 | 6 | **43** (Used: 38 post-selection*) |
| **Daily Ensemble (Historical)** | 12 | 14 | 9 | 0 | **35** (Used: 31 post-selection*) |
| **Daily Ensemble (Enriched)** | 14 | 14 | 9 | 6 | **43** |

*\* The final production models utilize automated feature selection (e.g., removing static columns or utilizing SHAP importance cutoffs) bringing the final active column count to 38 for the 6h model and 31 for the standard Daily model in the Meta-Stack.*
