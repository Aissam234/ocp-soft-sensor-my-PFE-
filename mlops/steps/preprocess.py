"""
=============================================================================
  mlops/steps/preprocess.py  —  ZenML Step: Feature Engineering & Splitting
=============================================================================
Applies the full v7 feature engineering pipeline (thermodynamic ratios,
interaction terms, SO2 proxy, etc.), prunes low-importance features via
a fast XGBoost gain scan, then splits into train / test sets.

Mirrors the logic from advanced_ensemble_v7.py::engineer() and prune()
but is fully self-contained and deterministic (SEED-locked).
"""
from typing import Annotated, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)

SEED = 42

# ─── Sensor lists (kept in sync with advanced_ensemble_v7.py) ─────────────
BASE_UI = [
    "T 1 Entrante de gaz catalyseur", "T 2 Entrante gaz catalyseur",
    "T 4 Entrante de gaz catalyseur",
    "P 1 Entrante de gaz catalyseur", "P 2 Entrante de gaz catalyseur",
    "P 3 Entrante de gaz catalyseur", "P4 Entrante de gaz catalyseur",
    "DP_total", "DP_lit_1", "DP_lit_2", "DP_lit_3",
    "Cadence", "Débit d'air", "RPM turbine",
]
BASE_DAILY = [c for c in BASE_UI if c not in ("DP_lit_1", "DP_lit_2")]


def _engineer(df: pd.DataFrame, is_6h: bool) -> pd.DataFrame:
    """Full v7 feature engineering — mirrors advanced_ensemble_v7.py::engineer()."""
    df = df.copy()
    T1, T2, T4 = (df["T 1 Entrante de gaz catalyseur"],
                   df["T 2 Entrante gaz catalyseur"],
                   df["T 4 Entrante de gaz catalyseur"])
    P1, P2, P3, P4 = (df["P 1 Entrante de gaz catalyseur"],
                       df["P 2 Entrante de gaz catalyseur"],
                       df["P 3 Entrante de gaz catalyseur"],
                       df["P4 Entrante de gaz catalyseur"])
    DP, Cd, Ar, RP = (df["DP_total"], df["Cadence"],
                       df["Débit d'air"], df["RPM turbine"])

    # v6 features
    df["P_ratio_1_4"]       = P1 / (P4 + 1e-6)
    df["P_ratio_2_3"]       = P2 / (P3 + 1e-6)
    df["Pressure_drop_pct"] = (P1 - P4) / (P1 + 1e-6) * 100
    df["T_delta_12"]        = T2 - T1
    df["T_delta_14"]        = T4 - T1
    df["T_sum_beds12"]      = T1 + T2
    df["T_mean_all"]        = (T1 + T2 + T4) / 3.0
    df["T_range"]           = (
        df[["T 1 Entrante de gaz catalyseur", "T 2 Entrante gaz catalyseur",
            "T 4 Entrante de gaz catalyseur"]].max(axis=1) -
        df[["T 1 Entrante de gaz catalyseur", "T 2 Entrante gaz catalyseur",
            "T 4 Entrante de gaz catalyseur"]].min(axis=1)
    )
    df["Air_Cadence_ratio"] = Ar / (Cd + 1e-6)
    df["Air_per_DP"]        = Ar / (DP + 1e-6)
    df["Cadence_RPM"]       = Cd * RP
    df["T1_x_P1"]           = T1 * P1 / 1e6
    df["T2_x_Air"]          = T2 * Ar / 1e8
    df["Cadence_sq"]        = Cd ** 2

    # v7 new features
    df["SO2_load_proxy"]    = Cd * Ar / 1e6
    df["T_gradient_24"]     = T4 - T2
    df["P_gradient_12"]     = (P1 - P2) / (P1 + 1e-6)
    df["P_gradient_23"]     = (P2 - P3) / (P2 + 1e-6)
    df["RPM_per_cadence"]   = RP / (Cd + 1e-6)
    df["T1_sq"]             = T1 ** 2 / 1e4
    df["P1_x_cadence"]      = P1 * Cd / 1e4
    df["air_sqrt"]          = np.sqrt(np.abs(Ar))
    df["T_mean_x_pressure"] = df["T_mean_all"] * P1 / 1e6

    if is_6h:
        df["DP_ratio_13"]          = df["DP_lit_1"] / (df["DP_lit_3"] + 1e-6)
        df["DP_ratio_12"]          = df["DP_lit_1"] / (df["DP_lit_2"] + 1e-6)
        df["DP_pct_bed1"]          = df["DP_lit_1"] / (DP + 1e-6) * 100
        df["DP_per_air"]           = DP / (Ar + 1e-6)
        df["DP_total_per_cadence"] = DP / (Cd + 1e-6)
        df["DP3_x_T4"]             = df["DP_lit_3"] * T4 / 1e4

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


def _feat_names(is_6h: bool) -> list[str]:
    base = BASE_UI if is_6h else BASE_DAILY
    eng = [
        "P_ratio_1_4", "P_ratio_2_3", "Pressure_drop_pct",
        "T_delta_12", "T_delta_14", "T_sum_beds12", "T_mean_all", "T_range",
        "Air_Cadence_ratio", "Air_per_DP", "Cadence_RPM",
        "T1_x_P1", "T2_x_Air", "Cadence_sq",
        "SO2_load_proxy", "T_gradient_24", "P_gradient_12", "P_gradient_23",
        "RPM_per_cadence", "T1_sq", "P1_x_cadence", "air_sqrt",
        "T_mean_x_pressure",
    ]
    if is_6h:
        eng += ["DP_ratio_13", "DP_ratio_12", "DP_pct_bed1", "DP_per_air",
                "DP_total_per_cadence", "DP3_x_T4"]
    return base + eng


def _prune(X_tr: pd.DataFrame, y_tr: pd.Series,
           all_features: list[str], thr: float = 0.0001) -> list[str]:
    """Gain-based XGBoost feature pruning to drop noisy predictors."""
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                     tree_method="hist", random_state=SEED, verbosity=0)
    m.fit(X_tr, y_tr)
    imp  = pd.Series(m.get_booster().get_score(importance_type="gain"),
                     index=all_features).reindex(all_features, fill_value=0)
    norm = imp / (imp.sum() + 1e-9)
    kept = norm[norm >= thr].index.tolist()
    logger.info(f"[preprocess] Feature pruning: {len(kept)}/{len(all_features)} kept")
    return kept


def _logit_transform(y: np.ndarray, lo: float = 98.0) -> np.ndarray:
    eps = 1e-6
    y_  = np.clip((y - lo) / (100.0 - lo), eps, 1 - eps)
    return np.log(y_ / (1 - y_))


@step
def preprocess_data(
    raw_data: pd.DataFrame,
    target_col: str,
    is_6h: bool,
    logit_lo: float | None,
    test_size: float = 0.2,
    prune_thr: float = 0.0001,
) -> Tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series,    "y_train_transformed"],
    Annotated[pd.Series,    "y_test_transformed"],
    Annotated[pd.Series,    "y_test_raw"],
    Annotated[list,         "selected_features"],
]:
    """
    Engineer features, prune low-importance predictors, apply optional logit
    transform, and split into train / test sets.

    Args:
        raw_data:    Output from the load_scada_data step.
        target_col:  Name of the conversion-rate column.
        is_6h:       True → include DP_lit_1/2/3-based features (6h model).
        logit_lo:    Lower bound for logit transform. None → no transform.
        test_size:   Fraction of data to hold out for testing.
        prune_thr:   Minimum normalised gain to keep a feature.

    Returns:
        Train/test feature matrices, transformed + raw target arrays,
        and the list of selected feature names.
    """
    base = BASE_UI if is_6h else BASE_DAILY
    raw_data = raw_data.dropna(subset=base)

    df_eng   = _engineer(raw_data, is_6h)
    all_feat = _feat_names(is_6h)

    X       = df_eng[all_feat]
    y_raw   = df_eng[target_col]
    y_t     = _logit_transform(y_raw.values, lo=logit_lo) if logit_lo else y_raw.values

    X_tr, X_te, yt_tr, yt_te, yr_tr, yr_te = train_test_split(
        X, y_t, y_raw.values, test_size=test_size, random_state=SEED
    )

    yt_tr_s = pd.Series(yt_tr, index=X_tr.index)
    selected = _prune(X_tr, yt_tr_s, all_feat, thr=prune_thr)

    logger.info(
        f"[preprocess] Train={len(X_tr)}  Test={len(X_te)}  "
        f"Features={len(selected)}/{len(all_feat)}"
    )

    return (
        X_tr[selected],
        X_te[selected],
        yt_tr_s,
        pd.Series(yt_te, index=X_te.index),
        pd.Series(yr_te, index=X_te.index),
        selected,
    )
