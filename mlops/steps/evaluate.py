"""
=============================================================================
  mlops/steps/evaluate.py  —  ZenML Step: Evaluate & Persist Artifacts
=============================================================================
Runs the full stacking ensemble on the held-out test set, computes all
production metrics (MAE, RMSE, R², P95, coverage at 0.01% and 0.05%),
logs them to the active MLflow run, and serialises the trained models to
disk so that app.py can hot-load the updated ensemble without a restart.
"""
import json
import os
import pickle
from typing import Annotated, Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


def _logit_inverse(z: np.ndarray, lo: float = 98.0) -> np.ndarray:
    """Inverse logit: ℝ → (lo, 100)."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    return sig * (100.0 - lo) + lo


def _stack_predict(f1, f2, f3, f4, sc, meta_info, X: pd.DataFrame) -> np.ndarray:
    """Run NNLS stacking prediction in transformed space."""
    coefs, oof_sc = meta_info
    Xs  = sc.transform(X.values)
    raw = np.column_stack([
        f1.predict(X),
        f2.booster_.predict(X.values),
        f3.predict(X),
        f4.predict(Xs),
    ])
    raw_s = oof_sc.transform(raw)
    return raw_s @ coefs[:4] + coefs[4]


@step(experiment_tracker="mlflow_tracker")
def evaluate_model(
    # Inputs from preprocess step
    X_test: pd.DataFrame,
    y_test_transformed: pd.Series,
    y_test_raw: pd.Series,
    selected_features: list,
    # Inputs from train step
    base_xgb: Any,
    base_lgbm: Any,
    base_et: Any,
    base_mlp: Any,
    scaler: Any,
    meta_nnls_info: Any,
    meta_ridge: Any,
    # Pipeline config
    model_suffix: str,
    logit_lo: float | None,
    mlflow_experiment: str,
) -> Annotated[dict, "evaluation_metrics"]:
    """
    Evaluate the stacking ensemble on the test set and log all metrics
    to the active MLflow run. Saves serialised models to disk.

    Args:
        X_test:              Held-out feature matrix.
        y_test_transformed:  Logit-transformed test targets (or raw if no transform).
        y_test_raw:          Raw percentage targets for final metric computation.
        selected_features:   List of feature names used by the ensemble.
        base_xgb/lgbm/et/mlp: Fitted base estimators from the train step.
        scaler:              StandardScaler fitted on training data.
        meta_nnls_info:      NNLS coefficients and OOF scaler tuple.
        meta_ridge:          Ridge meta pipeline for app.py compatibility.
        model_suffix:        '6h' or 'daily'.
        logit_lo:            Lower bound for logit back-transform. None → raw.
        mlflow_experiment:   MLflow experiment name for run grouping.

    Returns:
        A dict of evaluation metrics that ZenML stores as a step artifact.
    """
    mlflow.set_experiment(mlflow_experiment)

    # ── Run predictions ────────────────────────────────────────────────────
    p_logit = _stack_predict(
        base_xgb, base_lgbm, base_et, base_mlp,
        scaler, meta_nnls_info, X_test
    )
    p_te = _logit_inverse(p_logit, lo=float(logit_lo)) if logit_lo else p_logit
    p_te = np.clip(p_te, 90.0, 100.0)

    yr   = y_test_raw.values
    res  = np.abs(yr - p_te)

    mae  = mean_absolute_error(yr, p_te)
    rmse = np.sqrt(mean_squared_error(yr, p_te))
    r2   = r2_score(yr, p_te)
    p95  = float(np.percentile(res, 95))
    pct_001 = float((res < 0.01).mean() * 100)
    pct_005 = float((res < 0.05).mean() * 100)

    metrics = {
        "test_mae":          round(mae,  8),
        "test_rmse":         round(rmse, 8),
        "test_r2":           round(r2,   6),
        "p95_error":         round(p95,  8),
        "pct_within_0_01":   round(pct_001, 2),
        "pct_within_0_05":   round(pct_005, 2),
    }

    logger.info(
        f"[evaluate] {model_suffix.upper()} Results — "
        f"MAE={mae:.6f}%  RMSE={rmse:.6f}%  R²={r2:.4f}  P95={p95:.6f}%  "
        f"<0.01%: {pct_001:.1f}%  <0.05%: {pct_005:.1f}%"
    )

    # ── Log metrics to the active ZenML-managed MLflow run ────────────────
    for metric_name, value in metrics.items():
        mlflow.log_metric(metric_name, value)

    # ── Persist model artefacts to disk (app.py hot-loads these) ──────────
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    xgb_json  = os.path.join(base_dir, "xgboost_soft_sensor.json" if model_suffix == "6h" else "xgboost_daily.json")
    lgbm_txt  = os.path.join(base_dir, f"lgbm_{model_suffix}.txt")
    et_pkl    = os.path.join(base_dir, f"et_{model_suffix}.pkl")
    mlp_pkl   = os.path.join(base_dir, f"mlp_{model_suffix}.pkl")
    scaler_pkl= os.path.join(base_dir, f"scaler_{model_suffix}.pkl")
    meta_pkl  = os.path.join(base_dir, f"meta_{model_suffix}.pkl")
    feat_json = xgb_json.replace(".json", "_features.json")

    base_xgb.save_model(xgb_json)
    base_lgbm.booster_.save_model(lgbm_txt)
    with open(et_pkl,     "wb") as fp: pickle.dump(base_et,    fp)
    with open(mlp_pkl,    "wb") as fp: pickle.dump(base_mlp,   fp)
    with open(scaler_pkl, "wb") as fp: pickle.dump(scaler,     fp)
    with open(meta_pkl,   "wb") as fp: pickle.dump(meta_ridge, fp)

    logger.info(f"[evaluate] Model artefacts saved to {base_dir}")

    # ── Log all model files as MLflow artefacts for lineage tracking ──────
    for path in [xgb_json, lgbm_txt, et_pkl, mlp_pkl, scaler_pkl, meta_pkl]:
        mlflow.log_artifact(path, artifact_path=f"models/{model_suffix}")

    # ── Write mlflow_run_<suffix>.json (read by the React MLOps panel) ────
    run_meta = {
        "label":       f"{'6h' if model_suffix=='6h' else 'Daily'} Stacking Ensemble (ZenML)",
        "is_6h":       model_suffix == "6h",
        "mae":         round(mae,  6),
        "rmse":        round(rmse, 6),
        "r2":          round(r2,   4),
        "p95_error":   round(p95,  6),
        "pct_001":     round(pct_001, 1),
        "pct_005":     round(pct_005, 1),
        "n_features":  len(selected_features),
        "features":    selected_features,
        "experiment":  mlflow_experiment,
        "version":     "v7-zenml",
        "pipeline":    "soft_sensor_pipeline",
    }
    run_meta_path = os.path.join(base_dir, f"mlflow_run_{model_suffix}.json")
    with open(run_meta_path, "w", encoding="utf-8") as fp:
        json.dump(run_meta, fp, indent=2, ensure_ascii=False)

    logger.info(f"[evaluate] Run metadata → {run_meta_path}")
    return metrics
