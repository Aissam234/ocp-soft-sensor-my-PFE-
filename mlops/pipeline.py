"""
=============================================================================
  mlops/pipeline.py  —  ZenML Pipeline: soft_sensor_training_pipeline
=============================================================================
Chains the four ZenML steps into a fully reproducible, cacheable pipeline:

    load_scada_data → preprocess_data → train_model → evaluate_model

Each step output is tracked as a versioned ZenML artifact. If a step's
inputs/code haven't changed since the last run, ZenML will restore its
outputs from the artifact store (caching) — skipping re-execution.

When orchestrated by Apache Airflow, each step maps to an Airflow task
within a DAG, with dependencies derived from the step output graph.
"""
from zenml import pipeline
from zenml.logger import get_logger

from mlops.steps.ingest import load_scada_data
from mlops.steps.preprocess import preprocess_data
from mlops.steps.train import train_model
from mlops.steps.evaluate import evaluate_model

logger = get_logger(__name__)

MLFLOW_EXPERIMENT = "SulfuricAcid_SoftSensor_v7"


@pipeline(name="soft_sensor_training_pipeline", enable_cache=True)

def soft_sensor_pipeline(
    # ── Data source config ────────────────────────────────────────────────
    dataset_path: str,
    sheet_name: str | None,
    target_col: str,
    min_taux: float,
    # ── Model config ──────────────────────────────────────────────────────
    is_6h: bool,
    logit_lo: float | None,
    model_suffix: str,
    # ── Preprocessing config ──────────────────────────────────────────────
    test_size: float = 0.2,
    prune_thr: float = 0.0001,
) -> None:
    """
    End-to-end training pipeline for the SP3 Sulfuric Acid Soft-Sensor.

    Steps
    -----
    1. load_scada_data   — Load and quality-filter the raw SCADA Excel file.
    2. preprocess_data   — Feature engineering (v7), pruning, train/test split.
    3. train_model       — Optuna HPO × 4 base models → NNLS stacking.
    4. evaluate_model    — Test-set metrics → MLflow + model serialisation.

    Args:
        dataset_path:  Path to the source .xlsx file.
        sheet_name:    Excel sheet name (None = first sheet).
        target_col:    Target conversion-rate column name.
        min_taux:      Minimum conversion-rate quality threshold.
        is_6h:         True = 6H model (14 sensors), False = daily (12 sensors).
        logit_lo:      Logit transform lower bound. None = no transform.
        model_suffix:  '6h' or 'daily'.
        test_size:     Train/test split ratio (default 20% held out).
        prune_thr:     Feature importance pruning threshold.
    """
    # Step 1 — Ingest
    raw_data = load_scada_data(
        dataset_path=dataset_path,
        sheet_name=sheet_name,
        target_col=target_col,
        min_taux=min_taux,
    )

    # Step 2 — Preprocess
    (
        X_train,
        X_test,
        y_train,
        y_test_transformed,
        y_test_raw,
        selected_features,
    ) = preprocess_data(
        raw_data=raw_data,
        target_col=target_col,
        is_6h=is_6h,
        logit_lo=logit_lo,
        test_size=test_size,
        prune_thr=prune_thr,
    )

    # Step 3 — Train
    (
        base_xgb,
        base_lgbm,
        base_et,
        base_mlp,
        scaler,
        meta_nnls_info,
        meta_ridge,
        hyperparams,
    ) = train_model(
        X_train=X_train,
        y_train=y_train,
        model_suffix=model_suffix,
        mlflow_experiment=MLFLOW_EXPERIMENT,
    )

    # Step 4 — Evaluate + Persist
    evaluate_model(
        X_test=X_test,
        y_test_transformed=y_test_transformed,
        y_test_raw=y_test_raw,
        selected_features=selected_features,
        base_xgb=base_xgb,
        base_lgbm=base_lgbm,
        base_et=base_et,
        base_mlp=base_mlp,
        scaler=scaler,
        meta_nnls_info=meta_nnls_info,
        meta_ridge=meta_ridge,
        model_suffix=model_suffix,
        logit_lo=logit_lo,
        mlflow_experiment=MLFLOW_EXPERIMENT,
    )

    logger.info(
        f"[pipeline] soft_sensor_pipeline ({model_suffix}) completed. "
        "Models serialised and MLflow run logged."
    )
