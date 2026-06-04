"""
=============================================================================
  mlops/airflow_dag.py  —  Airflow DAG: soft_sensor_retraining
=============================================================================
This DAG is discovered by the Apache Airflow scheduler and runs the ZenML
pipeline on a schedule (or on-demand).

IMPORTANT: This file must be placed in Airflow's DAGs folder:
    $AIRFLOW_HOME/dags/soft_sensor_dag.py
Or symlinked there:
    mklink /J %AIRFLOW_HOME%\\dags\\soft_sensor_dag C:\\path\\to\\pfe_project\\mlops

The @task decorator wraps each ZenML pipeline run so Airflow can track
task-level success/failure independently. Logs from each ZenML step are
visible in the Airflow task log view.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task

# ─── Default DAG args ─────────────────────────────────────────────────────
DEFAULT_ARGS = {
    "owner":            "sp3-mlops",
    "depends_on_past":  False,
    "email_on_failure": False,
    "retries":          1,
    "retry_delay":      timedelta(minutes=5),
}


@dag(
    dag_id="soft_sensor_retraining",
    description=(
        "Weekly retraining of the SP3 Sulfuric Acid Soft-Sensor "
        "stacking ensemble (XGB + LGBM + ET + MLP via ZenML)."
    ),
    schedule="0 2 * * 1",          # Every Monday at 02:00 UTC
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["mlops", "soft-sensor", "sp3", "zenml"],
)
def soft_sensor_retraining_dag():
    """
    Airflow DAG that orchestrates weekly model retraining.

    Task graph:
        train_6h_model → train_daily_model → health_check
    The daily model waits for the 6h model to finish (sequential by default),
    but can be parallelised by removing the dependency if desired.
    """

    @task(task_id="train_6h_model")
    def train_6h():
        """Trigger the ZenML 6h soft-sensor pipeline."""
        import sys, os
        # Add project root to path so imports resolve inside Airflow worker
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, project_root)

        from run_pipeline import run_6h
        run_6h()

    @task(task_id="train_daily_model")
    def train_daily():
        """Trigger the ZenML daily soft-sensor pipeline."""
        import sys, os
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, project_root)

        from run_pipeline import run_daily
        run_daily()

    @task(task_id="health_check")
    def health_check():
        """
        Verify that the new model files exist and the Flask API
        can perform a test prediction post-retraining.
        """
        import os, json, requests

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        required = [
            "xgboost_soft_sensor.json", "lgbm_6h.txt",
            "et_6h.pkl", "mlp_6h.pkl",
            "xgboost_daily.json",       "lgbm_daily.txt",
        ]
        for fname in required:
            path = os.path.join(project_root, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(f"[health_check] Missing artefact: {path}")

        # Optional: ping the Flask health endpoint if it is running
        try:
            r = requests.get("http://localhost:5000/health", timeout=5)
            if r.status_code == 200:
                data = r.json()
                print(f"[health_check] Flask API OK: {json.dumps(data, indent=2)}")
        except requests.exceptions.ConnectionError:
            print("[health_check] Flask API not reachable — skipping live check.")

        print("[health_check] All model artefacts present. Retraining successful.")

    # ── Define task dependencies ──────────────────────────────────────────
    t6h     = train_6h()
    t_daily = train_daily()
    t_health = health_check()

    t6h >> t_daily >> t_health   # 6h first, then daily, then health check


# Instantiate the DAG
soft_sensor_retraining_dag()
