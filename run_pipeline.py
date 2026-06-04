"""
=============================================================================
  run_pipeline.py  —  Pipeline Execution Entry Point
=============================================================================
Execute with:
    python run_pipeline.py           # trains both 6h + daily models
    python run_pipeline.py 6h        # trains only the 6h model
    python run_pipeline.py daily     # trains only the daily model

The script is stack-aware: it will use whatever ZenML stack is active
(local / Airflow / any other registered orchestrator).
"""
import os
import sys

# Ensure project root is on the path so mlops.* imports resolve correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlops.pipeline import soft_sensor_pipeline

# ─── Dataset paths (relative to project root) ─────────────────────────────
PATH_6H    = "6h_training_set_clean.xlsx"
PATH_DAILY = "daily_training_set_clean.xlsx"
TARGET_COL = "Taux_conv_global"


def run_6h() -> None:
    """Launch the 6-Hour ensemble training pipeline."""
    print("\n" + "=" * 60)
    print("  Launching: soft_sensor_pipeline  [6h model]")
    print("=" * 60)
    soft_sensor_pipeline(
        dataset_path=PATH_6H,
        sheet_name=None,     # auto-detect first sheet
        target_col=TARGET_COL,
        min_taux=98.5,
        is_6h=True,
        logit_lo=98.0,       # logit transform lower bound
        model_suffix="6h",
        test_size=0.2,
        prune_thr=0.0001,
    )


def run_daily() -> None:
    """Launch the Daily ensemble training pipeline."""
    print("\n" + "=" * 60)
    print(f"  Launching: soft_sensor_pipeline  [daily model]  ({PATH_DAILY})")
    print("=" * 60)
    soft_sensor_pipeline(
        dataset_path=PATH_DAILY,
        sheet_name=None,
        target_col=TARGET_COL,
        min_taux=99.0,
        is_6h=False,         # daily has 12 sensors
        logit_lo=None,       # no logit for daily
        model_suffix="daily",
        test_size=0.2,
        prune_thr=0.0001,
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"

    if mode in ("both", "6h"):
        run_6h()
    if mode in ("both", "daily"):
        run_daily()

    print("\n[run_pipeline] All requested pipelines completed.")
    print("  → Restart app.py to hot-load the new ensemble models.")
