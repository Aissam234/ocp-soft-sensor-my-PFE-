"""
=============================================================================
  mlops/steps/ingest.py  —  ZenML Step: Load SCADA Data
=============================================================================
Reads the raw Excel dataset (6h or daily) from disk, applies the minimum
quality filter (Taux >= min_taux), and returns a clean Pandas DataFrame.
"""
import os
from typing import Annotated

import pandas as pd
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def load_scada_data(
    dataset_path: str,
    sheet_name: str | None,
    target_col: str,
    min_taux: float,
) -> Annotated[pd.DataFrame, "raw_data"]:
    """
    Load SCADA data from an Excel file and apply a minimum quality filter.

    Args:
        dataset_path:  Absolute (or relative) path to the .xlsx file.
        sheet_name:    Excel sheet to read. Pass None to read the first sheet.
        target_col:    Name of the conversion-rate column (e.g. 'Taux_conv_global').
        min_taux:      Minimum conversion rate threshold for row inclusion.

    Returns:
        A filtered, clean Pandas DataFrame ready for preprocessing.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"[ingest] Dataset not found at path: {dataset_path}"
        )

    logger.info(f"[ingest] Reading: {dataset_path}  (sheet={sheet_name})")
    df = (
        pd.read_excel(dataset_path, sheet_name=sheet_name)
        if sheet_name
        else pd.read_excel(dataset_path)
    )

    n_before = len(df)
    df = df[df[target_col] >= min_taux].copy()
    n_after = len(df)

    logger.info(
        f"[ingest] Rows after quality filter (>= {min_taux}%): "
        f"{n_after} / {n_before}  "
        f"target=[{df[target_col].min():.4f}–{df[target_col].max():.4f}]"
    )
    return df
