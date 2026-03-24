"""Data loading and train/validation splitting."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exceptions import DataLoadError

logger = logging.getLogger(__name__)


def load_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Parameters
    ----------
    path
        Filesystem path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded tabular data.

    Raises
    ------
    DataLoadError
        If the file is missing, empty, or cannot be parsed as CSV.
    """
    p = Path(path)
    if not p.is_file():
        logger.error("CSV not found: %s", p.resolve())
        raise DataLoadError(f"CSV file not found: {p}")
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError as exc:
        logger.error("Empty or invalid CSV (no columns): %s", p)
        raise DataLoadError(f"CSV file is empty or has no columns: {p}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        logger.error("Could not read CSV: %s (%s)", p, exc)
        raise DataLoadError(f"Could not read CSV file: {p}") from exc
    if df.empty:
        logger.error("CSV loaded zero rows: %s", p)
        raise DataLoadError(f"CSV contains no rows: {p}")
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), p.name)
    return df


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
    stratify: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into train and validation sets.

    Parameters
    ----------
    X
        Feature matrix.
    y
        Target vector.
    test_size
        Fraction of samples for the validation set (0 < test_size < 1).
    random_state
        Seed for shuffling and splitting.
    stratify
        If provided, passed to ``train_test_split`` for stratified splits
        (recommended for classification when classes are imbalanced).

    Returns
    -------
    tuple
        ``X_train``, ``X_val``, ``y_train``, ``y_val``.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
