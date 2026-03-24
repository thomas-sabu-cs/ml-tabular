"""Feature preprocessing with scikit-learn ColumnTransformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_feature_columns(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[list[str], list[str]]:
    """
    Infer numeric and categorical feature column names from a DataFrame.

    Excludes the target column. Numeric columns use dtypes understood by
    ``select_dtypes(include=[np.number])``; categorical includes object,
    category, and bool.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not in DataFrame columns.")
    feature_df = df.drop(columns=[target_column])
    numeric_features = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = feature_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Build a ``ColumnTransformer`` for numeric and categorical features.

    Numeric columns are scaled with ``StandardScaler``. Categorical columns
    are one-hot encoded with ``OneHotEncoder(handle_unknown="ignore")``.

    Parameters
    ----------
    numeric_features
        Names of numeric columns.
    categorical_features
        Names of categorical columns.

    Returns
    -------
    ColumnTransformer
        Fitted via a ``Pipeline`` during training; not fitted by this function.
    """
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        )
    if not transformers:
        raise ValueError(
            "At least one of numeric_features or categorical_features must be non-empty.",
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")
