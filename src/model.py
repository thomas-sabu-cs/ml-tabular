"""Classifier construction for tabular classification."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_model(model_name: str, random_state: int) -> BaseEstimator:
    """
    Build an unfitted scikit-learn classifier.

    Parameters
    ----------
    model_name
        One of ``"logistic_regression"`` or ``"random_forest"``.
    random_state
        Seed for estimators that support it.

    Returns
    -------
    BaseEstimator
        Unfitted classifier.
    """
    name = model_name.lower().strip()
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            solver="lbfgs",
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(
        f"Unknown model_name: {model_name!r}. "
        "Supported values: 'logistic_regression', 'random_forest'.",
    )
