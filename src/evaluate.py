"""Load a saved model and evaluate on data; shared metric computation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config_loader import load_config_optional, merge_eval_settings
from src.data import load_csv
from src.exceptions import ConfigurationError, DataLoadError
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute accuracy, weighted precision, recall, F1, and ROC-AUC when possible.

    For multiclass problems, precision/recall/F1 use ``average='weighted'``.
    ROC-AUC uses one-vs-rest for multiclass with ``average='weighted'``.
    If ``y_proba`` is omitted or ROC-AUC is undefined (e.g. single class in y_true),
    ``roc_auc`` is set to ``float('nan')``.
    """
    y_true = np.asarray(y_true)
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    precision_f = float(precision)
    recall_f = float(recall)
    f1_f = float(f1)

    roc_auc = float("nan")
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        if len(np.unique(y_true)) < 2:
            pass
        elif y_proba.ndim == 1 or y_proba.shape[1] == 2:
            proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            roc_auc = float(roc_auc_score(y_true, proba_pos))
        else:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    multi_class="ovr",
                    average="weighted",
                )
            )

    return {
        "accuracy": accuracy,
        "precision": precision_f,
        "recall": recall_f,
        "f1": f1_f,
        "roc_auc": roc_auc,
    }


def format_metrics(metrics: dict[str, float]) -> str:
    """Return a human-readable string of metric name/value pairs."""
    lines = [
        f"  {k}: {v:.6f}" if not np.isnan(v) else f"  {k}: nan" for k, v in metrics.items()
    ]
    return "\n".join(lines)


def evaluate_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Run predictions and return classification metrics."""
    y_pred = model.predict(X)
    y_proba: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)
    return compute_classification_metrics(y, y_pred, y_proba)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved classification pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="YAML config (evaluation section + fallbacks). Default: configs/config.yaml.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Override config: CSV path for evaluation.",
    )
    parser.add_argument(
        "--target_column",
        type=str,
        default=None,
        help="Override config: target column name.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Override config: path to saved joblib pipeline.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override config logging.level.",
    )
    return parser.parse_args()


def evaluate_from_paths(
    model_path: Path,
    data_path: str,
    target_column: str,
) -> dict[str, float]:
    """Load model and data, return metrics dict."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading model from %s", model_path)
    model: Pipeline = joblib.load(model_path)
    df = load_csv(data_path)
    if target_column not in df.columns:
        raise ConfigurationError(f"Target column '{target_column}' not in data.")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return evaluate_model(model, X, y)


def main() -> int:
    args = parse_args()
    try:
        cfg = load_config_optional(args.config)
        settings = merge_eval_settings(
            cfg,
            data_path=args.data_path,
            target_column=args.target_column,
            model_path=args.model_path,
            log_level=args.log_level,
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    setup_logging(settings["log_level"])

    model_path = Path(settings["model_path"])
    try:
        metrics = evaluate_from_paths(
            model_path,
            settings["data_path"],
            settings["target_column"],
        )
    except (FileNotFoundError, DataLoadError, ConfigurationError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Evaluation failed with an unexpected error")
        return 1

    logger.info("Evaluation metrics:\n%s", format_metrics(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
