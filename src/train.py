"""Train a tabular classification pipeline and save it to disk."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config_loader import load_config_optional, merge_train_settings
from src.data import load_csv, split_data
from src.evaluate import compute_classification_metrics, format_metrics
from src.exceptions import ConfigurationError, DataLoadError
from src.features import build_preprocessor, infer_feature_columns
from src.logging_config import setup_logging
from src.model import build_model
from src.utils import ensure_parent_dir, set_random_seed

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a scikit-learn classification pipeline on tabular CSV data.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="YAML config path (default: configs/config.yaml). Training params load from here.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Override config: path to training CSV.",
    )
    parser.add_argument(
        "--target_column",
        type=str,
        default=None,
        help="Override config: name of the target column.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Override config: 'logistic_regression' or 'random_forest'.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=None,
        help="Override config: validation fraction (0 < test_size < 1).",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=None,
        help="Override config: random seed.",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=None,
        help="Override config: if >1, stratified K-fold CV on the training split.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Override config: where to save the trained pipeline.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override config logging.level (e.g. DEBUG, INFO, WARNING).",
    )
    return parser.parse_args()


def run_cross_validation(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    random_state: int,
) -> None:
    """Log cross-validation scores on the training set."""
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted",
        "roc_auc": "roc_auc_ovr_weighted",
    }
    cv_splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    logger.info("Running %d-fold stratified cross-validation on training split", cv_folds)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring=scoring,
        n_jobs=-1,
    )
    logger.info("Cross-validation (%d folds, training split):", cv_folds)
    for name in scoring:
        key = f"test_{name}"
        scores = cv_results[key]
        logger.info(
            "  %s: mean=%.6f std=%.6f",
            name,
            float(scores.mean()),
            float(scores.std()),
        )


def train_from_settings(settings: dict) -> None:
    """Run training using a merged settings dict (from config + CLI)."""
    random_state = int(settings["random_state"])
    test_size = float(settings["test_size"])
    cv_folds = int(settings["cv_folds"])
    output_path = str(settings["output_path"])
    model_name = str(settings["model_name"])
    data_path = str(settings["data_path"])
    target = str(settings["target_column"])

    set_random_seed(random_state)

    df = load_csv(data_path)
    if target not in df.columns:
        raise ConfigurationError(f"Target column '{target}' not found in CSV columns.")

    X = df.drop(columns=[target])
    y = df[target]

    stratify = y if y.nunique() > 1 else None

    numeric_features, categorical_features = infer_feature_columns(df, target)
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    classifier = build_model(model_name, random_state=random_state)
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", classifier),
        ],
    )

    X_train, X_val, y_train, y_val = split_data(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    logger.info(
        "Train/validation split: %d train, %d validation rows",
        len(X_train),
        len(X_val),
    )

    if cv_folds > 1:
        n_train = len(X_train)
        if cv_folds > n_train:
            raise ConfigurationError(
                f"cv_folds ({cv_folds}) cannot exceed training rows ({n_train}).",
            )
        run_cross_validation(pipeline, X_train, y_train, cv_folds, random_state)

    logger.info("Fitting pipeline on training set")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_proba = pipeline.predict_proba(X_val)
    metrics = compute_classification_metrics(y_val, y_pred, y_proba)

    logger.info("Validation metrics:\n%s", format_metrics(metrics))

    out = Path(output_path)
    ensure_parent_dir(out)
    joblib.dump(pipeline, out)
    logger.info("Saved model to %s", out.resolve())


def main() -> int:
    args = parse_args()
    try:
        cfg = load_config_optional(args.config)
        settings = merge_train_settings(
            cfg,
            data_path=args.data_path,
            target_column=args.target_column,
            model_name=args.model_name,
            test_size=args.test_size,
            random_state=args.random_state,
            cv_folds=args.cv_folds,
            output_path=args.output_path,
            log_level=args.log_level,
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    setup_logging(settings["log_level"])
    logger.debug("Effective training settings: %s", settings)

    try:
        train_from_settings(settings)
    except (ConfigurationError, DataLoadError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Training failed with an unexpected error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
