"""Load and merge training/evaluation settings from YAML and CLI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from src.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """
    Load a YAML file and return a mapping.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    yaml.YAMLError
        If the file is not valid YAML.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def load_config_optional(path: str | Path | None) -> dict[str, Any]:
    """Return config dict if the file exists; otherwise return an empty dict."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        logger.warning("Config file not found, using CLI-only settings: %s", p)
        return {}
    try:
        return load_yaml_config(p)
    except yaml.YAMLError as exc:
        logger.exception("Invalid YAML in %s", p)
        raise ConfigurationError(f"Invalid YAML configuration: {p}") from exc


def merge_train_settings(
    cfg: dict[str, Any],
    *,
    data_path: str | None,
    target_column: str | None,
    model_name: str | None,
    test_size: float | None,
    random_state: int | None,
    cv_folds: int | None,
    output_path: str | None,
    log_level: str | None,
) -> dict[str, Any]:
    """
    Merge base YAML ``cfg`` with CLI overrides (non-None CLI wins).

    Expected keys in ``cfg`` include ``data_path``, ``target_column``,
    ``model_name``, ``test_size``, ``random_state``, ``cv_folds``,
    ``output_path``, and optional ``logging: { level: ... }``.
    """
    log_cfg = cfg.get("logging") or {}
    merged = {
        "data_path": _first_non_none(data_path, cfg.get("data_path")),
        "target_column": _first_non_none(target_column, cfg.get("target_column")),
        "model_name": _first_non_none(model_name, cfg.get("model_name"), "logistic_regression"),
        "test_size": float(_first_non_none(test_size, cfg.get("test_size"), 0.2)),
        "random_state": int(_first_non_none(random_state, cfg.get("random_state"), 42)),
        "cv_folds": int(_first_non_none(cv_folds, cfg.get("cv_folds"), 0)),
        "output_path": str(
            _first_non_none(output_path, cfg.get("output_path"), "artifacts/model.joblib"),
        ),
        "log_level": str(
            _first_non_none(log_level, log_cfg.get("level"), "INFO"),
        ),
    }
    if not merged["data_path"]:
        raise ConfigurationError(
            "data_path must be set in config or passed via --data_path.",
        )
    if not merged["target_column"]:
        raise ConfigurationError(
            "target_column must be set in config or passed via --target_column.",
        )
    ts = merged["test_size"]
    if not 0 < ts < 1:
        raise ConfigurationError(f"test_size must be between 0 and 1 exclusive, got {ts}.")
    return merged


def merge_eval_settings(
    cfg: dict[str, Any],
    *,
    data_path: str | None,
    target_column: str | None,
    model_path: str | None,
    log_level: str | None,
) -> dict[str, Any]:
    """Merge evaluation YAML (``evaluation`` block + top-level fallbacks) with CLI."""
    eval_block = cfg.get("evaluation") or {}
    log_cfg = cfg.get("logging") or {}
    merged = {
        "data_path": _first_non_none(
            data_path,
            eval_block.get("data_path"),
            cfg.get("data_path"),
        ),
        "target_column": _first_non_none(
            target_column,
            eval_block.get("target_column"),
            cfg.get("target_column"),
        ),
        "model_path": str(
            _first_non_none(
                model_path,
                eval_block.get("model_path"),
                cfg.get("output_path"),
                "artifacts/model.joblib",
            ),
        ),
        "log_level": str(
            _first_non_none(log_level, log_cfg.get("level"), "INFO"),
        ),
    }
    if not merged["data_path"]:
        raise ConfigurationError(
            "data_path must be set in evaluation.data_path, top-level data_path, or --data_path.",
        )
    if not merged["target_column"]:
        raise ConfigurationError(
            "target_column must be set in config or passed via --target_column.",
        )
    return merged


def _first_non_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None
