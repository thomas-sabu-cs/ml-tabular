"""Tests for configuration merging."""

from __future__ import annotations

import unittest

from src.config_loader import merge_eval_settings, merge_train_settings
from src.exceptions import ConfigurationError


class TestMergeTrainSettings(unittest.TestCase):
    def test_defaults_from_config(self) -> None:
        cfg = {
            "data_path": "data/a.csv",
            "target_column": "y",
            "model_name": "random_forest",
            "test_size": 0.25,
            "random_state": 1,
            "cv_folds": 3,
            "output_path": "out/m.joblib",
        }
        s = merge_train_settings(
            cfg,
            data_path=None,
            target_column=None,
            model_name=None,
            test_size=None,
            random_state=None,
            cv_folds=None,
            output_path=None,
            log_level=None,
        )
        self.assertEqual(s["data_path"], "data/a.csv")
        self.assertEqual(s["cv_folds"], 3)
        self.assertEqual(s["log_level"], "INFO")

    def test_cli_overrides_config(self) -> None:
        cfg = {"data_path": "a.csv", "target_column": "t", "model_name": "logistic_regression"}
        s = merge_train_settings(
            cfg,
            data_path="b.csv",
            target_column=None,
            model_name="random_forest",
            test_size=None,
            random_state=None,
            cv_folds=None,
            output_path=None,
            log_level="DEBUG",
        )
        self.assertEqual(s["data_path"], "b.csv")
        self.assertEqual(s["model_name"], "random_forest")
        self.assertEqual(s["log_level"], "DEBUG")

    def test_missing_data_path_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            merge_train_settings(
                {},
                data_path=None,
                target_column="y",
                model_name=None,
                test_size=None,
                random_state=None,
                cv_folds=None,
                output_path=None,
                log_level=None,
            )


class TestMergeEvalSettings(unittest.TestCase):
    def test_evaluation_block(self) -> None:
        cfg = {
            "data_path": "data/x.csv",
            "target_column": "label",
            "evaluation": {"model_path": "artifacts/m.joblib"},
        }
        s = merge_eval_settings(
            cfg,
            data_path=None,
            target_column=None,
            model_path=None,
            log_level=None,
        )
        self.assertEqual(s["model_path"], "artifacts/m.joblib")
        self.assertEqual(s["data_path"], "data/x.csv")


if __name__ == "__main__":
    unittest.main()
