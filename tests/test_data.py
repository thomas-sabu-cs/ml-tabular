"""Tests for data loading and splitting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import load_csv, split_data
from src.exceptions import DataLoadError


class TestData(unittest.TestCase):
    def test_load_csv(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "sample.csv"
        df = load_csv(str(path))
        self.assertEqual(len(df), 10)
        self.assertIn("target", df.columns)

    def test_load_csv_missing_raises(self) -> None:
        with self.assertRaises(DataLoadError):
            load_csv("/nonexistent/path/does_not_exist.csv")

    def test_load_csv_empty_raises(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("")
            empty_path = f.name
        try:
            with self.assertRaises(DataLoadError):
                load_csv(empty_path)
        finally:
            Path(empty_path).unlink(missing_ok=True)

    def test_split_data(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [0, 1, 0, 1]})
        X = df[["a"]]
        y = df["b"]
        X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.25, random_state=0)
        self.assertEqual(len(X_train), 3)
        self.assertEqual(len(X_val), 1)


if __name__ == "__main__":
    unittest.main()
