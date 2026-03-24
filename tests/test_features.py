"""Tests for preprocessing."""

from __future__ import annotations

import unittest

import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor, infer_feature_columns
from src.model import build_model


class TestFeatures(unittest.TestCase):
    def test_infer_and_preprocessor(self) -> None:
        df = pd.DataFrame(
            {
                "n": [1.0, 2.0, 3.0],
                "c": ["a", "b", "a"],
                "y": [0, 1, 0],
            }
        )
        num, cat = infer_feature_columns(df, "y")
        self.assertEqual(num, ["n"])
        self.assertEqual(cat, ["c"])
        prep = build_preprocessor(num, cat)
        pipe = Pipeline([("p", prep), ("m", build_model("logistic_regression", 0))])
        X = df.drop(columns=["y"])
        y = df["y"]
        pipe.fit(X, y)
        self.assertEqual(pipe.predict(X).shape, (3,))


if __name__ == "__main__":
    unittest.main()
