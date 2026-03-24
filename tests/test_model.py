"""Tests for model factory."""

from __future__ import annotations

import unittest

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.model import build_model


class TestModel(unittest.TestCase):
    def test_logistic_regression(self) -> None:
        m = build_model("logistic_regression", random_state=1)
        self.assertIsInstance(m, LogisticRegression)

    def test_random_forest(self) -> None:
        m = build_model("random_forest", random_state=1)
        self.assertIsInstance(m, RandomForestClassifier)

    def test_unknown_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_model("unknown", random_state=0)


if __name__ == "__main__":
    unittest.main()
