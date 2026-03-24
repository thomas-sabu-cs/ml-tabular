"""Tests for metric computation."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluate import compute_classification_metrics


class TestEvaluate(unittest.TestCase):
    def test_perfect_binary(self) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        m = compute_classification_metrics(y_true, y_pred, proba)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertGreater(m["roc_auc"], 0.99)


if __name__ == "__main__":
    unittest.main()
