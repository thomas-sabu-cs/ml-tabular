"""End-to-end smoke test for training (writes a temporary model)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from src.data import load_csv, split_data
from src.evaluate import compute_classification_metrics, evaluate_model
from src.features import build_preprocessor, infer_feature_columns
from src.model import build_model


class TestTrainSmoke(unittest.TestCase):
    def test_fit_and_metrics(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "sample.csv"
        df = load_csv(str(path))
        target = "target"
        X = df.drop(columns=[target])
        y = df[target]
        num, cat = infer_feature_columns(df, target)
        prep = build_preprocessor(num, cat)
        pipe = Pipeline(
            [
                ("preprocess", prep),
                ("model", build_model("logistic_regression", random_state=42)),
            ]
        )
        X_train, X_val, y_train, y_val = split_data(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)
        y_proba = pipe.predict_proba(X_val)
        m = compute_classification_metrics(y_val, y_pred, y_proba)
        self.assertIn("accuracy", m)
        self.assertIn("roc_auc", m)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.joblib"
            joblib.dump(pipe, p)
            loaded = joblib.load(p)
            m2 = evaluate_model(loaded, X_val, y_val)
            self.assertEqual(m["accuracy"], m2["accuracy"])


if __name__ == "__main__":
    unittest.main()
