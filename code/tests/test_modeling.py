import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from leak_free.config import BOOL_COLS, NUMERIC_COLS
from leak_free.modeling import (
    bootstrap_auc,
    build_pipelines,
    evaluate_holdout,
    run_cv,
    select_best,
)
from leak_free.preprocess import apply_static_features


def feature_frame():
    rng = np.random.default_rng(11)
    rows = []
    for i in range(300):
        rows.append(
            {
                "Start_Time": f"2023-03-0{i % 9 + 1} 08:30:00",
                "Weather_Condition": ["Clear", "Rain", "Snow"][i % 3],
                "Start_Lat": 41.80 + rng.uniform(0, 0.15),
                "Start_Lng": -87.70 + rng.uniform(0, 0.15),
                **{col: bool(i % 2) for col in BOOL_COLS},
                **{col: float(40 + i) for col in NUMERIC_COLS},
                "Risk_Label": int((i * 7) % 3 == 0),
            }
        )
    return pd.DataFrame(rows)


class ModelingTest(unittest.TestCase):
    def test_seven_pipelines(self):
        pipes = build_pipelines(pos_weight=1.0, n_clusters=3)
        self.assertEqual(
            set(pipes),
            {
                "LogisticRegression",
                "KNN",
                "RandomForest",
                "GradientBoosting",
                "AdaBoost",
                "XGBoost",
                "LightGBM",
            },
        )
        self.assertTrue(all(isinstance(pipe, Pipeline) for pipe in pipes.values()))

    def test_cv_returns_five_folds_per_model(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        y = frame["Risk_Label"].to_numpy()
        pipes = build_pipelines(pos_weight=1.0, n_clusters=3)
        scores = run_cv(pipes, X, y)
        self.assertEqual(set(scores), set(pipes))
        self.assertTrue(all(len(values) == 5 for values in scores.values()))

    def test_cv_is_reproducible(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        y = frame["Risk_Label"].to_numpy()
        pipes = build_pipelines(pos_weight=1.0, n_clusters=3)
        first = run_cv(pipes, X, y)
        second = run_cv(pipes, X, y)
        for name in first:
            self.assertTrue(np.array_equal(first[name], second[name]))

    def test_select_best_tie_prefers_xgboost(self):
        scores = {
            "RandomForest": np.array([0.8, 0.8, 0.8, 0.8, 0.8]),
            "XGBoost": np.array([0.7995, 0.7995, 0.7995, 0.7995, 0.7995]),
        }
        self.assertEqual(select_best(scores), "XGBoost")


class EvaluationTest(unittest.TestCase):
    def test_metrics_ranges(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        y = frame["Risk_Label"].to_numpy()
        train_x, test_x = X.iloc[:240], X.iloc[240:]
        train_y, test_y = y[:240], y[240:]
        pipes = build_pipelines(pos_weight=1.0, n_clusters=3)
        metrics, prob = evaluate_holdout(
            pipes["LogisticRegression"], train_x, train_y, test_x, test_y
        )
        self.assertTrue(0.0 <= metrics["roc_auc"] <= 1.0)
        self.assertTrue(-1e-9 <= metrics["pr_auc"] <= 1.0 + 1e-9)
        self.assertEqual(len(metrics["precision"]), 2)
        self.assertEqual(len(metrics["confusion_matrix"]), 2)
        self.assertEqual(len(prob), len(test_y))

    def test_bootstrap_ci_ordered(self):
        rng = np.random.default_rng(3)
        y = np.array([0, 1] * 50)
        prob = np.concatenate(
            [rng.uniform(0.2, 0.6, 50), rng.uniform(0.5, 0.9, 50)]
        )
        low, high = bootstrap_auc(y, prob, seed=42, n=100)
        self.assertLessEqual(low, high)


if __name__ == "__main__":
    unittest.main()
