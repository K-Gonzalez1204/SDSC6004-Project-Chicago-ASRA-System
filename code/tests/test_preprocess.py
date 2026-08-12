import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings(
    "ignore",
    message="MiniBatchKMeans is known to have a memory leak on Windows with MKL",
)
import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from leak_free.config import BOOL_COLS, NUMERIC_COLS, SPACE_COLS, TIME_COLS, TARGET, WEATHER_COL
from leak_free.preprocess import apply_static_features, build_preprocessor


def sample_frame():
    return pd.DataFrame(
        {
            "Start_Time": pd.to_datetime(
                ["2023-03-05 08:30:00", "2022-12-31 18:00:00", "2021-06-15 03:15:00"]
            ),
            "Weather_Condition": ["Light Rain", "Clear", "Snow / Windy"],
            "Start_Lat": [41.88, 41.90, 41.86],
            "Start_Lng": [-87.63, -87.62, -87.64],
            **{col: [False, True, False] for col in BOOL_COLS},
            **{col: [50.0, 60.0, 70.0] for col in NUMERIC_COLS},
            TARGET: [1, 0, 1],
        }
    )


class PreprocessTest(unittest.TestCase):
    def test_static_features_columns(self):
        frame = apply_static_features(sample_frame())
        expected = TIME_COLS + [WEATHER_COL] + SPACE_COLS + NUMERIC_COLS + BOOL_COLS + [TARGET]
        self.assertEqual(list(frame.columns), expected)

    def test_time_features(self):
        frame = apply_static_features(sample_frame())
        self.assertEqual(frame["Hour"].tolist(), [8, 18, 3])
        self.assertEqual(frame["Is_Weekend"].tolist(), [1, 1, 0])
        self.assertEqual(frame["Is_Peak_Hour"].tolist(), [1, 1, 0])

    def test_weather_mapping(self):
        frame = apply_static_features(sample_frame())
        self.assertEqual(frame[WEATHER_COL].tolist(), ["Rain", "Clear", "Snow"])

    def test_bools_are_ints(self):
        frame = apply_static_features(sample_frame())
        self.assertTrue(all(frame[col].dtype == int for col in BOOL_COLS))


def feature_frame():
    rows = []
    rng = np.random.default_rng(7)
    for i in range(240):
        rows.append(
            {
                "Start_Time": f"2023-03-0{i % 9 + 1} 08:30:00",
                "Weather_Condition": ["Clear", "Rain", "Snow", "Fog", "Haze"][i % 5],
                "Start_Lat": 41.80 + rng.uniform(0, 0.15),
                "Start_Lng": -87.70 + rng.uniform(0, 0.15),
                **{col: bool(i % 2) for col in BOOL_COLS},
                **{col: float(40 + i) for col in NUMERIC_COLS},
                "Risk_Label": int(i % 2),
            }
        )
    return pd.DataFrame(rows)


class PreprocessorTest(unittest.TestCase):
    def test_fitted_on_train_only_and_transform_shapes(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        y = frame["Risk_Label"].to_numpy()
        train = X.iloc[:200]
        test = X.iloc[200:]
        pre = build_preprocessor(scale_numeric=True, n_clusters=3)
        pre.fit(train, y[:200])
        train_out = pre.transform(train)
        test_out = pre.transform(test)
        weather_cols = len(pre.named_transformers_["weather"].categories_[0])
        expected = 5 + 5 + weather_cols + 3 + len(BOOL_COLS)
        self.assertEqual(train_out.shape, (200, expected))
        self.assertEqual(test_out.shape, (40, expected))
        self.assertTrue(np.isfinite(test_out).all())

    def test_scaler_stats_come_from_train(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        y = frame["Risk_Label"].to_numpy()
        train = X.iloc[:200]
        pre = build_preprocessor(scale_numeric=True, n_clusters=3)
        pre.fit(train, y[:200])
        expected_mean = train[NUMERIC_COLS].mean().to_numpy()
        self.assertTrue(
            np.allclose(
                pre.named_transformers_["num"].named_steps["scaler"].mean_,
                expected_mean,
            )
        )

    def test_weather_and_region_use_one_hot(self):
        frame = apply_static_features(feature_frame())
        X = frame.drop(columns=["Risk_Label"])
        pre = build_preprocessor(scale_numeric=False, n_clusters=3)
        pre.fit(X, frame["Risk_Label"].to_numpy())
        self.assertEqual(pre.named_transformers_["weather"].n_features_in_, 1)
        self.assertEqual(
            pre.named_transformers_["space"].named_steps["onehot"].n_features_in_,
            1,
        )


if __name__ == "__main__":
    unittest.main()
