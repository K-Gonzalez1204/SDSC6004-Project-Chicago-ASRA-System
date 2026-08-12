import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    BOOL_COLS,
    N_CLUSTERS,
    NUMERIC_COLS,
    SEED,
    SPACE_COLS,
    TARGET,
    TIME_COLS,
    WEATHER_COL,
    WEATHER_MAPPING,
)

PEAK_HOURS = {7, 8, 9, 17, 18, 19}


class ClusterLabels(BaseEstimator, TransformerMixin):
    """Output one column of cluster ids so a later encoder can one-hot them."""

    def __init__(self, n_clusters: int = N_CLUSTERS, random_state: int = SEED):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            batch_size=2048,
        )
        self.kmeans_.fit(X)
        return self

    def transform(self, X):
        return self.kmeans_.predict(X).reshape(-1, 1)

    def set_output(self, transform=None):
        return self


def apply_static_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    start = pd.to_datetime(out["Start_Time"], errors="coerce")
    out["Hour"] = start.dt.hour
    out["Month"] = start.dt.month
    out["Weekday"] = start.dt.weekday
    out["Is_Weekend"] = (out["Weekday"] >= 5).astype(int)
    out["Is_Peak_Hour"] = out["Hour"].isin(PEAK_HOURS).astype(int)
    out[WEATHER_COL] = out["Weather_Condition"].map(WEATHER_MAPPING).fillna("Other")
    for col in BOOL_COLS:
        out[col] = out[col].astype(int)
    keep = TIME_COLS + [WEATHER_COL] + SPACE_COLS + NUMERIC_COLS + BOOL_COLS + [TARGET]
    return out[keep].copy()


def build_preprocessor(scale_numeric: bool, n_clusters: int = N_CLUSTERS) -> ColumnTransformer:
    if scale_numeric:
        numeric_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    space_pipe = Pipeline(
        [
            ("cluster", ClusterLabels(n_clusters=n_clusters, random_state=SEED)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("time", "passthrough", TIME_COLS),
            ("num", numeric_pipe, NUMERIC_COLS),
            (
                "weather",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [WEATHER_COL],
            ),
            ("space", space_pipe, SPACE_COLS),
            ("flags", "passthrough", BOOL_COLS),
        ]
    )
    return transformer.set_output(transform="default")
