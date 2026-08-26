import warnings
from contextlib import contextmanager

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from .config import CV_FOLDS, N_CLUSTERS, SEED
from .preprocess import build_preprocessor


_LGBM_NAME_WARNING = (
    "X does not have valid feature names, but LGBMClassifier was fitted "
    "with feature names"
)


@contextmanager
def _suppress_lgbm_name_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_LGBM_NAME_WARNING)
        yield


def build_model_specs(pos_weight: float):
    return {
        "LogisticRegression": (
            True,
            lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        "KNN": (True, lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        "RandomForest": (
            False,
            lambda: RandomForestClassifier(
                n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1
            ),
        ),
        "GradientBoosting": (
            False,
            lambda: GradientBoostingClassifier(n_estimators=100, random_state=SEED),
        ),
        "AdaBoost": (
            False,
            lambda: AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3),
                n_estimators=100,
                random_state=SEED,
            ),
        ),
        "XGBoost": (
            False,
            lambda: XGBClassifier(
                n_estimators=100,
                scale_pos_weight=pos_weight,
                random_state=SEED,
                eval_metric="logloss",
                verbosity=0,
            ),
        ),
        "LightGBM": (
            False,
            lambda: LGBMClassifier(
                n_estimators=100, class_weight="balanced", random_state=SEED, verbose=-1
            ),
        ),
    }


def build_pipelines(pos_weight: float, n_clusters: int = N_CLUSTERS):
    return {
        name: Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=scale, n_clusters=n_clusters)),
                ("model", factory()),
            ]
        )
        for name, (scale, factory) in build_model_specs(pos_weight).items()
    }


def run_cv(pipelines, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = {}
    for name, pipe in pipelines.items():
        with _suppress_lgbm_name_warning():
            values = cross_val_score(
                pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
            )
        scores[name] = np.asarray(values)
    return scores


def select_best(scores, preferred: str = "XGBoost") -> str:
    means = {name: float(np.mean(values)) for name, values in scores.items()}
    best = max(means, key=means.get)
    preferred_mean = means.get(preferred, -1.0)
    if abs(means[best] - preferred_mean) < 1e-3:
        return preferred
    return best


def evaluate_holdout(pipeline, X_train, y_train, X_test, y_test):
    fitted = clone(pipeline)
    with _suppress_lgbm_name_warning():
        fitted.fit(X_train, y_train)
        prob = fitted.predict_proba(X_test)[:, 1]
        pred = fitted.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "pr_auc": float(average_precision_score(y_test, prob)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "confusion_matrix": cm.tolist(),
        "test_size": int(len(y_test)),
    }
    return metrics, prob


def bootstrap_auc(y_true, y_prob, seed: int = SEED, n: int = 1000):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    values = []
    index = np.arange(len(y_true))
    for _ in range(n):
        sample = rng.choice(index, size=len(index), replace=True)
        if len(np.unique(y_true[sample])) < 2:
            continue
        values.append(roc_auc_score(y_true[sample], y_prob[sample]))
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
