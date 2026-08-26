import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    CV_FOLDS,
    INPUT_CSV,
    INPUT_SHA256,
    N_CLUSTERS,
    OUTPUT_DIR,
    SEED,
    TARGET,
    TEST_SIZE,
)
from .io import load_dataframe, validate_input, write_json, write_records_csv
from .modeling import (
    bootstrap_auc,
    build_pipelines,
    evaluate_holdout,
    run_cv,
    select_best,
)
from .preprocess import apply_static_features


def _write_figures(metrics, y_test, y_prob, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "roc_curve.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AP={metrics['pr_auc']:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "pr_curve.png", dpi=150)
    plt.close()


def run_pipeline(
    limit=None,
    output_dir=None,
    input_path=INPUT_CSV,
    input_sha256=INPUT_SHA256,
):
    output = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    actual_hash = validate_input(input_path, input_sha256)
    frame = apply_static_features(load_dataframe(input_path))
    if limit is not None:
        frame = frame.head(limit)
    X = frame.drop(columns=[TARGET])
    y = frame[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    pipelines = build_pipelines(pos_weight=pos_weight, n_clusters=N_CLUSTERS)
    cv_scores = run_cv(pipelines, X_train, y_train)
    best_name = select_best(cv_scores)
    metrics, y_prob = evaluate_holdout(
        pipelines[best_name], X_train, y_train, X_test, y_test
    )
    low, high = bootstrap_auc(y_test, y_prob)

    records = [
        {"model": name, "fold": int(fold), "roc_auc": float(value)}
        for name, values in cv_scores.items()
        for fold, value in enumerate(values)
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_records_csv(output / "cv_results.csv", records)
    final = {
        "best_model": best_name,
        "metrics": metrics,
        "bootstrap_ci": {"low": low, "high": high},
        "cv_mean": float(np.mean(cv_scores[best_name])),
        "cv_std": float(np.std(cv_scores[best_name])),
    }
    write_json(output / "final_metrics.json", final)
    joblib.dump(pipelines[best_name], output / "best_model.pkl")
    _write_figures(metrics, y_test, y_prob, output)

    manifest = {
        "schema_version": 1,
        "input_sha256": actual_hash,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_clusters": N_CLUSTERS,
        "rows": int(len(frame)),
        "best_model": best_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "manifest.json", manifest)
    return manifest
