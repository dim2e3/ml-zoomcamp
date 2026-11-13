"""Train the final fake-job-posting model and save it to model.bin.

Hyperparameters were selected in notebook.ipynb. Steps:
1. Split 60/20/20 (train/val/test), stratified, same seed as the notebook.
2. Fit on train and pick the decision threshold that maximizes F1 on validation.
3. Refit on train+val, report test metrics, and save the pipeline + threshold.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from download_data import download
from features import TARGET, build_preprocessor, load_data

SEED = 42
MAX_TEXT_FEATURES = 3000
XGB_PARAMS = {"max_depth": 8, "learning_rate": 0.1, "n_estimators": 419}
OUTPUT_PATH = Path(__file__).with_name("model.bin")


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("features", build_preprocessor(MAX_TEXT_FEATURES)),
            ("model", XGBClassifier(**XGB_PARAMS, n_jobs=-1, random_state=1)),
        ]
    )


def best_f1_threshold(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def main() -> None:
    df = load_data(download())
    df_full_train, df_test = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=SEED
    )
    df_train, df_val = train_test_split(
        df_full_train, test_size=0.25, stratify=df_full_train[TARGET], random_state=SEED
    )

    print("Fitting on train to choose the decision threshold...")
    model = make_pipeline().fit(df_train, df_train[TARGET].values)
    val_scores = model.predict_proba(df_val)[:, 1]
    threshold = best_f1_threshold(df_val[TARGET].values, val_scores)
    print(f"  validation avg precision: {average_precision_score(df_val[TARGET], val_scores):.4f}")
    print(f"  threshold (max F1):       {threshold:.3f}")

    print("Refitting on train+val...")
    final = make_pipeline().fit(df_full_train, df_full_train[TARGET].values)
    y_test = df_test[TARGET].values
    test_scores = final.predict_proba(df_test)[:, 1]
    y_hat = (test_scores >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_test, test_scores),
        "avg_precision": average_precision_score(y_test, test_scores),
        "precision": precision_score(y_test, y_hat),
        "recall": recall_score(y_test, y_hat),
        "f1": f1_score(y_test, y_hat),
    }
    print("Test metrics:")
    for name, value in metrics.items():
        print(f"  {name:>14}: {value:.4f}")

    artifact = {
        "pipeline": final,
        "threshold": threshold,
        "model_name": "xgboost",
        "params": XGB_PARAMS,
        "test_metrics": metrics,
    }
    with OUTPUT_PATH.open("wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
