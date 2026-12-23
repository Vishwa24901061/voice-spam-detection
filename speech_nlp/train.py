"""Training and evaluation script for the baseline TF-IDF + Logistic Regression model.

NOTE:
    By default this trains on ``datasets/processed/synthetic_dev_dataset.csv``,
    which is explicitly marked SYNTHETIC development data. Reported metrics
    apply ONLY to that synthetic dataset and must not be claimed as real-world
    performance.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from speech_nlp.preprocessing import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "datasets" / "processed" / "synthetic_dev_dataset.csv"
MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "scam_classifier.joblib"
DEFAULT_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"


def _remove_near_duplicates(
    df: pd.DataFrame, similarity_threshold: float = 0.85
) -> pd.DataFrame:
    """Drop exact duplicates and high-Jaccard near-duplicates to reduce leakage."""
    kept_indices: list[int] = []
    kept_token_sets: list[set[str]] = []

    for idx, row in df.iterrows():
        cleaned = clean_text(str(row["text"]))
        if not cleaned:
            continue
        tokens = set(cleaned.split())
        is_duplicate = False
        for existing in kept_token_sets:
            union = tokens | existing
            if not union:
                continue
            jaccard = len(tokens & existing) / len(union)
            if jaccard >= similarity_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept_indices.append(int(idx))
            kept_token_sets.append(tokens)

    return df.loc[kept_indices].reset_index(drop=True)


def build_pipeline() -> Pipeline:
    """Construct the baseline TF-IDF + Logistic Regression classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train the NLP classifier, evaluate on a held-out split, and save artifacts."""
    df = pd.read_csv(dataset_path)
    required_columns = {"text", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {sorted(required_columns)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    raw_count = len(df)

    deduped = _remove_near_duplicates(df)
    deduped_count = len(deduped)

    X_train, X_test, y_train, y_test = train_test_split(
        deduped["text"].astype(str),
        deduped["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=deduped["label"],
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    sources = (
        sorted(df["source"].dropna().astype(str).unique().tolist())
        if "source" in df.columns
        else ["unspecified"]
    )

    metrics: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": dataset_path.name,
        "dataset_sources": sources,
        "is_synthetic_dev_only": sources == ["synthetic_dev"],
        "samples_raw": raw_count,
        "samples_after_dedup": deduped_count,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "limitations": (
            "Evaluated only on a small English synthetic development dataset. "
            "Metrics do NOT represent real-world telephonic scam detection performance."
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    report = train_and_evaluate()
    print(json.dumps(report, indent=2))
