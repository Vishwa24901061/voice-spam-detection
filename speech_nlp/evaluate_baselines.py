"""Comparative evaluation harness for text-only, audio-only, and fusion models.

Usage (once you have a lawfully collected, consented labelled dataset):
    python -m speech_nlp.evaluate_baselines --dataset datasets/processed/paired_calls.csv

Expected CSV columns:
    Required: ``text``, ``label`` (0 = benign, 1 = suspicious/scam)
    Audio source (either set):
        - ``audio_path`` pointing to WAV files (features extracted via audio_analysis), OR
        - Pre-extracted columns: ``duration_seconds``, ``pitch_mean_hz``,
          ``pitch_std_hz``, ``rms_mean``, ``pause_ratio``, ``speech_rate_wpm``

Scientific notes:
    - Uses exact/near-duplicate filtering before splitting to reduce leakage.
    - All models are evaluated on the exact same stratified held-out test set.
    - Trained fusion uses out-of-fold text probabilities (``cross_val_predict``)
      on the training split so the fusion model does not overfit to in-sample
      text predictions.
    - Never run this on fabricated audio features to claim real-world gains.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from audio_analysis.feature_extraction import extract_audio_features
from backend.risk_engine import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_MEDIUM_THRESHOLD,
    RiskEngineConfig,
    calculate_final_risk,
)
from speech_nlp.train import _remove_near_duplicates, build_pipeline

AUDIO_FEATURE_COLUMNS = [
    "duration_seconds",
    "pitch_mean_hz",
    "pitch_std_hz",
    "rms_mean",
    "pause_ratio",
    "speech_rate_wpm",
]


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute binary classification metrics including confusion matrix and FPR."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _load_audio_features_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame containing the 6 prosodic feature columns."""
    if all(col in df.columns for col in AUDIO_FEATURE_COLUMNS):
        return df[AUDIO_FEATURE_COLUMNS].astype(float).reset_index(drop=True)

    if "audio_path" not in df.columns:
        raise ValueError(
            "Dataset must contain either all 6 audio feature columns "
            f"({AUDIO_FEATURE_COLUMNS}) or an 'audio_path' column."
        )

    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        extracted = extract_audio_features(
            str(row["audio_path"]),
            transcript=str(row.get("text", "")),
        )
        rows.append({col: float(extracted[col]) for col in AUDIO_FEATURE_COLUMNS})
    return pd.DataFrame(rows)


def _score_to_label(score: float, threshold: float) -> str:
    if score >= DEFAULT_HIGH_THRESHOLD:
        return "HIGH"
    if score >= max(threshold, DEFAULT_MEDIUM_THRESHOLD):
        return "MEDIUM"
    return "LOW"


def evaluate_all_baselines(
    dataset_path: Path,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
    decision_threshold: float = 0.50,
    text_weight: float = 0.75,
    audio_weight: float = 0.25,
) -> dict[str, Any]:
    """Compare text-only, audio-only, weighted fusion, and trained fusion models."""
    raw_df = pd.read_csv(dataset_path)
    if not {"text", "label"}.issubset(raw_df.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    cleaned_df = raw_df.dropna(subset=["text", "label"]).copy()
    cleaned_df["label"] = cleaned_df["label"].astype(int)
    raw_count = len(cleaned_df)

    deduped_df = _remove_near_duplicates(cleaned_df)
    if len(deduped_df) < 12:
        raise ValueError(
            "At least 12 deduplicated samples are required for stratified comparison."
        )

    audio_df = _load_audio_features_matrix(deduped_df)
    y = deduped_df["label"].to_numpy()
    texts = deduped_df["text"].astype(str).to_numpy()
    indices = np.arange(len(deduped_df))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_text_train, X_text_test = texts[train_idx], texts[test_idx]
    X_audio_train = audio_df.iloc[train_idx].to_numpy()
    X_audio_test = audio_df.iloc[test_idx].to_numpy()
    y_train, y_test = y[train_idx], y[test_idx]

    # 1. Text-only model (TF-IDF + Logistic Regression).
    text_model = build_pipeline()
    text_model.fit(X_text_train, y_train)
    text_test_probs = text_model.predict_proba(X_text_test)[:, 1]
    text_test_preds = (text_test_probs >= decision_threshold).astype(int)

    # 2. Audio-feature-only baseline (StandardScaler + Logistic Regression).
    audio_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    audio_model.fit(X_audio_train, y_train)
    audio_test_probs = audio_model.predict_proba(X_audio_test)[:, 1]
    audio_test_preds = (audio_test_probs >= decision_threshold).astype(int)

    # 3. Weighted heuristic fusion baseline (backend.risk_engine).
    config = RiskEngineConfig(text_weight=text_weight, audio_weight=audio_weight)
    weighted_scores: list[float] = []
    for prob, row_idx in zip(text_test_probs, test_idx, strict=True):
        score = float(np.clip(prob, 0.0, 1.0))
        text_payload = {
            "text_risk_score": round(score, 4),
            "text_risk_level": _score_to_label(score, decision_threshold),
            "text_reasons": [],
        }
        audio_payload = audio_df.iloc[row_idx].to_dict()
        fusion_out = calculate_final_risk(text_payload, audio_payload, config=config)
        weighted_scores.append(float(fusion_out["risk_score"]))
    weighted_preds = (np.asarray(weighted_scores) >= decision_threshold).astype(int)

    # 4. Trained fusion model (uses out-of-fold text probs to prevent train leakage).
    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_text_probs = cross_val_predict(
        build_pipeline(),
        X_text_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    X_fusion_train = np.column_stack([oof_text_probs, X_audio_train])
    X_fusion_test = np.column_stack([text_test_probs, X_audio_test])

    fusion_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    fusion_model.fit(X_fusion_train, y_train)
    fusion_test_probs = fusion_model.predict_proba(X_fusion_test)[:, 1]
    fusion_test_preds = (fusion_test_probs >= decision_threshold).astype(int)

    sources = (
        sorted(cleaned_df["source"].dropna().astype(str).unique().tolist())
        if "source" in cleaned_df.columns
        else ["unspecified"]
    )

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": dataset_path.name,
        "dataset_sources": sources,
        "samples_raw": raw_count,
        "samples_after_dedup": len(deduped_df),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "decision_threshold": decision_threshold,
        "weighted_fusion_weights": {
            "text_weight": text_weight,
            "audio_weight": audio_weight,
        },
        "models": {
            "text_only": _compute_metrics(y_test, text_test_preds),
            "audio_only": _compute_metrics(y_test, audio_test_preds),
            "weighted_fusion": _compute_metrics(y_test, weighted_preds),
            "trained_fusion": _compute_metrics(y_test, fusion_test_preds),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare text-only, audio-only, weighted fusion, and trained fusion models."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Path to labelled CSV dataset.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--text-weight", type=float, default=0.75)
    parser.add_argument("--audio-weight", type=float, default=0.25)
    args = parser.parse_args()

    report = evaluate_all_baselines(
        args.dataset,
        test_size=args.test_size,
        decision_threshold=args.threshold,
        text_weight=args.text_weight,
        audio_weight=args.audio_weight,
    )
    formatted = json.dumps(report, indent=2)
    print(formatted)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted, encoding="utf-8")


if __name__ == "__main__":
    main()
