"""Unit tests for the Phase 9 comparative baseline evaluation harness.

NOTE: Uses tiny in-memory synthetic fixtures inside tmp_path strictly to verify
code correctness and contract structure. These fixtures are NOT real-world data
and their scores are NOT reported as project evaluation metrics.
"""

from pathlib import Path

import pandas as pd
import pytest

from speech_nlp.evaluate_baselines import AUDIO_FEATURE_COLUMNS, evaluate_all_baselines


def _build_fixture_csv(path: Path) -> None:
    rows = [
        ("please read your six digit otp right now", 1, 20.0, 210.0, 75.0, 0.08, 0.12, 195.0),
        ("share your atm pin to stop card block", 1, 18.0, 220.0, 82.0, 0.09, 0.10, 200.0),
        ("transfer gift card code for tax penalty", 1, 25.0, 205.0, 70.0, 0.07, 0.14, 188.0),
        ("install anydesk for bank refund verification", 1, 22.0, 215.0, 78.0, 0.08, 0.11, 192.0),
        ("arrest warrant issued pay clearance fee now", 1, 30.0, 225.0, 85.0, 0.09, 0.09, 205.0),
        ("confirm cvv expiry date for cashback refund", 1, 19.0, 200.0, 68.0, 0.07, 0.15, 185.0),
        ("urgent wire transfer to safe holding account", 1, 24.0, 218.0, 80.0, 0.08, 0.12, 198.0),
        ("final warning your bank profile is suspended", 1, 21.0, 212.0, 74.0, 0.08, 0.13, 190.0),
        ("lets meet near library after morning lecture", 0, 20.0, 150.0, 32.0, 0.04, 0.25, 132.0),
        ("thanks for sending updated project review slides", 0, 18.0, 145.0, 28.0, 0.03, 0.28, 128.0),
        ("picked up milk eggs and bread from store", 0, 15.0, 140.0, 25.0, 0.03, 0.30, 125.0),
        ("dental appointment confirmed for thursday morning", 0, 22.0, 155.0, 35.0, 0.04, 0.24, 136.0),
        ("dinner bill split evenly on friday night", 0, 17.0, 148.0, 30.0, 0.04, 0.27, 130.0),
        ("weather forecast expects light rain this evening", 0, 19.0, 142.0, 27.0, 0.03, 0.29, 126.0),
        ("pushed updated code to feature branch today", 0, 21.0, 152.0, 34.0, 0.04, 0.26, 134.0),
        ("soccer practice moved to saturday morning field", 0, 16.0, 146.0, 29.0, 0.04, 0.28, 129.0),
    ]
    columns = ["text", "label", *AUDIO_FEATURE_COLUMNS]
    df = pd.DataFrame(rows, columns=columns)
    df["source"] = "unit_test_fixture"
    df.to_csv(path, index=False)


def test_evaluate_all_baselines_produces_all_four_model_reports(tmp_path: Path) -> None:
    csv_path = tmp_path / "fixture.csv"
    _build_fixture_csv(csv_path)

    report = evaluate_all_baselines(csv_path, test_size=0.25, random_state=42)

    assert report["samples_raw"] == 16
    assert report["samples_after_dedup"] == 16
    assert report["train_samples"] == 12
    assert report["test_samples"] == 4
    assert set(report["models"].keys()) == {
        "text_only",
        "audio_only",
        "weighted_fusion",
        "trained_fusion",
    }

    for model_metrics in report["models"].values():
        assert set(model_metrics.keys()) == {
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "false_positive_rate",
            "confusion_matrix",
        }
        cm = model_metrics["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 4


def test_evaluate_all_baselines_rejects_missing_audio_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "text_only.csv"
    pd.DataFrame(
        [{"text": f"sample utterance number {i}", "label": i % 2} for i in range(14)]
    ).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="audio_path"):
        evaluate_all_baselines(csv_path)
