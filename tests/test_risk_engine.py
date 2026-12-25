"""Unit tests for backend.risk_engine using mock contract inputs."""

import pytest
from pydantic import ValidationError

from backend.risk_engine import (
    FeatureBand,
    RiskEngineConfig,
    calculate_final_risk,
    calculate_prosodic_anomaly,
    classify_risk_level,
)

NORMAL_AUDIO = {
    "duration_seconds": 30.0,
    "pitch_mean_hz": 165.0,
    "pitch_std_hz": 35.0,
    "rms_mean": 0.04,
    "pause_ratio": 0.22,
    "speech_rate_wpm": 135.0,
}

EXTREME_AUDIO = {
    "duration_seconds": 30.0,
    "pitch_mean_hz": 240.0,
    "pitch_std_hz": 120.0,  # > 65 + 45 -> 1.0
    "rms_mean": 0.25,       # > 0.12 + 0.10 -> 1.0
    "pause_ratio": 0.0,     # < 0.10 (deviation 0.10 / 0.30 = 0.3333)
    "speech_rate_wpm": 250.0,  # > 170 + 70 -> 1.0
}

SILENT_AUDIO = {
    "duration_seconds": 10.0,
    "pitch_mean_hz": 0.0,
    "pitch_std_hz": 0.0,
    "rms_mean": 0.0,
    "pause_ratio": 1.0,
    "speech_rate_wpm": 0.0,
}


def test_normal_conversation_is_low_risk() -> None:
    text_analysis = {
        "text_risk_score": 0.10,
        "text_risk_level": "LOW",
        "text_reasons": [],
    }
    anomaly, audio_reasons = calculate_prosodic_anomaly(NORMAL_AUDIO)
    result = calculate_final_risk(text_analysis, NORMAL_AUDIO)

    assert anomaly == 0.0
    assert audio_reasons == []
    assert set(result.keys()) == {"risk_score", "risk_level", "reasons"}
    assert result["risk_score"] == pytest.approx(0.075, abs=1e-4)
    assert result["risk_level"] == "LOW"
    assert result["reasons"] == []


def test_high_text_risk_with_normal_audio_uses_weighted_baseline() -> None:
    text_analysis = {
        "text_risk_score": 0.96,
        "text_risk_level": "HIGH",
        "text_reasons": ["Suspicious payment or transfer instruction"],
    }
    result = calculate_final_risk(text_analysis, NORMAL_AUDIO)

    # 0.75 * 0.96 + 0.25 * 0.0 = 0.72 -> HIGH
    assert result["risk_score"] == pytest.approx(0.72, abs=1e-4)
    assert result["risk_level"] == "HIGH"
    assert result["reasons"] == ["Suspicious payment or transfer instruction"]


def test_credential_request_not_downgraded_by_low_audio_anomaly() -> None:
    text_analysis = {
        "text_risk_score": 0.85,
        "text_risk_level": "HIGH",
        "text_reasons": ["OTP or verification code disclosure request"],
    }
    # Calm/normal audio yields 0.0 prosodic anomaly; weighted score would be 0.6375 (MEDIUM).
    anomaly, _ = calculate_prosodic_anomaly(NORMAL_AUDIO)
    result = calculate_final_risk(text_analysis, NORMAL_AUDIO)

    assert anomaly == 0.0
    assert result["risk_level"] == "HIGH"
    assert result["risk_score"] >= 0.85


def test_critical_bank_impersonation_sets_critical_high_floor() -> None:
    text_analysis = {
        "text_risk_score": 0.70,
        "text_risk_level": "HIGH",
        "text_reasons": [
            "CRITICAL WARNING: Bank impersonation combined with sensitive credential request or urgent financial threat"
        ],
    }
    result = calculate_final_risk(text_analysis, NORMAL_AUDIO)
    assert result["risk_level"] == "HIGH"
    assert result["risk_score"] >= 0.92


def test_prosodic_anomaly_alone_cannot_trigger_high_or_medium_risk() -> None:
    """Unusual audio characteristics alone must never flag fraud/scam risk."""
    text_analysis = {
        "text_risk_score": 0.0,
        "text_risk_level": "LOW",
        "text_reasons": [],
    }
    # Even with all 4 prosodic features maxed out at 1.0:
    max_anomaly_audio = {
        "duration_seconds": 25.0,
        "pitch_mean_hz": 250.0,
        "pitch_std_hz": 130.0,
        "rms_mean": 0.30,
        "pause_ratio": 0.90,  # > 0.40 + 0.30 -> 1.0
        "speech_rate_wpm": 260.0,
    }
    anomaly, audio_reasons = calculate_prosodic_anomaly(max_anomaly_audio)
    result = calculate_final_risk(text_analysis, max_anomaly_audio)

    assert anomaly == 1.0
    assert len(audio_reasons) == 4
    # 0.75 * 0.0 + 0.25 * 1.0 = 0.25 -> still LOW
    assert result["risk_score"] == pytest.approx(0.25, abs=1e-4)
    assert result["risk_level"] == "LOW"
    for reason in result["reasons"]:
        assert "deception" not in reason.lower()
        assert "lying" not in reason.lower()
        assert reason.startswith("Supporting audio indicator:")


def test_combined_text_and_audio_reaches_high_and_matches_formula() -> None:
    text_analysis = {
        "text_risk_score": 0.85,
        "text_risk_level": "HIGH",
        "text_reasons": ["Suspicious payment or transfer instruction", "Urgent payment instruction"],
    }
    anomaly, _ = calculate_prosodic_anomaly(EXTREME_AUDIO)
    result = calculate_final_risk(text_analysis, EXTREME_AUDIO)

    expected_anomaly = (1.0 + 1.0 + (0.10 / 0.30) + 1.0) / 4.0
    expected_risk = 0.75 * 0.85 + 0.25 * round(expected_anomaly, 4)

    assert anomaly == pytest.approx(expected_anomaly, abs=1e-4)
    assert result["risk_score"] == pytest.approx(expected_risk, abs=1e-4)
    assert result["risk_level"] == "HIGH"
    assert result["reasons"][0] == "Suspicious payment or transfer instruction"
    assert result["reasons"][1] == "Urgent payment instruction"
    assert len(result["reasons"]) == 5  # 2 text + 3 audio (pause_ratio 0.333 < 0.35)


def test_medium_risk_tier_and_deduplication() -> None:
    text_analysis = {
        "text_risk_score": 0.60,
        "text_risk_level": "MEDIUM",
        "text_reasons": [
            "Urgent pressure language",
            "Urgent pressure language",
            "  ",
        ],
    }
    result = calculate_final_risk(text_analysis, NORMAL_AUDIO)

    # 0.75 * 0.60 + 0.25 * 0.0 = 0.45 -> MEDIUM
    assert result["risk_score"] == pytest.approx(0.45, abs=1e-4)
    assert result["risk_level"] == "MEDIUM"
    assert result["reasons"] == ["Urgent pressure language"]


def test_silent_and_zero_duration_audio_produce_zero_anomaly() -> None:
    zero_duration = {**NORMAL_AUDIO, "duration_seconds": 0.0}
    assert calculate_prosodic_anomaly(zero_duration) == (0.0, [])
    assert calculate_prosodic_anomaly(SILENT_AUDIO) == (0.0, [])


def test_custom_config_overrides_weights_and_thresholds() -> None:
    custom = RiskEngineConfig(
        text_weight=0.5,
        audio_weight=0.5,
        medium_threshold=0.30,
        high_threshold=0.60,
    )
    text_analysis = {
        "text_risk_score": 0.40,
        "text_risk_level": "MEDIUM",
        "text_reasons": ["Suspicious request"],
    }
    # Use all-1.0 anomaly audio -> 0.5 * 0.40 + 0.5 * 1.0 = 0.70 -> HIGH
    max_anomaly_audio = {
        "duration_seconds": 25.0,
        "pitch_mean_hz": 250.0,
        "pitch_std_hz": 130.0,
        "rms_mean": 0.30,
        "pause_ratio": 0.90,
        "speech_rate_wpm": 260.0,
    }
    result = calculate_final_risk(text_analysis, max_anomaly_audio, config=custom)
    assert result["risk_score"] == pytest.approx(0.70, abs=1e-4)
    assert result["risk_level"] == "HIGH"


def test_classify_risk_level_boundaries() -> None:
    assert classify_risk_level(0.0) == "LOW"
    assert classify_risk_level(0.3999) == "LOW"
    assert classify_risk_level(0.40) == "MEDIUM"
    assert classify_risk_level(0.6999) == "MEDIUM"
    assert classify_risk_level(0.70) == "HIGH"
    assert classify_risk_level(1.0) == "HIGH"


def test_invalid_config_raises_value_error() -> None:
    with pytest.raises(ValueError):
        RiskEngineConfig(text_weight=0.0, audio_weight=0.0)
    with pytest.raises(ValueError):
        RiskEngineConfig(medium_threshold=0.8, high_threshold=0.5)
    with pytest.raises(ValueError):
        FeatureBand(low=100.0, high=50.0, max_margin=10.0)


def test_invalid_inputs_raise_validation_error() -> None:
    with pytest.raises(ValidationError):
        calculate_final_risk({"text_risk_score": 1.5, "text_risk_level": "HIGH"}, NORMAL_AUDIO)
    with pytest.raises(ValidationError):
        calculate_final_risk(
            {"text_risk_score": 0.2, "text_risk_level": "LOW"},
            {**NORMAL_AUDIO, "pause_ratio": -0.1},
        )
