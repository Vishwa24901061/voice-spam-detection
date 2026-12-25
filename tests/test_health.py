"""Tests for the FastAPI health endpoint and core Pydantic schemas."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.main import APP_VERSION, SERVICE_NAME, app
from backend.schemas import (
    AnalysisResponse,
    AudioFeatures,
    SpeechSegment,
    TextAnalysisResult,
    TranscriptionResult,
)

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": SERVICE_NAME,
        "version": APP_VERSION,
    }


def test_health_endpoint_cors_for_local_vite_frontend() -> None:
    origin = "http://localhost:5173"
    response = client.options(
        "/health",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin


def test_speech_segment_rejects_end_before_start() -> None:
    with pytest.raises(ValidationError):
        SpeechSegment(start=3.0, end=1.0, text="Invalid segment range")


def test_text_analysis_schema_rejects_out_of_range_score() -> None:
    with pytest.raises(ValidationError):
        TextAnalysisResult(
            text_risk_score=1.2,
            text_risk_level="HIGH",
            text_reasons=["Score exceeds maximum"],
        )


def test_audio_features_schema_rejects_invalid_pause_ratio() -> None:
    with pytest.raises(ValidationError):
        AudioFeatures(
            duration_seconds=10.0,
            pitch_mean_hz=150.0,
            pitch_std_hz=20.0,
            rms_mean=0.03,
            pause_ratio=1.5,
            speech_rate_wpm=130.0,
        )


def test_analysis_response_accepts_valid_contract_payload() -> None:
    transcription = TranscriptionResult(
        language="en",
        transcript="Sample contract check",
        segments=[SpeechSegment(start=0.0, end=2.0, text="Sample contract check")],
    )
    payload = AnalysisResponse(
        analysis_id="test-id-001",
        transcript=transcription.transcript,
        language=transcription.language,
        segments=transcription.segments,
        text_risk_score=0.2,
        prosodic_anomaly_score=0.1,
        risk_score=0.175,
        risk_level="LOW",
        reasons=[],
        audio_features=AudioFeatures(
            duration_seconds=2.0,
            pitch_mean_hz=140.0,
            pitch_std_hz=15.0,
            rms_mean=0.02,
            pause_ratio=0.1,
            speech_rate_wpm=90.0,
        ),
        latency_ms=100,
    )
    assert payload.risk_level == "LOW"
    assert payload.segments[0].end == 2.0
