"""Integration tests for POST /api/analyze and GET /api/result/{analysis_id}."""

import io
import os
from pathlib import Path
import struct
import sys
import types
import wave

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


def _make_valid_wav_bytes(
    sample_rate: int = 16000,
    duration_seconds: float = 0.25,
    channels: int = 1,
) -> bytes:
    """Create minimal valid PCM 16-bit WAV bytes in memory for testing."""
    num_frames = int(sample_rate * duration_seconds)
    samples = struct.pack("<" + "h" * (num_frames * channels), *([0] * num_frames * channels))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples)
    return buffer.getvalue()


def _install_mock_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transcription_payload: dict | None = None,
    classification_payload: dict | None = None,
    audio_payload: dict | None = None,
    captured_paths: list[str] | None = None,
    raise_in_transcribe: Exception | None = None,
) -> None:
    """Register temporary mock teammate modules adhering to Section 8 contracts."""
    speech_pkg = types.ModuleType("speech_nlp")
    audio_pkg = types.ModuleType("audio_analysis")

    transcription_mod = types.ModuleType("speech_nlp.transcription")
    classifier_mod = types.ModuleType("speech_nlp.scam_classifier")
    feature_mod = types.ModuleType("audio_analysis.feature_extraction")

    def fake_transcribe_audio(audio_path: str) -> dict:
        if captured_paths is not None:
            captured_paths.append(audio_path)
        if raise_in_transcribe is not None:
            raise raise_in_transcribe
        return transcription_payload or {
            "language": "en",
            "transcript": "Please share your OTP immediately to avoid account suspension.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.2,
                    "text": "Please share your OTP immediately to avoid account suspension.",
                }
            ],
        }

    def fake_classify_text(transcript: str) -> dict:
        assert isinstance(transcript, str)
        return classification_payload or {
            "text_risk_score": 0.88,
            "text_risk_level": "HIGH",
            "text_reasons": [
                "Sensitive credential request",
                "Urgent pressure language",
            ],
        }

    def fake_extract_audio_features(audio_path: str, transcript: str = "") -> dict:
        assert os.path.exists(audio_path)
        return audio_payload or {
            "duration_seconds": 3.2,
            "pitch_mean_hz": 175.0,
            "pitch_std_hz": 40.0,
            "rms_mean": 0.045,
            "pause_ratio": 0.18,
            "speech_rate_wpm": 160.0,
        }

    transcription_mod.transcribe_audio = fake_transcribe_audio  # type: ignore[attr-defined]
    classifier_mod.classify_text = fake_classify_text  # type: ignore[attr-defined]
    feature_mod.extract_audio_features = fake_extract_audio_features  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "speech_nlp", speech_pkg)
    monkeypatch.setitem(sys.modules, "speech_nlp.transcription", transcription_mod)
    monkeypatch.setitem(sys.modules, "speech_nlp.scam_classifier", classifier_mod)
    monkeypatch.setitem(sys.modules, "audio_analysis", audio_pkg)
    monkeypatch.setitem(sys.modules, "audio_analysis.feature_extraction", feature_mod)


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "test_analyses.sqlite3")
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_analyze_rejects_non_wav_extension(client: TestClient) -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.mp3", b"not-a-wav", "audio/mpeg")},
    )
    assert response.status_code == 400
    assert "WAV" in response.json()["detail"]


def test_analyze_rejects_empty_wav_file(client: TestClient) -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_analyze_rejects_corrupted_wav_bytes(client: TestClient) -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("corrupt.wav", b"RIFF1234WAVEgarbage", "audio/wav")},
    )
    assert response.status_code == 400


def test_analyze_rejects_oversized_upload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    oversized = b"0" * (1024 * 1024 + 10)
    response = client.post(
        "/api/analyze",
        files={"file": ("huge.wav", oversized, "audio/wav")},
    )
    assert response.status_code == 413


def test_analyze_returns_503_when_teammate_modules_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "speech_nlp.transcription", None)
    wav_bytes = _make_valid_wav_bytes()
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 503
    assert "not yet integrated" in response.json()["detail"].lower()


def test_analyze_real_classifier_and_audio_modules_integration(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real NLP classifier + real Librosa/YIN extraction + Risk Engine."""
    import speech_nlp.transcription as tx_mod

    def stub_transcribe_audio(audio_path: str) -> dict:
        return {
            "language": "en",
            "transcript": (
                "Hello this is the fraud department please read back the six digit OTP "
                "immediately or your account will be blocked."
            ),
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Hello this is the fraud department please read back the six digit OTP immediately or your account will be blocked.",
                }
            ],
        }

    monkeypatch.setattr(tx_mod, "transcribe_audio", stub_transcribe_audio)

    # Generate a real 1-second 220 Hz sine wave WAV.
    import numpy as np
    import soundfile as sf

    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV")

    response = client.post(
        "/api/analyze",
        files={"file": ("integration_tone.wav", buf.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["text_risk_score"] >= 0.92
    assert payload["audio_features"]["duration_seconds"] == pytest.approx(1.0, abs=0.05)
    assert 200.0 <= payload["audio_features"]["pitch_mean_hz"] <= 240.0
    assert payload["risk_level"] == "HIGH"
    assert any(r.startswith("CRITICAL WARNING:") for r in payload["reasons"])
    assert len(payload["reasons"]) >= 1


def test_analyze_end_to_end_and_retrieve_from_sqlite(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_paths: list[str] = []
    _install_mock_modules(monkeypatch, captured_paths=captured_paths)

    wav_bytes = _make_valid_wav_bytes()
    response = client.post(
        "/api/analyze",
        files={"file": ("call_sample.wav", wav_bytes, "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()

    # Exact Section 9 response fields.
    assert set(data.keys()) == {
        "analysis_id",
        "transcript",
        "language",
        "segments",
        "text_risk_score",
        "prosodic_anomaly_score",
        "risk_score",
        "risk_level",
        "reasons",
        "audio_features",
        "latency_ms",
    }
    assert data["language"] == "en"
    assert data["text_risk_score"] == pytest.approx(0.88, abs=1e-4)
    assert data["prosodic_anomaly_score"] == 0.0
    # Sensitive credential request is NOT downgraded to MEDIUM by low audio anomaly.
    assert data["risk_score"] == pytest.approx(0.88, abs=1e-4)
    assert data["risk_level"] == "HIGH"
    assert data["latency_ms"] >= 0

    # Temp file must have been deleted after processing.
    assert len(captured_paths) == 1
    assert not os.path.exists(captured_paths[0])

    # Retrieve persisted result via GET /api/result/{analysis_id}.
    get_response = client.get(f"/api/result/{data['analysis_id']}")
    assert get_response.status_code == 200
    assert get_response.json() == data


def test_analyze_returns_502_on_invalid_module_contract(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_mock_modules(
        monkeypatch,
        classification_payload={
            "text_risk_score": 1.8,  # Invalid: exceeds 1.0
            "text_risk_level": "HIGH",
            "text_reasons": ["Broken output"],
        },
    )
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.wav", _make_valid_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 502
    assert "invalid response structure" in response.json()["detail"].lower()


def test_analyze_hides_internal_exception_details(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_paths: list[str] = []
    _install_mock_modules(
        monkeypatch,
        captured_paths=captured_paths,
        raise_in_transcribe=RuntimeError("secret internal path C:/private/key.pem"),
    )
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.wav", _make_valid_wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "An internal server error occurred."}
    assert "secret" not in response.text
    assert len(captured_paths) == 1
    assert not os.path.exists(captured_paths[0])


def test_get_result_returns_404_for_unknown_id(client: TestClient) -> None:
    response = client.get("/api/result/does-not-exist-123")
    assert response.status_code == 404
    assert response.json() == {"detail": "Analysis result not found."}
