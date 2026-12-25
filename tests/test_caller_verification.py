"""Tests for Stage 1 caller verification and two-stage final risk decisions."""

import io
from pathlib import Path
import struct
import sys
import types
import wave

import pytest
from fastapi.testclient import TestClient

from backend.caller_verification import normalize_phone_number, verify_caller
from backend.main import create_app
from backend.risk_engine import calculate_final_risk
from speech_nlp.scam_classifier import classify_text

NORMAL_AUDIO = {
    "duration_seconds": 20.0,
    "pitch_mean_hz": 150.0,
    "pitch_std_hz": 30.0,
    "rms_mean": 0.04,
    "pause_ratio": 0.25,
    "speech_rate_wpm": 135.0,
}

BENIGN_TEXT = {
    "text_risk_score": 0.12,
    "text_risk_level": "LOW",
    "text_reasons": [],
}

SUSPICIOUS_TEXT = {
    "text_risk_score": 0.52,
    "text_risk_level": "MEDIUM",
    "text_reasons": ["Urgent pressure or threat language"],
}

OTP_TEXT = {
    "text_risk_score": 0.85,
    "text_risk_level": "HIGH",
    "text_reasons": ["OTP or verification code disclosure request"],
}


def _make_wav() -> bytes:
    frames = struct.pack("<" + "h" * 1600, *([0] * 1600))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(frames)
    return buf.getvalue()


def test_phone_normalization_and_validation() -> None:
    assert normalize_phone_number("+91 98765-00001") == "+919876500001"
    with pytest.raises(ValueError):
        normalize_phone_number("")
    with pytest.raises(ValueError):
        normalize_phone_number("abc-123")


def test_verify_caller_statuses_and_mock_flag() -> None:
    trusted = verify_caller("98765-00001")
    assert trusted["verification_status"] == "TRUSTED"
    assert trusted["phone_number"] == "+919876500001"
    assert trusted["is_mock_database"] is True

    unknown = verify_caller("+919123456789")
    assert unknown["verification_status"] == "UNKNOWN"
    assert unknown["caller_name"] == "Unknown Caller"
    assert unknown["is_mock_database"] is True

    spam = verify_caller("+919999900001")
    assert spam["verification_status"] == "REPORTED_SPAM"
    assert spam["spam_reports"] > 0
    assert spam["is_mock_database"] is True


def test_two_stage_final_risk_decision_matrix() -> None:
    trusted = verify_caller("+919876500001")
    unknown = verify_caller("+919123456789")
    spam = verify_caller("+919999900001")

    # 1. Trusted caller + normal conversation = LOW
    r1 = calculate_final_risk(BENIGN_TEXT, NORMAL_AUDIO, caller_verification=trusted)
    assert r1["risk_level"] == "LOW"

    # 2. Trusted caller + sensitive credential request = HIGH + spoofing warning
    r2 = calculate_final_risk(OTP_TEXT, NORMAL_AUDIO, caller_verification=trusted)
    assert r2["risk_level"] == "HIGH"
    assert r2["risk_score"] >= 0.85
    assert any("spoofed" in reason.lower() for reason in r2["reasons"])

    # 3. Unknown caller + normal conversation = LOW or MEDIUM
    r3 = calculate_final_risk(BENIGN_TEXT, NORMAL_AUDIO, caller_verification=unknown)
    assert r3["risk_level"] in {"LOW", "MEDIUM"}

    # 4. Unknown caller + suspicious conversation = MEDIUM
    r4 = calculate_final_risk(SUSPICIOUS_TEXT, NORMAL_AUDIO, caller_verification=unknown)
    assert r4["risk_level"] == "MEDIUM"

    # 5. Unknown caller + OTP/password request = HIGH
    r5 = calculate_final_risk(OTP_TEXT, NORMAL_AUDIO, caller_verification=unknown)
    assert r5["risk_level"] == "HIGH"
    assert r5["risk_score"] >= 0.88

    # 6. Reported spam caller + normal conversation = HIGH
    r6 = calculate_final_risk(BENIGN_TEXT, NORMAL_AUDIO, caller_verification=spam)
    assert r6["risk_level"] == "HIGH"
    assert r6["risk_score"] >= 0.90

    # 7. Protective reminder from trusted or unknown caller stays LOW/non-HIGH
    reminder_text = classify_text("Never share your OTP with anyone.")
    r7_trusted = calculate_final_risk(reminder_text, NORMAL_AUDIO, caller_verification=trusted)
    r7_unknown = calculate_final_risk(reminder_text, NORMAL_AUDIO, caller_verification=unknown)
    assert r7_trusted["risk_level"] == "LOW"
    assert r7_unknown["risk_level"] in {"LOW", "MEDIUM"}


def test_caller_verification_endpoints_and_analyze_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_mod = types.ModuleType("speech_nlp.transcription")
    tx_mod.transcribe_audio = lambda path: {  # type: ignore[attr-defined]
        "language": "en",
        "transcript": "Please share your UPI PIN right now.",
        "segments": [{"start": 0.0, "end": 2.0, "text": "Please share your UPI PIN right now."}],
    }
    monkeypatch.setitem(sys.modules, "speech_nlp.transcription", tx_mod)

    app = create_app(db_path=tmp_path / "two_stage.sqlite3")
    with TestClient(app) as client:
        # Directory endpoint
        directory = client.get("/api/caller/directory")
        assert directory.status_code == 200
        assert any(item["verification_status"] == "TRUSTED" for item in directory.json())
        assert any(item["verification_status"] == "REPORTED_SPAM" for item in directory.json())

        # Standalone verify endpoint
        ok = client.get("/api/caller/verify", params={"phone_number": "+919999900001"})
        assert ok.status_code == 200
        assert ok.json()["verification_status"] == "REPORTED_SPAM"

        bad = client.get("/api/caller/verify", params={"phone_number": "not-a-phone"})
        assert bad.status_code == 400

        # Invalid phone rejected on /api/analyze
        invalid_analyze = client.post(
            "/api/analyze",
            files={"file": ("call.wav", _make_wav(), "audio/wav")},
            data={"phone_number": "bad"},
        )
        assert invalid_analyze.status_code == 400

        # Trusted caller requesting UPI PIN -> HIGH + spoofing warning + persisted in history
        res = client.post(
            "/api/analyze",
            files={"file": ("call.wav", _make_wav(), "audio/wav")},
            data={"phone_number": "+919876500001"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["risk_level"] == "HIGH"
        assert body["caller_verification"]["verification_status"] == "TRUSTED"
        assert any("spoofed" in reason.lower() for reason in body["reasons"])

        saved = client.get(f"/api/result/{body['analysis_id']}").json()
        assert saved["caller_verification"] == body["caller_verification"]

        history = client.get("/api/history").json()
        assert history[0]["caller_phone"] == "+919876500001"
        assert history[0]["caller_status"] == "TRUSTED"
