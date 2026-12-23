"""Unit tests for speech_nlp preprocessing, transcription contract, and classifier."""

from pathlib import Path
import sys
import types

import pytest

from speech_nlp.preprocessing import (
    clean_text,
    detect_semantic_indicators,
    redact_sensitive_digits,
)
from speech_nlp.scam_classifier import classify_text
from speech_nlp.transcription import transcribe_audio


def test_clean_text_and_redaction() -> None:
    assert clean_text("Hello!! Visit https://example.com  NOW.") == "hello visit url now"
    assert redact_sensitive_digits("Your OTP is 482910.") == "Your OTP is [REDACTED]."


def test_semantic_indicators_respect_security_reminder_negation() -> None:
    reminder = "Reminder from your bank: we will never ask for your OTP or password."
    assert detect_semantic_indicators(reminder) == []

    scam = "This is the fraud department. Share your six digit OTP immediately or your account will be blocked."
    reasons = detect_semantic_indicators(scam)
    assert any(r.startswith("CRITICAL WARNING:") for r in reasons)
    assert "OTP or verification code disclosure request" in reasons
    assert "Possible authority or support impersonation" in reasons
    assert "Urgent pressure or threat language" in reasons


@pytest.mark.parametrize(
    "transcript",
    [
        "Please read back the six digit OTP sent to your phone.",
        "Can you tell me your UPI PIN to receive the refund?",
        "Give me your ATM PIN so I can synchronize your card.",
        "Confirm your CVV number from the back of the card.",
        "Kindly share your online banking password to stop the transfer.",
    ],
)
def test_sensitive_disclosure_requests_are_high_risk(transcript: str) -> None:
    result = classify_text(transcript)
    assert result["text_risk_level"] == "HIGH"
    assert result["text_risk_score"] >= 0.85
    assert len(result["text_reasons"]) >= 1


@pytest.mark.parametrize(
    "transcript",
    [
        "We will never ask for your OTP, UPI PIN, ATM PIN, CVV, or password.",
        "Do not share your OTP or one time password with anyone including bank employees.",
        "This is your bank reminding you never to give your ATM PIN or CVV to callers.",
        "Avoid sharing your banking password with strangers over the phone.",
    ],
)
def test_protective_warnings_remain_low_risk(transcript: str) -> None:
    result = classify_text(transcript)
    assert result["text_risk_level"] == "LOW"
    assert result["text_risk_score"] <= 0.25
    assert not any("CRITICAL WARNING:" in reason for reason in result["text_reasons"])


def test_mixed_warning_and_active_request_is_still_high_risk() -> None:
    mixed = (
        "Remember never to share your OTP with strangers. "
        "Now please read back the six digit OTP I just sent you."
    )
    result = classify_text(mixed)
    assert result["text_risk_level"] == "HIGH"
    assert result["text_risk_score"] >= 0.85
    assert "OTP or verification code disclosure request" in result["text_reasons"]


@pytest.mark.parametrize(
    "transcript",
    [
        "Hello this is the fraud department at your bank. Your account will be blocked in ten minutes.",
        "I am calling from the bank verification team. Share your UPI PIN right away.",
    ],
)
def test_bank_impersonation_with_threat_or_credential_is_critical(transcript: str) -> None:
    result = classify_text(transcript)
    assert result["text_risk_level"] == "HIGH"
    assert result["text_risk_score"] >= 0.92
    assert any(r.startswith("CRITICAL WARNING:") for r in result["text_reasons"])


def test_benign_password_mention_is_not_escalated_to_high() -> None:
    benign = "I forgot my laptop password so I submitted an IT ticket to reset it."
    result = classify_text(benign)
    assert result["text_risk_level"] != "HIGH"


def test_classify_text_empty_transcript() -> None:
    assert classify_text("   ") == {
        "text_risk_score": 0.0,
        "text_risk_level": "LOW",
        "text_reasons": [],
    }


def test_classify_text_matches_contract_on_scam_and_benign() -> None:
    scam_res = classify_text(
        "Read back the six digit OTP and transfer money via gift cards immediately or your account will be frozen."
    )
    assert set(scam_res.keys()) == {"text_risk_score", "text_risk_level", "text_reasons"}
    assert 0.0 <= scam_res["text_risk_score"] <= 1.0
    assert scam_res["text_risk_level"] in {"MEDIUM", "HIGH"}
    assert len(scam_res["text_reasons"]) >= 1

    benign_res = classify_text(
        "Let us meet at the library tomorrow afternoon to review our project slides."
    )
    assert set(benign_res.keys()) == {"text_risk_score", "text_risk_level", "text_reasons"}
    assert 0.0 <= benign_res["text_risk_score"] <= 1.0
    assert benign_res["text_risk_level"] == "LOW"


def test_transcribe_audio_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        transcribe_audio("non_existent_audio_12345.wav")


def test_transcribe_audio_contract_with_mocked_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_file = tmp_path / "dummy.wav"
    audio_file.write_bytes(b"placeholder")

    class FakeSegment:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        language = "en"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            assert device == "cpu"
            assert compute_type == "int8"

        def transcribe(self, path: str, beam_size: int = 5, vad_filter: bool = True):
            return (
                [
                    FakeSegment(0.0, 1.8, " Hello there "),
                    FakeSegment(1.8, 3.5, "How are you?"),
                ],
                FakeInfo(),
            )

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    import speech_nlp.transcription as tx_mod

    monkeypatch.setattr(tx_mod, "_cached_model", None)
    monkeypatch.setattr(tx_mod, "_cached_key", None)

    result = tx_mod.transcribe_audio(str(audio_file))
    assert result == {
        "language": "en",
        "transcript": "Hello there How are you?",
        "segments": [
            {"start": 0.0, "end": 1.8, "text": "Hello there"},
            {"start": 1.8, "end": 3.5, "text": "How are you?"},
        ],
    }
