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
    assert "OTP or verification code request" in reasons
    assert "Possible authority or support impersonation" in reasons
    assert "Urgent pressure or threat language" in reasons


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
