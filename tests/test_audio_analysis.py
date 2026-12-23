"""Unit tests for audio_analysis noise reduction, VAD, and feature extraction."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_analysis.feature_extraction import extract_audio_features
from audio_analysis.noise_reduction import reduce_noise
from audio_analysis.vad import detect_speech_activity


def _write_tone_with_pause_wav(
    path: Path,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
    tone_seconds: float = 1.0,
    pause_seconds: float = 0.5,
    amplitude: float = 0.25,
) -> None:
    t = np.linspace(0.0, tone_seconds, int(sample_rate * tone_seconds), endpoint=False)
    tone = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    silence = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)
    signal = np.concatenate([tone, silence])
    sf.write(str(path), signal, sample_rate)


def test_reduce_noise_removes_dc_and_preserves_length() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    raw = (0.3 + 0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    cleaned = reduce_noise(raw, sr)

    assert cleaned.shape == raw.shape
    assert cleaned.dtype == np.float32
    assert abs(float(np.mean(cleaned))) < 0.01


def test_vad_detects_silence_and_mixed_activity() -> None:
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    silent_vad = detect_speech_activity(silence, sr)
    assert silent_vad["speech_ratio"] == 0.0
    assert silent_vad["pause_ratio"] == 1.0

    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    tone = (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    mixed = np.concatenate([tone, silence])
    mixed_vad = detect_speech_activity(mixed, sr)
    assert 0.35 <= mixed_vad["pause_ratio"] <= 0.65
    assert 0.35 <= mixed_vad["speech_ratio"] <= 0.65


def test_extract_audio_features_on_tone_with_pause(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone_220hz.wav"
    _write_tone_with_pause_wav(wav_path, freq_hz=220.0, tone_seconds=1.0, pause_seconds=0.5)

    features = extract_audio_features(
        str(wav_path),
        transcript="Please verify the meeting time for tomorrow afternoon",
    )

    assert set(features.keys()) == {
        "duration_seconds",
        "pitch_mean_hz",
        "pitch_std_hz",
        "rms_mean",
        "pause_ratio",
        "speech_rate_wpm",
    }
    assert features["duration_seconds"] == pytest.approx(1.5, abs=0.05)
    assert 200.0 <= features["pitch_mean_hz"] <= 240.0
    assert features["rms_mean"] > 0.05
    assert 0.20 <= features["pause_ratio"] <= 0.50
    # 8 words / (1.5 / 60 min) = 320 WPM
    assert features["speech_rate_wpm"] == pytest.approx(320.0, abs=2.0)


def test_extract_audio_features_on_silence(tmp_path: Path) -> None:
    wav_path = tmp_path / "silence.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

    features = extract_audio_features(str(wav_path), transcript="")
    assert features["duration_seconds"] == pytest.approx(1.0, abs=0.05)
    assert features["pitch_mean_hz"] == 0.0
    assert features["pitch_std_hz"] == 0.0
    assert features["rms_mean"] == 0.0
    assert features["pause_ratio"] == 1.0
    assert features["speech_rate_wpm"] == 0.0


def test_extract_audio_features_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        extract_audio_features("missing_file_98765.wav")
