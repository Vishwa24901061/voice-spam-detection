"""Prosodic feature extraction using Librosa, SoundFile, NumPy, and YIN pitch.

Integration contract (Member 3 Module):
    extract_audio_features(audio_path: str, transcript: str = "") -> dict
    Returns:
        {
            "duration_seconds": 30.0,
            "pitch_mean_hz": 180.0,
            "pitch_std_hz": 45.0,
            "rms_mean": 0.04,
            "pause_ratio": 0.20,
            "speech_rate_wpm": 145.0
        }

Note:
    These acoustic measurements are supporting prosodic characteristics and do
    NOT independently indicate deception or fraud.
"""

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from audio_analysis.noise_reduction import reduce_noise
from audio_analysis.vad import detect_speech_activity

PITCH_FMIN_HZ = 65.0
PITCH_FMAX_HZ = 400.0
FRAME_LENGTH = 1024
HOP_LENGTH = 256


def _to_mono(signal: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio array to 1D float32 mono."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 2:
        return np.mean(arr, axis=1, dtype=np.float32)
    return arr


def extract_audio_features(audio_path: str, transcript: str = "") -> dict[str, Any]:
    """Extract duration, YIN pitch statistics, RMS energy, pause ratio, and WPM."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path.name}")

    raw_signal, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    signal = _to_mono(raw_signal)

    if sample_rate <= 0 or signal.size == 0:
        return {
            "duration_seconds": 0.0,
            "pitch_mean_hz": 0.0,
            "pitch_std_hz": 0.0,
            "rms_mean": 0.0,
            "pause_ratio": 1.0,
            "speech_rate_wpm": 0.0,
        }

    duration_seconds = float(signal.size / sample_rate)
    conditioned = reduce_noise(signal, sample_rate)

    vad_result = detect_speech_activity(
        conditioned,
        sample_rate,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    frame_rms = vad_result["frame_rms"]
    speech_mask = vad_result["speech_mask"]
    pause_ratio = float(vad_result["pause_ratio"])

    rms_mean = float(np.mean(frame_rms)) if frame_rms.size else 0.0

    # Estimate fundamental frequency (F0) with YIN only when speech activity exists.
    pitch_mean_hz = 0.0
    pitch_std_hz = 0.0
    effective_frame = min(FRAME_LENGTH, max(64, conditioned.size))
    effective_hop = min(HOP_LENGTH, max(32, effective_frame // 4))
    max_feasible_fmax = min(PITCH_FMAX_HZ, (sample_rate / 2.0) * 0.9)

    if np.any(speech_mask) and PITCH_FMIN_HZ < max_feasible_fmax and conditioned.size >= effective_frame:
        f0 = librosa.yin(
            y=conditioned,
            fmin=PITCH_FMIN_HZ,
            fmax=max_feasible_fmax,
            sr=sample_rate,
            frame_length=effective_frame,
            hop_length=effective_hop,
            center=True,
        )
        # Align speech mask length with YIN output frames.
        aligned_len = min(len(f0), len(speech_mask))
        voiced_f0 = f0[:aligned_len][speech_mask[:aligned_len]]
        valid_f0 = voiced_f0[
            np.isfinite(voiced_f0)
            & (voiced_f0 > PITCH_FMIN_HZ + 1.0)
            & (voiced_f0 < max_feasible_fmax - 1.0)
        ]
        if valid_f0.size > 0:
            pitch_mean_hz = float(np.mean(valid_f0))
            pitch_std_hz = float(np.std(valid_f0))

    word_count = len((transcript or "").split())
    speech_rate_wpm = (word_count / (duration_seconds / 60.0)) if (word_count > 0 and duration_seconds > 0.0) else 0.0

    return {
        "duration_seconds": round(max(0.0, duration_seconds), 4),
        "pitch_mean_hz": round(max(0.0, pitch_mean_hz), 2),
        "pitch_std_hz": round(max(0.0, pitch_std_hz), 2),
        "rms_mean": round(max(0.0, rms_mean), 6),
        "pause_ratio": round(max(0.0, min(1.0, pause_ratio)), 4),
        "speech_rate_wpm": round(max(0.0, speech_rate_wpm), 2),
    }
