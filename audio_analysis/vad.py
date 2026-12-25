"""Energy-based Voice Activity Detection (VAD) for pause and speech ratio metrics."""

from typing import Any

import librosa
import numpy as np


def detect_speech_activity(
    signal: np.ndarray,
    sample_rate: int,
    frame_length: int = 1024,
    hop_length: int = 256,
    energy_threshold_ratio: float = 0.08,
    min_rms_floor: float = 0.005,
) -> dict[str, Any]:
    """Classify short-time frames into speech vs non-speech pauses using RMS energy.

    Uses an adaptive threshold ``max(min_rms_floor, peak_rms * energy_threshold_ratio)``
    so silent recordings yield ``pause_ratio = 1.0`` and ``speech_ratio = 0.0``.
    """
    audio = np.asarray(signal, dtype=np.float32)
    if audio.size == 0 or sample_rate <= 0:
        return {
            "frame_rms": np.array([], dtype=np.float32),
            "speech_mask": np.array([], dtype=bool),
            "speech_ratio": 0.0,
            "pause_ratio": 1.0,
        }

    effective_frame = min(frame_length, max(64, audio.size))
    effective_hop = min(hop_length, max(32, effective_frame // 4))

    frame_rms = librosa.feature.rms(
        y=audio,
        frame_length=effective_frame,
        hop_length=effective_hop,
        center=True,
    )[0]

    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    if peak_rms < min_rms_floor:
        speech_mask = np.zeros(frame_rms.shape, dtype=bool)
    else:
        threshold = max(min_rms_floor, peak_rms * energy_threshold_ratio)
        speech_mask = frame_rms >= threshold

    total_frames = int(speech_mask.size)
    speech_ratio = float(np.sum(speech_mask) / total_frames) if total_frames > 0 else 0.0
    speech_ratio = max(0.0, min(1.0, speech_ratio))
    pause_ratio = max(0.0, min(1.0, 1.0 - speech_ratio))

    return {
        "frame_rms": frame_rms,
        "speech_mask": speech_mask,
        "speech_ratio": round(speech_ratio, 4),
        "pause_ratio": round(pause_ratio, 4),
    }
