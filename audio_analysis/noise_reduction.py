"""Lightweight audio conditioning suited for telephonic speech analysis."""

import numpy as np
from scipy.signal import butter, filtfilt


def reduce_noise(
    signal: np.ndarray,
    sample_rate: int,
    low_cut_hz: float = 80.0,
    high_cut_hz: float = 3800.0,
    filter_order: int = 4,
) -> np.ndarray:
    """Remove DC offset and apply a gentle speech bandpass filter.

    Designed to attenuate low-frequency hum and high-frequency hiss while
    preserving fundamental pitch and energy characteristics needed for prosodic
    feature extraction. Returns float32 audio.
    """
    audio = np.asarray(signal, dtype=np.float32)
    if audio.size == 0 or sample_rate <= 0:
        return audio

    # Remove DC offset.
    audio = audio - float(np.mean(audio))

    nyquist = sample_rate / 2.0
    effective_low = max(1.0, low_cut_hz)
    effective_high = min(high_cut_hz, nyquist * 0.95)

    # Skip filtering if sample rate or signal length is too small for filtfilt.
    min_padlen = 3 * (2 * filter_order + 1)
    if effective_low >= effective_high or audio.size <= min_padlen:
        return audio

    sos_b, sos_a = butter(
        filter_order,
        [effective_low / nyquist, effective_high / nyquist],
        btype="bandpass",
    )
    filtered = filtfilt(sos_b, sos_a, audio.astype(np.float64))
    return filtered.astype(np.float32)
