"""Speech-to-text transcription module using faster-whisper (CPU int8).

Integration contract (Member 2 Module 1):
    transcribe_audio(audio_path: str) -> dict
    Returns:
        {
            "language": "en",
            "transcript": "Recognised conversation",
            "segments": [
                {"start": 0.0, "end": 2.5, "text": "Recognised words"}
            ]
        }
"""

import os
from pathlib import Path
import threading
from typing import Any

DEFAULT_MODEL_SIZE = "base"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"

_model_lock = threading.Lock()
_cached_model: Any = None
_cached_key: tuple[str, str, str] | None = None


def _get_model() -> Any:
    """Lazily load and cache the faster-whisper model (CPU int8 by default)."""
    global _cached_model, _cached_key

    model_size = os.getenv("WHISPER_MODEL_SIZE", DEFAULT_MODEL_SIZE).strip()
    device = os.getenv("WHISPER_DEVICE", DEFAULT_DEVICE).strip()
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", DEFAULT_COMPUTE_TYPE).strip()
    key = (model_size, device, compute_type)

    with _model_lock:
        if _cached_model is not None and _cached_key == key:
            return _cached_model

        from faster_whisper import WhisperModel

        _cached_model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )
        _cached_key = key
        return _cached_model


def _get_vad_filter_enabled() -> bool:
    """Read optional WHISPER_VAD_FILTER flag (defaults to False for Windows stability).

    Note:
        faster-whisper's internal Silero VAD imports onnxruntime, which can trigger
        a native access violation on some Windows builds alongside ctranslate2.
        Dedicated energy-based VAD is handled separately in audio_analysis/vad.py.
    """
    return os.getenv("WHISPER_VAD_FILTER", "false").strip().lower() in {"1", "true", "yes"}


def transcribe_audio(audio_path: str) -> dict[str, Any]:
    """Transcribe a local audio file into language, full transcript, and segments."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path.name}")

    model = _get_model()
    raw_segments, info = model.transcribe(
        str(path),
        beam_size=5,
        vad_filter=_get_vad_filter_enabled(),
    )

    segments: list[dict[str, Any]] = []
    text_parts: list[str] = []

    for seg in raw_segments:
        cleaned = (seg.text or "").strip()
        start = round(max(0.0, float(seg.start)), 3)
        end = round(max(start, float(seg.end)), 3)
        if cleaned:
            segments.append({"start": start, "end": end, "text": cleaned})
            text_parts.append(cleaned)

    language = (getattr(info, "language", None) or "unknown").strip() or "unknown"
    transcript = " ".join(text_parts).strip()

    return {
        "language": language,
        "transcript": transcript,
        "segments": segments,
    }
