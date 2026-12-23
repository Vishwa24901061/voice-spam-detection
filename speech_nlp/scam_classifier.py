"""Suspicious transcript classifier using TF-IDF + Logistic Regression and context rules.

Integration contract (Member 2 Module 2):
    classify_text(transcript: str) -> dict
    Returns:
        {
            "text_risk_score": 0.85,
            "text_risk_level": "HIGH",
            "text_reasons": ["Sensitive credential disclosure request ...", ...]
        }
"""

from pathlib import Path
import threading
from typing import Any

import joblib

from speech_nlp.preprocessing import analyze_sensitive_context

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "scam_classifier.joblib"
MEDIUM_THRESHOLD = 0.40
HIGH_THRESHOLD = 0.70

# Context-aware risk floors/caps ensuring critical semantic disclosures are not
# missed by a small-sample TF-IDF model and pure security reminders stay LOW.
CREDENTIAL_DISCLOSURE_FLOOR = 0.85
CRITICAL_WARNING_FLOOR = 0.92
PROTECTIVE_WARNING_CAP = 0.20

_model_lock = threading.Lock()
_cached_model: Any = None
_cached_mtime: float | None = None


def _load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Lazily load and cache the trained Joblib pipeline (reloads if file changes)."""
    global _cached_model, _cached_mtime

    if not model_path.is_file():
        raise FileNotFoundError(
            "Trained NLP model not found. Run 'python -m speech_nlp.train' first."
        )

    mtime = model_path.stat().st_mtime
    with _model_lock:
        if _cached_model is not None and _cached_mtime == mtime:
            return _cached_model
        _cached_model = joblib.load(model_path)
        _cached_mtime = mtime
        return _cached_model


def _score_to_level(score: float) -> str:
    if score >= HIGH_THRESHOLD:
        return "HIGH"
    if score >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def classify_text(transcript: str) -> dict[str, Any]:
    """Classify a conversation transcript and return risk score, tier, and reasons."""
    text = (transcript or "").strip()
    if not text:
        return {
            "text_risk_score": 0.0,
            "text_risk_level": "LOW",
            "text_reasons": [],
        }

    model = _load_model()
    probabilities = model.predict_proba([text])[0]
    raw_score = float(probabilities[1]) if len(probabilities) > 1 else float(probabilities[0])
    risk_score = max(0.0, min(1.0, raw_score))

    context = analyze_sensitive_context(text)
    reasons: list[str] = list(context["reasons"])

    if context["is_critical_warning"]:
        risk_score = max(risk_score, CRITICAL_WARNING_FLOOR)
    elif context["has_disclosure_request"]:
        risk_score = max(risk_score, CREDENTIAL_DISCLOSURE_FLOOR)
    elif context["is_protective_warning_only"]:
        # Avoid flagging legitimate warnings such as "we will never ask for your OTP".
        risk_score = min(risk_score, PROTECTIVE_WARNING_CAP)

    risk_score = round(risk_score, 4)
    risk_level = _score_to_level(risk_score)

    if risk_score >= MEDIUM_THRESHOLD and not reasons:
        reasons.append("ML model flagged elevated suspicious phrasing")

    return {
        "text_risk_score": risk_score,
        "text_risk_level": risk_level,
        "text_reasons": reasons,
    }
