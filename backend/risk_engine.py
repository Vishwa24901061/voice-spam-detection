"""Explainable weighted risk engine combining semantic and prosodic evidence.

IMPORTANT LIMITATIONS (for academic review and reporting):
1. The default weights (0.75 text / 0.25 audio) and risk thresholds are
   initial experimental baseline choices, NOT proven optimal weights or a
   calibrated probability of fraud.
2. Prosodic characteristics (pitch, RMS energy, pause ratio, speaking rate)
   do NOT independently prove fraud or deception. They are normalised into a
   supporting heuristic deviation score to be evaluated experimentally
   against text-only and audio-only baselines.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.schemas import AudioFeatures, RiskEngineResult, RiskLevel, TextAnalysisResult

# Default baseline weights (must be non-negative; normalised if they don't sum to 1).
DEFAULT_TEXT_WEIGHT = 0.75
DEFAULT_AUDIO_WEIGHT = 0.25

# Default risk tier thresholds on the combined [0.0, 1.0] Risk Index.
DEFAULT_MEDIUM_THRESHOLD = 0.40
DEFAULT_HIGH_THRESHOLD = 0.70

# Minimum individual sub-score required to surface a supporting audio reason.
DEFAULT_AUDIO_REASON_THRESHOLD = 0.35

# High-severity semantic override floors so a calm/low-anomaly voice NEVER
# downgrades an active credential disclosure request or critical bank impersonation
# from HIGH to MEDIUM.
CRITICAL_WARNING_RISK_FLOOR = 0.92
CREDENTIAL_DISCLOSURE_RISK_FLOOR = 0.85

_CRITICAL_REASON_MARKERS = ("critical warning:",)
_CREDENTIAL_REASON_MARKERS = (
    "otp or verification code disclosure request",
    "sensitive credential disclosure request",
    "sensitive credential request",
    "otp or verification code request",
)


def _high_severity_floor(text_analysis: TextAnalysisResult) -> float | None:
    """Return a minimum final risk floor for critical semantic disclosures."""
    lowered_reasons = [reason.lower() for reason in text_analysis.text_reasons]
    if any(
        marker in reason
        for reason in lowered_reasons
        for marker in _CRITICAL_REASON_MARKERS
    ):
        return max(CRITICAL_WARNING_RISK_FLOOR, text_analysis.text_risk_score)

    if any(
        marker in reason
        for reason in lowered_reasons
        for marker in _CREDENTIAL_REASON_MARKERS
    ):
        return max(CREDENTIAL_DISCLOSURE_RISK_FLOOR, text_analysis.text_risk_score)

    return None


@dataclass(frozen=True)
class FeatureBand:
    """Reference conversational band for heuristic prosodic deviation scoring."""

    low: float
    high: float
    max_margin: float

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError("FeatureBand 'high' must be >= 'low'.")
        if self.max_margin <= 0.0:
            raise ValueError("FeatureBand 'max_margin' must be > 0.")


@dataclass(frozen=True)
class RiskEngineConfig:
    """Configurable weights, thresholds, and heuristic prosodic bands."""

    text_weight: float = DEFAULT_TEXT_WEIGHT
    audio_weight: float = DEFAULT_AUDIO_WEIGHT
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD
    high_threshold: float = DEFAULT_HIGH_THRESHOLD
    audio_reason_threshold: float = DEFAULT_AUDIO_REASON_THRESHOLD

    # Broad conversational reference bands (uncalibrated initial heuristics).
    speech_rate_band: FeatureBand = field(
        default_factory=lambda: FeatureBand(low=100.0, high=170.0, max_margin=70.0)
    )
    pitch_std_band: FeatureBand = field(
        default_factory=lambda: FeatureBand(low=15.0, high=65.0, max_margin=45.0)
    )
    pause_ratio_band: FeatureBand = field(
        default_factory=lambda: FeatureBand(low=0.10, high=0.40, max_margin=0.30)
    )
    rms_mean_band: FeatureBand = field(
        default_factory=lambda: FeatureBand(low=0.015, high=0.12, max_margin=0.10)
    )

    def __post_init__(self) -> None:
        if self.text_weight < 0.0 or self.audio_weight < 0.0:
            raise ValueError("Risk weights must be non-negative.")
        if (self.text_weight + self.audio_weight) <= 0.0:
            raise ValueError("At least one risk weight must be greater than zero.")
        if not (0.0 <= self.medium_threshold < self.high_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= medium_threshold < high_threshold <= 1.0."
            )
        if not (0.0 <= self.audio_reason_threshold <= 1.0):
            raise ValueError("audio_reason_threshold must be within [0.0, 1.0].")


DEFAULT_CONFIG = RiskEngineConfig()


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def _band_deviation_score(value: float, band: FeatureBand) -> float:
    """Compute a linear deviation score in [0.0, 1.0] outside a reference band.

    Returns 0.0 when ``value`` is inside ``[band.low, band.high]`` and rises
    linearly to 1.0 when it departs from the nearest boundary by ``band.max_margin``.
    """
    if value < band.low:
        return _clamp((band.low - value) / band.max_margin)
    if value > band.high:
        return _clamp((value - band.high) / band.max_margin)
    return 0.0


def _deduplicate_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def classify_risk_level(
    score: float, config: RiskEngineConfig = DEFAULT_CONFIG
) -> RiskLevel:
    """Map a normalised risk score in [0.0, 1.0] to LOW, MEDIUM, or HIGH."""
    if score >= config.high_threshold:
        return "HIGH"
    if score >= config.medium_threshold:
        return "MEDIUM"
    return "LOW"


def calculate_prosodic_anomaly(
    audio_features: AudioFeatures | Mapping[str, Any],
    config: RiskEngineConfig = DEFAULT_CONFIG,
) -> tuple[float, list[str]]:
    """Calculate a normalised supporting prosodic anomaly score and explanations.

    This score measures how far observed acoustic characteristics deviate from
    broad conversational reference bands. It is NOT a deception or fraud score.
    Missing/silent indicators (e.g., zero duration or unvoiced pitch) are skipped
    rather than penalised as anomalies.

    Returns:
        Tuple of ``(prosodic_anomaly_score, supporting_reasons)``.
    """
    features = (
        audio_features
        if isinstance(audio_features, AudioFeatures)
        else AudioFeatures.model_validate(audio_features)
    )

    if features.duration_seconds <= 0.0:
        return 0.0, []

    sub_scores: list[float] = []
    reasons: list[str] = []

    # 1. Speaking rate (words per minute) — evaluated only if speech rate is present.
    if features.speech_rate_wpm > 0.0:
        rate_score = _band_deviation_score(
            features.speech_rate_wpm, config.speech_rate_band
        )
        sub_scores.append(rate_score)
        if rate_score >= config.audio_reason_threshold:
            descriptor = (
                "fast"
                if features.speech_rate_wpm > config.speech_rate_band.high
                else "slow"
            )
            reasons.append(
                f"Supporting audio indicator: unusually {descriptor} speaking rate "
                f"({features.speech_rate_wpm:.1f} WPM)"
            )

    # 2. Pitch variation (Hz std) — evaluated only when voiced pitch was detected.
    if features.pitch_mean_hz > 0.0:
        pitch_var_score = _band_deviation_score(
            features.pitch_std_hz, config.pitch_std_band
        )
        sub_scores.append(pitch_var_score)
        if pitch_var_score >= config.audio_reason_threshold:
            descriptor = (
                "elevated"
                if features.pitch_std_hz > config.pitch_std_band.high
                else "very low"
            )
            reasons.append(
                f"Supporting audio indicator: {descriptor} pitch variation "
                f"({features.pitch_std_hz:.1f} Hz std)"
            )

    # 3. Pause ratio — proportion of non-speech frames in [0.0, 1.0].
    # Skip only if the entire recording is completely silent/empty of energy.
    has_signal = (
        features.rms_mean > 0.0
        or features.pitch_mean_hz > 0.0
        or features.speech_rate_wpm > 0.0
    )
    if has_signal:
        pause_score = _band_deviation_score(
            features.pause_ratio, config.pause_ratio_band
        )
        sub_scores.append(pause_score)
        if pause_score >= config.audio_reason_threshold:
            descriptor = (
                "low"
                if features.pause_ratio < config.pause_ratio_band.low
                else "high"
            )
            reasons.append(
                f"Supporting audio indicator: unusually {descriptor} pause ratio "
                f"({features.pause_ratio:.2f})"
            )

    # 4. Mean RMS energy — evaluated only if signal energy is present.
    if features.rms_mean > 0.0:
        rms_score = _band_deviation_score(features.rms_mean, config.rms_mean_band)
        sub_scores.append(rms_score)
        if rms_score >= config.audio_reason_threshold:
            descriptor = (
                "elevated"
                if features.rms_mean > config.rms_mean_band.high
                else "very low"
            )
            reasons.append(
                f"Supporting audio indicator: {descriptor} average audio energy "
                f"(RMS {features.rms_mean:.3f})"
            )

    if not sub_scores:
        return 0.0, []

    anomaly_score = round(_clamp(sum(sub_scores) / len(sub_scores)), 4)
    return anomaly_score, reasons


def calculate_final_risk(
    text_analysis: Mapping[str, Any],
    audio_features: Mapping[str, Any],
    config: RiskEngineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Combine semantic and supporting prosodic evidence into a final risk result.

    Follows the agreed Member 1 integration contract:
        {
            "risk_score": float,   # [0.0, 1.0]
            "risk_level": str,     # "LOW" | "MEDIUM" | "HIGH"
            "reasons": list[str],
        }

    Formula:
        Risk Index = (text_weight * text_risk_score) + (audio_weight * audio_anomaly)
        (weights are normalised internally to sum to 1.0).
    """
    validated_text = TextAnalysisResult.model_validate(text_analysis)
    validated_audio = AudioFeatures.model_validate(audio_features)

    prosodic_anomaly_score, audio_reasons = calculate_prosodic_anomaly(
        validated_audio, config=config
    )

    total_weight = config.text_weight + config.audio_weight
    norm_text_weight = config.text_weight / total_weight
    norm_audio_weight = config.audio_weight / total_weight

    combined_score = (
        norm_text_weight * validated_text.text_risk_score
        + norm_audio_weight * prosodic_anomaly_score
    )

    # Prevent low prosodic anomaly scores from downgrading active sensitive
    # credential requests or critical bank impersonation threats below HIGH.
    severity_floor = _high_severity_floor(validated_text)
    if severity_floor is not None:
        combined_score = max(combined_score, severity_floor, config.high_threshold)

    risk_score = round(_clamp(combined_score), 4)
    risk_level = classify_risk_level(risk_score, config=config)

    reasons = _deduplicate_preserve_order(
        [*validated_text.text_reasons, *audio_reasons]
    )

    output = RiskEngineResult(
        risk_score=risk_score,
        risk_level=risk_level,
        reasons=reasons,
    )
    return output.model_dump()
