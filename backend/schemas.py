"""Pydantic schemas enforcing module integration contracts and API payloads.

These models reflect the team's agreed JSON contracts across:
- Member 1 (Backend & Risk Engine)
- Member 2 (Speech Recognition & NLP)
- Member 3 (Audio Feature Extraction & Frontend)
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
CallerStatus = Literal["TRUSTED", "UNKNOWN", "REPORTED_SPAM"]


class CallerVerificationResult(BaseModel):
    """Stage 1 caller verification payload from the mock prototype directory."""

    phone_number: str = Field(..., min_length=7, description="Normalised caller phone number.")
    caller_name: str = Field(..., min_length=1, description="Registered name or 'Unknown Caller'.")
    verification_status: CallerStatus = Field(
        ...,
        description="TRUSTED, UNKNOWN, or REPORTED_SPAM.",
    )
    spam_reports: int = Field(default=0, ge=0, description="Mock spam report count.")
    status_message: str = Field(..., description="Human-readable verification context.")
    is_mock_database: bool = Field(
        default=True,
        description="Explicit flag indicating prototype mock database (not real Truecaller).",
    )


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"] = "ok"
    service: str = "voice-scam-detection-backend"
    version: str = "0.1.0"


class SpeechSegment(BaseModel):
    """Timestamped segment produced by the transcription module."""

    start: float = Field(..., ge=0.0, description="Segment start time in seconds.")
    end: float = Field(..., ge=0.0, description="Segment end time in seconds.")
    text: str = Field(..., description="Recognised text for this segment.")

    @model_validator(mode="after")
    def validate_time_range(self) -> "SpeechSegment":
        if self.end < self.start:
            raise ValueError("Segment end time must be greater than or equal to start time.")
        return self


class TranscriptionResult(BaseModel):
    """Contract for Member 2: speech_nlp.transcription.transcribe_audio()."""

    language: str = Field(..., min_length=1, description="Detected ISO language code.")
    transcript: str = Field(..., description="Full recognised conversation transcript.")
    segments: list[SpeechSegment] = Field(
        default_factory=list,
        description="List of timestamped speech segments.",
    )


class TextAnalysisResult(BaseModel):
    """Contract for Member 2: speech_nlp.scam_classifier.classify_text()."""

    text_risk_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalised semantic risk score in [0.0, 1.0].",
    )
    text_risk_level: RiskLevel = Field(
        ...,
        description="Categorical risk level based on text analysis alone.",
    )
    text_reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable indicators identified in the transcript.",
    )


class AudioFeatures(BaseModel):
    """Contract for Member 3: audio_analysis.feature_extraction.extract_audio_features()."""

    duration_seconds: float = Field(..., ge=0.0, description="Audio duration in seconds.")
    pitch_mean_hz: float = Field(..., ge=0.0, description="Mean estimated pitch (F0) in Hz.")
    pitch_std_hz: float = Field(..., ge=0.0, description="Standard deviation of pitch in Hz.")
    rms_mean: float = Field(..., ge=0.0, description="Mean RMS energy of the audio signal.")
    pause_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Proportion of non-speech pause frames in [0.0, 1.0].",
    )
    speech_rate_wpm: float = Field(
        ...,
        ge=0.0,
        description="Estimated speaking rate in words per minute.",
    )


class RiskEngineResult(BaseModel):
    """Contract for Member 1: backend.risk_engine.calculate_final_risk()."""

    risk_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Combined weighted risk index in [0.0, 1.0].",
    )
    risk_level: RiskLevel = Field(
        ...,
        description="Overall risk tier derived from configurable thresholds.",
    )
    reasons: list[str] = Field(
        default_factory=list,
        description="Explainable contributing reasons for the assessment.",
    )


class AnalysisResponse(BaseModel):
    """Complete response payload for POST /api/analyze and GET /api/result/{analysis_id}."""

    analysis_id: str = Field(..., min_length=1, description="Unique identifier for the analysis.")
    transcript: str = Field(..., description="Recognised conversation transcript.")
    language: str = Field(..., min_length=1, description="Detected language code.")
    segments: list[SpeechSegment] = Field(
        default_factory=list,
        description="Timestamped speech segments.",
    )
    text_risk_score: float = Field(..., ge=0.0, le=1.0)
    prosodic_anomaly_score: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    reasons: list[str] = Field(default_factory=list)
    audio_features: AudioFeatures
    latency_ms: int = Field(..., ge=0, description="Total processing latency in milliseconds.")
    caller_verification: CallerVerificationResult | None = Field(
        default=None,
        description="Optional Stage 1 caller verification result when a phone number is supplied.",
    )


class AnalysisHistoryItem(BaseModel):
    """Lightweight summary entry returned by GET /api/history (no raw audio or transcript)."""

    analysis_id: str = Field(..., min_length=1)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    text_risk_score: float = Field(..., ge=0.0, le=1.0)
    prosodic_anomaly_score: float = Field(..., ge=0.0, le=1.0)
    language: str = Field(..., min_length=1)
    latency_ms: int = Field(..., ge=0)
    created_at: str = Field(..., min_length=1)
    caller_phone: str | None = None
    caller_status: CallerStatus | None = None


class ErrorResponse(BaseModel):
    """Sanitised error response returned to API clients."""

    detail: str
