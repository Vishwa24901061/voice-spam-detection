"""FastAPI application entry point for the Voice Scam Detection prototype (MVP).

Project Title:
    Polyphonic Anomaly Attribution via Prosodic-Semantic Divergence Heuristics
    for Real-Time Telephonic Threat Vector Interdiction

Implemented Endpoints:
    - GET  /health
    - GET  /api/caller/verify?phone_number=...
    - GET  /api/caller/directory
    - POST /api/analyze (optional form field: phone_number)
    - GET  /api/result/{analysis_id}
    - GET  /api/history
    - GET  / (serves built React frontend from frontend/dist/ when available)

Note:
    This MVP processes uploaded WAV recordings locally. Live mobile phone-call
    interception is out of scope. Teammate modules (speech_nlp and
    audio_analysis) are loaded dynamically according to the agreed integration
    contracts; if they are not yet present, the API returns HTTP 503 rather
    than fabricated predictions.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import importlib
import io
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any
import uuid
import wave

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.caller_verification import get_mock_directory, verify_caller
from backend.risk_engine import calculate_final_risk, calculate_prosodic_anomaly
from backend.schemas import (
    AnalysisHistoryItem,
    AnalysisResponse,
    AudioFeatures,
    CallerVerificationResult,
    ErrorResponse,
    HealthResponse,
    TextAnalysisResult,
    TranscriptionResult,
)

APP_VERSION = "0.1.0"
SERVICE_NAME = "voice-scam-detection-backend"

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

DEFAULT_MAX_UPLOAD_SIZE_MB = 25
UPLOAD_CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "db.sqlite3"
DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"

logger = logging.getLogger(__name__)


class ModuleNotReadyError(RuntimeError):
    """Raised when a teammate's module or dependency is not yet available."""


class ModuleContractError(RuntimeError):
    """Raised when a teammate's module returns data violating the agreed contract."""


def _get_allowed_origins() -> list[str]:
    """Load allowed CORS origins from CORS_ORIGINS env var or use local defaults."""
    env_origins = os.getenv("CORS_ORIGINS", "").strip()
    if not env_origins:
        return DEFAULT_ALLOWED_ORIGINS
    return [origin.strip() for origin in env_origins.split(",") if origin.strip()]


def _get_max_upload_size_bytes() -> int:
    """Return configured maximum upload size in bytes (default 25 MiB)."""
    raw = os.getenv("MAX_UPLOAD_SIZE_MB", str(DEFAULT_MAX_UPLOAD_SIZE_MB)).strip()
    try:
        megabytes = int(raw)
        if megabytes <= 0:
            raise ValueError
    except ValueError:
        megabytes = DEFAULT_MAX_UPLOAD_SIZE_MB
    return megabytes * 1024 * 1024


def _get_db_path(app: FastAPI) -> Path:
    configured = getattr(app.state, "db_path", None)
    if configured is not None:
        return Path(configured)
    env_db = os.getenv("ANALYSIS_DB_PATH", "").strip()
    return Path(env_db) if env_db else DEFAULT_DB_PATH


def init_db(db_path: Path) -> None:
    """Ensure the SQLite analysis history table exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(db_path: Path, result: AnalysisResponse) -> None:
    """Persist an AnalysisResponse in SQLite without storing raw audio."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (analysis_id, result_json, created_at)
            VALUES (?, ?, ?)
            """,
            (result.analysis_id, result.model_dump_json(), created_at),
        )
        conn.commit()


def get_analysis(db_path: Path, analysis_id: str) -> AnalysisResponse | None:
    """Retrieve a previously stored AnalysisResponse by ID, or None."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT result_json FROM analyses WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    if row is None:
        return None
    return AnalysisResponse.model_validate(json.loads(row[0]))


def list_analyses(db_path: Path, limit: int = 20) -> list[AnalysisHistoryItem]:
    """Return lightweight metadata summaries for the most recent stored analyses."""
    init_db(db_path)
    safe_limit = max(1, min(100, int(limit)))
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT result_json, created_at
            FROM analyses
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    items: list[AnalysisHistoryItem] = []
    for result_json, created_at in rows:
        parsed = json.loads(result_json)
        caller_info = parsed.get("caller_verification")
        items.append(
            AnalysisHistoryItem(
                analysis_id=parsed["analysis_id"],
                risk_score=parsed["risk_score"],
                risk_level=parsed["risk_level"],
                text_risk_score=parsed["text_risk_score"],
                prosodic_anomaly_score=parsed["prosodic_anomaly_score"],
                language=parsed["language"],
                latency_ms=parsed["latency_ms"],
                created_at=created_at,
                caller_phone=caller_info.get("phone_number") if isinstance(caller_info, dict) else None,
                caller_status=caller_info.get("verification_status") if isinstance(caller_info, dict) else None,
            )
        )
    return items


def validate_wav_bytes(data: bytes, filename: str | None) -> None:
    """Validate uploaded filename extension, non-emptiness, and WAV integrity."""
    if not filename or not filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only WAV (.wav) audio files are supported.",
        )

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid WAV file header.",
        )

    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            if channels <= 0 or sample_rate <= 0 or frame_count <= 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded WAV file contains no playable audio frames.",
                )
    except HTTPException:
        raise
    except (wave.Error, EOFError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded WAV file is corrupted or unreadable.",
        ) from exc


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding max_bytes."""
    buffer = bytearray()
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds the maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
            )
    return bytes(buffer)


def _load_module_function(
    module_path: str, function_name: str, component_label: str
) -> Callable[..., Any]:
    """Dynamically load a teammate's integration function without hard imports."""
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == module_path or module_path.startswith(f"{missing}."):
            raise ModuleNotReadyError(
                f"{component_label} ({module_path}) is not yet integrated."
            ) from exc
        raise ModuleNotReadyError(
            f"A required dependency for {component_label} is not installed."
        ) from exc

    func = getattr(module, function_name, None)
    if not callable(func):
        raise ModuleNotReadyError(
            f"{component_label} does not expose callable '{function_name}'."
        )
    return func


def _run_analysis_pipeline(
    audio_path: str,
    caller_verification: CallerVerificationResult | None = None,
) -> AnalysisResponse:
    """Execute transcription, NLP classification, audio extraction, and risk fusion."""
    start_time = time.perf_counter()

    # Load teammate modules adhering to the agreed integration contracts.
    transcribe_audio = _load_module_function(
        "speech_nlp.transcription",
        "transcribe_audio",
        "Speech transcription module",
    )
    classify_text = _load_module_function(
        "speech_nlp.scam_classifier",
        "classify_text",
        "Text classification module",
    )
    extract_audio_features = _load_module_function(
        "audio_analysis.feature_extraction",
        "extract_audio_features",
        "Audio feature extraction module",
    )

    raw_transcription = transcribe_audio(audio_path)
    try:
        transcription = TranscriptionResult.model_validate(raw_transcription)
    except ValidationError as exc:
        logger.error("Transcription module violated contract: %s", exc)
        raise ModuleContractError(
            "Speech transcription module returned an invalid response structure."
        ) from exc

    raw_text_analysis = classify_text(transcription.transcript)
    try:
        text_analysis = TextAnalysisResult.model_validate(raw_text_analysis)
    except ValidationError as exc:
        logger.error("Text classification module violated contract: %s", exc)
        raise ModuleContractError(
            "Text classification module returned an invalid response structure."
        ) from exc

    raw_audio_features = extract_audio_features(audio_path, transcription.transcript)
    try:
        audio_features = AudioFeatures.model_validate(raw_audio_features)
    except ValidationError as exc:
        logger.error("Audio feature module violated contract: %s", exc)
        raise ModuleContractError(
            "Audio feature extraction module returned an invalid response structure."
        ) from exc

    prosodic_anomaly_score, _ = calculate_prosodic_anomaly(audio_features)
    final_risk = calculate_final_risk(
        text_analysis.model_dump(),
        audio_features.model_dump(),
        caller_verification=caller_verification,
    )

    latency_ms = max(0, int((time.perf_counter() - start_time) * 1000))

    return AnalysisResponse(
        analysis_id=uuid.uuid4().hex,
        transcript=transcription.transcript,
        language=transcription.language,
        segments=transcription.segments,
        text_risk_score=text_analysis.text_risk_score,
        prosodic_anomaly_score=prosodic_anomaly_score,
        risk_score=final_risk["risk_score"],
        risk_level=final_risk["risk_level"],
        reasons=final_risk["reasons"],
        audio_features=audio_features,
        latency_ms=latency_ms,
        caller_verification=caller_verification,
    )


def _process_and_cleanup(
    audio_bytes: bytes,
    db_path: Path,
    caller_verification: CallerVerificationResult | None = None,
) -> AnalysisResponse:
    """Write validated audio to a temp file, run analysis, store result, and clean up."""
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        result = _run_analysis_pipeline(temp_path, caller_verification=caller_verification)
        save_analysis(db_path, result)
        return result
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Failed to remove temporary audio file.")


def create_app(
    db_path: Path | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        init_db(_get_db_path(application))
        yield

    application = FastAPI(
        title="Voice Scam Detection API",
        description=(
            "Prototype backend for analysing uploaded WAV recordings using "
            "semantic transcript classification and supporting prosodic audio features."
        ),
        version=APP_VERSION,
        lifespan=lifespan,
        responses={500: {"model": ErrorResponse}},
    )
    application.state.db_path = db_path

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Log internally for debugging without returning stack traces or file paths.
        logger.exception(
            "Unhandled error while processing %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Health check",
    )
    async def health_check() -> HealthResponse:
        """Return service readiness metadata."""
        return HealthResponse(
            status="ok",
            service=SERVICE_NAME,
            version=APP_VERSION,
        )

    @application.get(
        "/api/caller/verify",
        response_model=CallerVerificationResult,
        tags=["Caller Verification"],
        summary="Verify an incoming caller phone number (Stage 1 mock database)",
        responses={400: {"model": ErrorResponse}},
    )
    async def verify_incoming_caller(
        phone_number: str = Query(..., description="Incoming caller phone number."),
    ) -> CallerVerificationResult:
        """Look up a phone number in the mock prototype caller directory."""
        try:
            record = verify_caller(phone_number)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return CallerVerificationResult.model_validate(record)

    @application.get(
        "/api/caller/directory",
        response_model=list[CallerVerificationResult],
        tags=["Caller Verification"],
        summary="List mock caller verification entries for prototype testing",
    )
    async def list_mock_caller_directory() -> list[CallerVerificationResult]:
        """Return seeded mock caller entries (NOT real Truecaller data)."""
        return [
            CallerVerificationResult.model_validate(entry)
            for entry in get_mock_directory()
        ]

    @application.post(
        "/api/analyze",
        response_model=AnalysisResponse,
        tags=["Analysis"],
        summary="Analyse an uploaded WAV recording with optional Stage 1 caller verification",
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def analyze_audio(
        request: Request,
        file: UploadFile = File(..., description="WAV audio recording to analyse."),
        phone_number: str = Form(
            default="",
            description="Optional incoming caller phone number for Stage 1 verification.",
        ),
    ) -> AnalysisResponse:
        """Validate caller number (optional) and WAV upload, run both stages, and save."""
        caller_verification: CallerVerificationResult | None = None
        if phone_number and phone_number.strip():
            try:
                caller_verification = CallerVerificationResult.model_validate(
                    verify_caller(phone_number)
                )
            except ValueError as exc:
                await file.close()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

        max_bytes = _get_max_upload_size_bytes()
        try:
            audio_bytes = await _read_upload_with_limit(file, max_bytes)
        finally:
            await file.close()

        validate_wav_bytes(audio_bytes, file.filename)

        try:
            result = await run_in_threadpool(
                _process_and_cleanup,
                audio_bytes,
                _get_db_path(request.app),
                caller_verification,
            )
        except ModuleNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except ModuleContractError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        return result

    @application.get(
        "/api/result/{analysis_id}",
        response_model=AnalysisResponse,
        tags=["Analysis"],
        summary="Retrieve a stored analysis result by ID",
        responses={404: {"model": ErrorResponse}},
    )
    async def get_analysis_result(
        request: Request,
        analysis_id: str,
    ) -> AnalysisResponse:
        """Return a previously stored analysis result from SQLite."""
        result = await run_in_threadpool(
            get_analysis,
            _get_db_path(request.app),
            analysis_id,
        )
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis result not found.",
            )
        return result

    @application.get(
        "/api/history",
        response_model=list[AnalysisHistoryItem],
        tags=["Analysis"],
        summary="List recent analysis summaries",
    )
    async def get_analysis_history(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[AnalysisHistoryItem]:
        """Return lightweight metadata for recent stored analyses (newest first)."""
        return await run_in_threadpool(
            list_analyses,
            _get_db_path(request.app),
            limit,
        )

    # Serve the built React frontend (frontend/dist/) on the same origin when present.
    dist_dir = (
        Path(frontend_dist_dir)
        if frontend_dist_dir is not None
        else DEFAULT_FRONTEND_DIST_DIR
    ).resolve()
    index_file = dist_dir / "index.html"

    if index_file.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/", include_in_schema=False)
        async def serve_frontend_root() -> FileResponse:
            return FileResponse(index_file)

        @application.get("/{full_path:path}", include_in_schema=False)
        async def serve_frontend_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="API endpoint not found.",
                )
            candidate = (dist_dir / full_path).resolve()
            if (
                candidate.is_file()
                and candidate.is_relative_to(dist_dir)
            ):
                return FileResponse(candidate)
            return FileResponse(index_file)

    return application


app = create_app()
