"""Mock caller verification directory for Stage 1 prototype testing.

IMPORTANT:
    This module uses a hard-coded MOCK database for academic demonstration.
    It does NOT integrate with Truecaller or any external telecom/spam API.
"""

import re
from typing import Any

from backend.schemas import CallerVerificationResult

# Clearly marked prototype test directory (no real individuals or real Truecaller data).
MOCK_CALLER_DIRECTORY: dict[str, dict[str, Any]] = {
    "+919876500001": {
        "caller_name": "Mom (Mock Personal Contact)",
        "verification_status": "TRUSTED",
        "spam_reports": 0,
        "status_message": (
            "Verified trusted contact in mock directory. Caller ID can still be spoofed, "
            "so Stage 2 voice and conversation analysis is still performed."
        ),
    },
    "+919876500002": {
        "caller_name": "Project Supervisor (Mock Contact)",
        "verification_status": "TRUSTED",
        "spam_reports": 0,
        "status_message": (
            "Verified trusted contact in mock directory. Caller ID can still be spoofed, "
            "so Stage 2 voice and conversation analysis is still performed."
        ),
    },
    "+911800123456": {
        "caller_name": "Demo Bank Official Helpline (Mock)",
        "verification_status": "TRUSTED",
        "spam_reports": 0,
        "status_message": (
            "Registered bank helpline in mock directory. Genuine banks never ask for "
            "OTPs, PINs, CVVs, or passwords; Stage 2 analysis remains active."
        ),
    },
    "+919999900001": {
        "caller_name": "Suspected KYC Fraud Caller (Mock)",
        "verification_status": "REPORTED_SPAM",
        "spam_reports": 47,
        "status_message": (
            "Reported spam number in mock directory (47 mock reports). High-risk warning "
            "raised; Stage 2 conversation analysis provides supporting evidence."
        ),
    },
    "+919999900002": {
        "caller_name": "Reported Fake Bank Support (Mock)",
        "verification_status": "REPORTED_SPAM",
        "spam_reports": 32,
        "status_message": (
            "Reported spam number in mock directory (32 mock reports). High-risk warning "
            "raised; Stage 2 conversation analysis provides supporting evidence."
        ),
    },
    "+15550199999": {
        "caller_name": "Reported Tech Support Scam (Mock)",
        "verification_status": "REPORTED_SPAM",
        "spam_reports": 61,
        "status_message": (
            "Reported spam number in mock directory (61 mock reports). High-risk warning "
            "raised; Stage 2 conversation analysis provides supporting evidence."
        ),
    },
}

_STRIP_PATTERN = re.compile(r"[\s\-().]+")
_VALID_PHONE_PATTERN = re.compile(r"^\+?\d{7,15}$")


def normalize_phone_number(raw_number: str) -> str:
    """Strip common formatting characters and validate basic phone syntax."""
    cleaned = _STRIP_PATTERN.sub("", (raw_number or "").strip())
    if not cleaned:
        raise ValueError("Phone number must not be empty.")
    if not _VALID_PHONE_PATTERN.match(cleaned):
        raise ValueError(
            "Invalid phone number format. Enter 7 to 15 digits (optional leading '+')."
        )
    return cleaned


def _lookup_key(normalized: str) -> str | None:
    if normalized in MOCK_CALLER_DIRECTORY:
        return normalized
    # Support matching 10-digit local Indian numbers against +91 mock entries.
    if not normalized.startswith("+") and len(normalized) == 10:
        with_cc = f"+91{normalized}"
        if with_cc in MOCK_CALLER_DIRECTORY:
            return with_cc
    # Support matching raw digits against + prefixed keys.
    if not normalized.startswith("+") and f"+{normalized}" in MOCK_CALLER_DIRECTORY:
        return f"+{normalized}"
    return None


def verify_caller(phone_number: str) -> dict[str, Any]:
    """Verify an incoming caller number against the mock prototype directory."""
    normalized = normalize_phone_number(phone_number)
    matched_key = _lookup_key(normalized)

    if matched_key is not None:
        record = MOCK_CALLER_DIRECTORY[matched_key]
        result = CallerVerificationResult(
            phone_number=matched_key,
            caller_name=record["caller_name"],
            verification_status=record["verification_status"],
            spam_reports=record["spam_reports"],
            status_message=record["status_message"],
            is_mock_database=True,
        )
        return result.model_dump()

    unknown = CallerVerificationResult(
        phone_number=normalized,
        caller_name="Unknown Caller",
        verification_status="UNKNOWN",
        spam_reports=0,
        status_message=(
            "Number not found in mock verification directory. Treated as unverified — "
            "not assumed fake automatically; proceeding to Stage 2 voice analysis."
        ),
        is_mock_database=True,
    )
    return unknown.model_dump()


def get_mock_directory() -> list[dict[str, Any]]:
    """Return all mock caller directory entries for prototype demo UI."""
    return [
        CallerVerificationResult(
            phone_number=phone,
            caller_name=info["caller_name"],
            verification_status=info["verification_status"],
            spam_reports=info["spam_reports"],
            status_message=info["status_message"],
            is_mock_database=True,
        ).model_dump()
        for phone, info in MOCK_CALLER_DIRECTORY.items()
    ]
