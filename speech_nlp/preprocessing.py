"""Text preprocessing and context-aware semantic indicator helpers."""

import re
from typing import Any

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_SENSITIVE_DIGITS_PATTERN = re.compile(r"\b\d{4,}\b")

# Split transcripts into clauses so mixed messages (e.g., a protective reminder
# followed by an actual OTP request) are analysed accurately.
_CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?:[.!?;:\n]+|\b(?:but|however|instead|now\s+please)\b)",
    re.IGNORECASE,
)

# Sensitive credentials that trigger HIGH risk when paired with a disclosure request.
_SENSITIVE_CREDENTIAL_PATTERN = re.compile(
    r"\b(?:"
    r"otp|one[\s-]time\s+password|verification\s+code|security\s+code|"
    r"authentication\s+code|confirmation\s+code|sms\s+code|"
    r"(?:six|four|\d)[\s-]digit\s+(?:otp|code|pin)|"
    r"upi\s+pin|atm\s+pin|mpin|pin\s+number|\bpin\b|"
    r"cvv|cvc|card\s+number|expiry\s+date|"
    r"(?:online|net|mobile)?\s*banking\s+(?:password|credentials|login)|"
    r"transaction\s+password|account\s+password|passwords?"
    r")\b",
    re.IGNORECASE,
)

# Protective / educational warning phrasing ("never share your OTP",
# "we will never ask for your password", "avoid giving your CVV").
_PROTECTIVE_WARNING_PATTERN = re.compile(
    r"\b(?:"
    r"never\s+(?:\w+\s+){0,3}(?:ask|share|give|reveal|disclose|send|tell|read|enter|provide)|"
    r"(?:do\s+not|don't|dont|should\s+not|shouldn't|must\s+not|avoid)\s+(?:\w+\s+){0,3}(?:share|give|reveal|disclose|send|tell|read|forward|provide|disclosing|sharing)|"
    r"(?:no\s+one|nobody|no\s+bank(?:\s+employee|\s+official)?)\s+(?:will\s+)?(?:ever\s+)?(?:ask|call\s+to\s+ask|request)"
    r")\b",
    re.IGNORECASE,
)

# Action verbs / request frames indicating the caller wants the listener to
# disclose sensitive information.
_DISCLOSURE_REQUEST_PATTERN = re.compile(
    r"\b(?:"
    r"share|tell(?:\s+me|\s+us)?|give(?:\s+me|\s+us)?|read(?:\s+back|\s+out|\s+aloud|\s+me)?|"
    r"provide|confirm|send(?:\s+me|\s+us)?|forward|enter|submit|type|dictate|"
    r"reveal|disclose|verify\s+(?:by|with)|need(?:\s+your|\s+you\s+to)|"
    r"asking\s+for|ask\s+for|reply\s+with|pass\s+(?:me|us)|repeat|state"
    r")\b",
    re.IGNORECASE,
)

# Self-identification cues matching bank / financial authority impersonation.
_BANK_IMPERSONATION_PATTERN = re.compile(
    r"\b(?:"
    r"(?:calling|speaking|call)\s+(?:from|on\s+behalf\s+of)\s+(?:the\s+|your\s+)?(?:bank|fraud\s+department|card\s+department|verification\s+team|security\s+(?:team|desk|department)|rbi|central\s+bank|compliance|customer\s+(?:care|support))|"
    r"(?:this\s+is|i\s+am|we\s+are)\s+(?:from\s+|with\s+|representing\s+)?(?:the\s+|your\s+)?(?:bank|fraud\s+department|bank\s+official|bank\s+manager|bank\s+headquarters|bank\s+security|central\s+bank|rbi|compliance\s+division|card\s+verification|credit\s+bureau|legal\s+recovery)|"
    r"fraud\s+department|bank\s+headquarters|central\s+bank\s+compliance|bank\s+verification\s+team"
    r")\b",
    re.IGNORECASE,
)

# Urgent financial / account-suspension threat language.
_URGENT_FINANCIAL_THREAT_PATTERN = re.compile(
    r"\b(?:"
    r"(?:account|card|wallet|profile|sim\s+card)\s+(?:will\s+be\s+|has\s+been\s+|is\s+being\s+)?(?:blocked|frozen|suspended|deactivated|blacklisted|compromised|flagged|closed)|"
    r"permanently\s+suspended|unauthorized\s+(?:login|transaction|debit|transfer|charge)|"
    r"pending\s+(?:debit|fraud|hacker\s+transfer|transaction)|"
    r"money\s+laundering|arrest\s+warrant|legal\s+action|court\s+summons|final\s+warning|"
    r"(?:lose|deduct|debit|freeze)\s+(?:all\s+|your\s+)?(?:funds|money|balance|amount|account)|"
    r"(?:transfer|send|pay|move)\s+(?:\w+\s+){0,4}(?:immediately|right\s+now|right\s+away|today|urgently|within\s+(?:five|ten|fifteen|thirty|sixty|\d+)\s+(?:seconds|minutes|hours))"
    r")\b",
    re.IGNORECASE,
)

# Other suspicious non-credential semantic indicator rules.
_OTHER_INDICATOR_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Suspicious payment or transfer instruction",
        re.compile(
            r"\b(?:gift\s+card|prepaid\s+voucher|wire\s+transfer|cryptocurrency|crypto|wallet\s+address|safe\s+holding\s+account|advance\s+fee|collect\s+request|upi\s+payment\s+link|imps\s+payment|processing\s+charge|security\s+deposit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Possible authority or support impersonation",
        re.compile(
            r"\b(?:fraud\s+department|cyber\s+crime|arrest\s+warrant|revenue\s+department|central\s+bank|compliance\s+division|windows\s+security|technical\s+support|customs\s+narcotics|credit\s+bureau|legal\s+recovery|electricity\s+board|insurance\s+regulator)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Urgent pressure or threat language",
        re.compile(
            r"\b(?:account\s+(?:will\s+be\s+)?(?:blocked|frozen|suspended|blacklisted)|permanently\s+suspended|final\s+warning|legal\s+action|court\s+summons|disconnection|do\s+not\s+hang\s+up|within\s+(?:five|ten|fifteen|thirty|sixty|\d+)\s+(?:seconds|minutes)|in\s+(?:two|five|ten|fifteen|\d+)\s+(?:minutes|hours)|immediately|right\s+now|right\s+away)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Social-engineering or remote-access pattern",
        re.compile(
            r"\b(?:anydesk|teamviewer|quicksupport|screen\s+shar(?:e|ing)|remote\s+support|apk\s+file|call\s+forwarding|do\s+not\s+inform|do\s+not\s+contact\s+your\s+branch|stay\s+silent|confidential|never\s+share\s+this\s+conversation|doubles\s+your\s+money|first\s+prize|lottery\s+award|emergency\s+bail)\b",
            re.IGNORECASE,
        ),
    ),
]

CRITICAL_WARNING_REASON = (
    "CRITICAL WARNING: Bank impersonation combined with sensitive credential "
    "request or urgent financial threat"
)
CREDENTIAL_DISCLOSURE_REASON = (
    "Sensitive credential disclosure request (OTP/UPI PIN/ATM PIN/CVV/password)"
)
OTP_DISCLOSURE_REASON = "OTP or verification code disclosure request"


def clean_text(text: str) -> str:
    """Normalise transcript text for TF-IDF vectorisation."""
    if not text:
        return ""
    lowered = text.lower()
    without_urls = _URL_PATTERN.sub(" url ", lowered)
    without_punct = _PUNCTUATION_PATTERN.sub(" ", without_urls)
    return _WHITESPACE_PATTERN.sub(" ", without_punct).strip()


def redact_sensitive_digits(text: str) -> str:
    """Mask 4+ digit numeric sequences to avoid logging OTPs or card numbers."""
    if not text:
        return ""
    return _SENSITIVE_DIGITS_PATTERN.sub("[REDACTED]", text)


def analyze_sensitive_context(text: str) -> dict[str, Any]:
    """Analyse transcript clauses to distinguish disclosure requests from warnings.

    Handles mixed conversations cleanly: a protective reminder in sentence 1
    does NOT suppress an active credential disclosure request in sentence 2.
    """
    if not text or not text.strip():
        return {
            "has_disclosure_request": False,
            "has_otp_request": False,
            "has_protective_warning": False,
            "is_protective_warning_only": False,
            "has_bank_impersonation": False,
            "has_urgent_financial_threat": False,
            "is_critical_warning": False,
            "reasons": [],
        }

    clauses = [c.strip() for c in _CLAUSE_SPLIT_PATTERN.split(text) if c.strip()]

    has_otp_request = False
    has_other_credential_request = False
    has_protective_warning = False

    for clause in clauses:
        mentions_credential = bool(_SENSITIVE_CREDENTIAL_PATTERN.search(clause))
        is_warning = bool(_PROTECTIVE_WARNING_PATTERN.search(clause))
        is_request = bool(_DISCLOSURE_REQUEST_PATTERN.search(clause))

        if is_warning and mentions_credential:
            has_protective_warning = True
            # Do not count a warning clause itself as a disclosure request.
            continue

        if mentions_credential and is_request:
            if re.search(
                r"\b(?:otp|one[\s-]time\s+password|verification\s+code|security\s+code|authentication\s+code|confirmation\s+code|sms\s+code|(?:six|four|\d)[\s-]digit\s+(?:otp|code))\b",
                clause,
                re.IGNORECASE,
            ):
                has_otp_request = True
            if re.search(
                r"\b(?:upi\s+pin|atm\s+pin|mpin|pin\s+number|\bpin\b|cvv|cvc|card\s+number|expiry\s+date|(?:online|net|mobile)?\s*banking\s+(?:password|credentials|login)|transaction\s+password|account\s+password|passwords?)\b",
                clause,
                re.IGNORECASE,
            ):
                has_other_credential_request = True

    has_disclosure_request = has_otp_request or has_other_credential_request
    has_bank_impersonation = bool(_BANK_IMPERSONATION_PATTERN.search(text))
    has_urgent_financial_threat = bool(_URGENT_FINANCIAL_THREAT_PATTERN.search(text))

    # Critical warning requires bank impersonation paired with either an active
    # credential request or an urgent financial threat.
    is_critical_warning = has_bank_impersonation and (
        has_disclosure_request or has_urgent_financial_threat
    )

    reasons: list[str] = []
    if is_critical_warning:
        reasons.append(CRITICAL_WARNING_REASON)
    if has_otp_request:
        reasons.append(OTP_DISCLOSURE_REASON)
    if has_other_credential_request:
        reasons.append(CREDENTIAL_DISCLOSURE_REASON)

    # Check remaining non-credential indicator rules (skipping generic impersonation/
    # urgency rules ONLY if the transcript is purely a protective security reminder).
    other_reasons: list[str] = []
    for label, pattern in _OTHER_INDICATOR_RULES:
        if pattern.search(text):
            other_reasons.append(label)

    is_protective_warning_only = (
        has_protective_warning
        and not has_disclosure_request
        and not has_urgent_financial_threat
        and not is_critical_warning
        and not other_reasons
    )

    if not is_protective_warning_only:
        reasons.extend(other_reasons)

    # Preserve order while deduplicating.
    deduped = list(dict.fromkeys(reasons))

    return {
        "has_disclosure_request": has_disclosure_request,
        "has_otp_request": has_otp_request,
        "has_protective_warning": has_protective_warning,
        "is_protective_warning_only": is_protective_warning_only,
        "has_bank_impersonation": has_bank_impersonation,
        "has_urgent_financial_threat": has_urgent_financial_threat,
        "is_critical_warning": is_critical_warning,
        "reasons": deduped,
    }


def detect_semantic_indicators(text: str) -> list[str]:
    """Identify explainable suspicious semantic indicators in a transcript.

    Wrapper over ``analyze_sensitive_context`` preserved for backward compatibility.
    """
    return analyze_sensitive_context(text)["reasons"]
