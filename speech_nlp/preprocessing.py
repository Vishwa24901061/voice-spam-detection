"""Text preprocessing and explainable semantic indicator helpers."""

import re

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_SENSITIVE_DIGITS_PATTERN = re.compile(r"\b\d{4,}\b")

# Simple negation prefixes used to avoid flagging security reminders such as
# "we will never ask for your OTP" or "do not share your password".
_NEGATION_SECURITY_PATTERN = re.compile(
    r"\b(?:never|do not|don't)\s+(?:\w+\s+){0,3}(?:ask|share|give|reveal|disclose|send)\b",
    re.IGNORECASE,
)

# Explainable semantic indicator patterns mapped to human-readable labels.
_INDICATOR_RULES: list[tuple[str, re.Pattern[str], bool]] = [
    (
        "OTP or verification code request",
        re.compile(
            r"\b(?:otp|one[\s-]time\s+password|verification\s+code|security\s+code|authentication\s+code|confirmation\s+code|sms\s+code|six\s+digit|four\s+digit)\b",
            re.IGNORECASE,
        ),
        True,  # respect security-reminder negation
    ),
    (
        "Sensitive credential request",
        re.compile(
            r"\b(?:password|cvv|pin\b|mpin|atm\s+pin|card\s+number|expiry\s+date|login\s+id|net\s+banking\s+credentials|username)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "Suspicious payment or transfer instruction",
        re.compile(
            r"\b(?:gift\s+card|prepaid\s+voucher|wire\s+transfer|cryptocurrency|crypto|wallet\s+address|safe\s+holding\s+account|advance\s+fee|collect\s+request|upi\s+payment\s+link|imps\s+payment|processing\s+charge|security\s+deposit)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "Possible authority or support impersonation",
        re.compile(
            r"\b(?:fraud\s+department|cyber\s+crime|arrest\s+warrant|revenue\s+department|central\s+bank|compliance\s+division|windows\s+security|technical\s+support|customs\s+narcotics|credit\s+bureau|legal\s+recovery|electricity\s+board|insurance\s+regulator)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "Urgent pressure or threat language",
        re.compile(
            r"\b(?:account\s+(?:will\s+be\s+)?(?:blocked|frozen|suspended|blacklisted)|permanently\s+suspended|final\s+warning|legal\s+action|court\s+summons|disconnection|do\s+not\s+hang\s+up|within\s+(?:five|ten|fifteen|thirty|sixty)\s+(?:seconds|minutes)|in\s+(?:two|five|ten|fifteen)\s+(?:minutes|hours)|immediately|right\s+now|right\s+away)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "Social-engineering or remote-access pattern",
        re.compile(
            r"\b(?:anydesk|teamviewer|quicksupport|screen\s+shar(?:e|ing)|remote\s+support|apk\s+file|call\s+forwarding|do\s+not\s+inform|do\s+not\s+contact\s+your\s+branch|stay\s+silent|confidential|never\s+share\s+this\s+conversation|doubles\s+your\s+money|first\s+prize|lottery\s+award|emergency\s+bail)\b",
            re.IGNORECASE,
        ),
        False,
    ),
]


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


def detect_semantic_indicators(text: str) -> list[str]:
    """Identify explainable suspicious semantic indicators in a transcript.

    Skips credential/OTP rules when the text clearly contains a security-warning
    negation (e.g., "we will never ask for your OTP").
    """
    if not text or not text.strip():
        return []

    is_security_reminder = bool(_NEGATION_SECURITY_PATTERN.search(text))
    reasons: list[str] = []

    for label, pattern, respect_negation in _INDICATOR_RULES:
        if respect_negation and is_security_reminder:
            continue
        if pattern.search(text):
            reasons.append(label)

    return reasons
