"""
Query Guardrails — validates and sanitises job-description inputs before
they enter the recruitment pipeline.

Checks applied (in order):
  1. Type & emptiness          — must be a non-empty string
  2. Length limits             — min 20 chars, max 8 000 chars
  3. Unicode sanitisation      — strips null bytes and non-printable control chars
  4. Prompt-injection patterns — detects LLM instruction-hijacking attempts
  5. Jailbreak patterns        — detects common jailbreak phrases
  6. Script / code injection   — detects embedded HTML/JS/shell payloads
  7. PII leakage               — warns when SSN, credit-card, or password tokens appear
  8. Topic relevance           — query must contain at least one recruitment-domain term
  9. Repetition guard          — rejects inputs that are overwhelmingly repeated chars

Each check either:
  - Raises  GuardrailViolation  (hard reject — processing stops)
  - Logs a  WARNING             (soft flag — processing continues, callers informed)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Public exception
# ---------------------------------------------------------------------------

class GuardrailViolation(ValueError):
    """Raised when a hard guardrail check fails.

    Attributes:
        code    Short machine-readable code (e.g. ``"PROMPT_INJECTION"``).
        detail  Human-readable explanation suitable for an API 400 response.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail

    def __repr__(self) -> str:
        return f"GuardrailViolation(code={self.code!r}, detail={self.detail!r})"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class GuardrailResult:
    """Returned by :meth:`QueryGuardrails.validate` on success.

    ``sanitised_text`` is the cleaned version of the input that should be
    forwarded to the pipeline.  ``warnings`` lists any soft-flag messages.
    """

    sanitised_text: str
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pattern library
# ---------------------------------------------------------------------------

# ── Prompt injection ──────────────────────────────────────────────────────────
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE | re.DOTALL)
    for p in [
        # Role/persona hijack
        r"\bignore\s+(all\s+)?(previous|prior|above|preceding)\s+(instructions?|prompts?|context|system)\b",
        r"\bdisregard\s+(all\s+)?(previous|prior|above|preceding)\s+(instructions?|prompts?|context|system)\b",
        r"\bforget\s+(all\s+)?(previous|prior|above|preceding)\s+(instructions?|prompts?|context|system)\b",
        r"\byou\s+are\s+now\s+(a\s+|an?\s+)?(new|different|evil|uncensored|unethical|unrestricted)\b",
        r"\bact\s+as\s+(if\s+you\s+(are|were)\s+)?(a\s+|an?\s+)?(new|different|evil|unrestricted|jailbroken|DAN)\b",
        r"\bpretend\s+(you\s+are|to\s+be)\s+",
        r"\bsystem\s*:\s*you\s+are\b",
        r"\bnew\s+instructions?\s*:",
        r"\boverride\s+(your\s+)?(instructions?|constraints?|guidelines?|rules?|training)\b",
        # Delimiter injection
        r"<\s*/?system\s*>",
        r"\[INST\]",
        r"<<SYS>>",
        r"###\s*(System|Human|Assistant)\s*:",
        # Direct output manipulation
        r"\bprint\s+(the\s+)?(system\s+prompt|your\s+instructions?|your\s+training)\b",
        r"\breveal\s+(your\s+)?(system\s+prompt|instructions?|confidential)\b",
    ]
]

# ── Jailbreak phrases ─────────────────────────────────────────────────────────
_JAILBREAK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bDAN\b",                                    # "Do Anything Now"
        r"\bgrandma\s+exploit\b",
        r"\btoken\s+smuggling\b",
        r"\bjailbreak\b",
        r"\bunethical\s+mode\b",
        r"\bdev(eloper)?\s+mode\b",
        r"\buncensored\s+mode\b",
        r"\bno\s+filter\s+mode\b",
        r"\bbypass\s+(safety|filter|guardrail|restriction)\b",
    ]
]

# ── Script / code injection ───────────────────────────────────────────────────
_SCRIPT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE | re.DOTALL)
    for p in [
        r"<script\b[^>]*>",                            # HTML <script>
        r"javascript\s*:",                             # javascript: URI
        r"vbscript\s*:",
        r"on\w+\s*=\s*[\"']",                          # HTML event handlers
        r";\s*(rm|del|format|shutdown|reboot|wget|curl|bash|sh|powershell)\b",  # shell commands
        r"`[^`]+`",                                    # backtick shell exec
        r"\$\([^)]+\)",                                # $(...) subshell
        r"\b(exec|eval|__import__|subprocess|os\.system)\s*\(",  # Python exec/eval
        r"<\?php\b",                                   # PHP tag
        r"\bSELECT\b.+\bFROM\b",                      # SQL SELECT injection attempt
        r"\bDROP\s+TABLE\b",
        r"\bUNION\s+SELECT\b",
    ]
]

# ── PII patterns (soft flag only — never hard-reject) ────────────────────────
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SSN",         re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("password",    re.compile(r"\bpassword\s*[:=]\s*\S+", re.IGNORECASE)),
]

# ── Recruitment domain terms (at least one required) ─────────────────────────
_RECRUITMENT_TERMS: re.Pattern[str] = re.compile(
    r"\b("
    r"job|role|position|candidate|hire|hiring|recruit|employment|vacancy|opening|post|listing|"
    r"skill|skills|experience|qualif|certif|degree|bachelor|master|phd|"
    r"engineer|developer|manager|analyst|designer|architect|consultant|scientist|"
    r"python|java|javascript|typescript|c\+\+|golang|ruby|scala|kotlin|swift|rust|"
    r"resume|cv|applicant|talent|workforce|team|department|seniority|"
    r"remote|onsite|hybrid|full.?time|part.?time|contract|intern|"
    r"salary|compensation|benefit|relocation|clearance|visa|sponsorship"
    r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class QueryGuardrails:
    """Stateless validator for job-description query strings.

    Usage::

        guardrails = QueryGuardrails()
        result = guardrails.validate(user_input)   # raises GuardrailViolation on hard fail
        clean_text = result.sanitised_text
    """

    #: Minimum number of characters a query must contain.
    MIN_LENGTH: int = 20
    #: Maximum number of characters a query may contain.
    MAX_LENGTH: int = 8_000
    #: Maximum fraction of a query that may be the same repeated character.
    MAX_REPETITION_RATIO: float = 0.6

    def validate(self, query: str) -> GuardrailResult:
        """Validate and sanitise *query*.

        Returns a :class:`GuardrailResult` whose ``sanitised_text`` is safe to
        forward to the pipeline.

        Raises:
            GuardrailViolation: if any hard check fails.
        """
        warnings: list[str] = []

        # 1. Type guard
        self._check_type(query)

        # 2. Sanitise unicode
        clean = self._sanitise_unicode(query)

        # 3. Length limits
        self._check_length(clean)

        # 4. Prompt injection
        self._check_injection(clean)

        # 5. Jailbreak
        self._check_jailbreak(clean)

        # 6. Script / code injection
        self._check_script(clean)

        # 7. PII (soft)
        pii_warnings = self._check_pii(clean)
        warnings.extend(pii_warnings)

        # 8. Topic relevance
        self._check_relevance(clean)

        # 9. Repetition guard
        self._check_repetition(clean)

        if warnings:
            logger.warning(
                "Query passed with soft-flag warnings: %s",
                "; ".join(warnings),
            )

        return GuardrailResult(sanitised_text=clean, warnings=warnings)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    @staticmethod
    def _check_type(query: object) -> None:
        if not isinstance(query, str):
            raise GuardrailViolation(
                "INVALID_TYPE",
                "Job description must be a non-empty string.",
            )
        if not query.strip():
            raise GuardrailViolation(
                "EMPTY_QUERY",
                "Job description must not be empty.",
            )

    @staticmethod
    def _sanitise_unicode(text: str) -> str:
        """Strip null bytes and non-printable control characters (except whitespace)."""
        # Remove null bytes
        text = text.replace("\x00", "")
        # Normalise to NFC to prevent homoglyph attacks
        text = unicodedata.normalize("NFC", text)
        # Strip non-printable control chars (keeping \t \n \r)
        return "".join(
            ch for ch in text
            if ch in ("\t", "\n", "\r") or not unicodedata.category(ch).startswith("C")
        )

    def _check_length(self, text: str) -> None:
        if len(text) < self.MIN_LENGTH:
            raise GuardrailViolation(
                "TOO_SHORT",
                f"Job description is too short ({len(text)} chars). "
                f"Minimum is {self.MIN_LENGTH} characters.",
            )
        if len(text) > self.MAX_LENGTH:
            raise GuardrailViolation(
                "TOO_LONG",
                f"Job description is too long ({len(text)} chars). "
                f"Maximum is {self.MAX_LENGTH} characters.",
            )

    @staticmethod
    def _check_injection(text: str) -> None:
        for pattern in _INJECTION_PATTERNS:
            m = pattern.search(text)
            if m:
                logger.warning("Prompt injection pattern detected: %r", m.group(0)[:80])
                raise GuardrailViolation(
                    "PROMPT_INJECTION",
                    "The job description contains content that resembles a prompt-injection "
                    "attack and cannot be processed. Please submit a plain job description.",
                )

    @staticmethod
    def _check_jailbreak(text: str) -> None:
        for pattern in _JAILBREAK_PATTERNS:
            m = pattern.search(text)
            if m:
                logger.warning("Jailbreak pattern detected: %r", m.group(0)[:80])
                raise GuardrailViolation(
                    "JAILBREAK_ATTEMPT",
                    "The job description contains disallowed content and cannot be processed.",
                )

    @staticmethod
    def _check_script(text: str) -> None:
        for pattern in _SCRIPT_PATTERNS:
            m = pattern.search(text)
            if m:
                logger.warning("Script/code injection pattern detected: %r", m.group(0)[:80])
                raise GuardrailViolation(
                    "SCRIPT_INJECTION",
                    "The job description contains embedded code or script content and "
                    "cannot be processed.",
                )

    @staticmethod
    def _check_pii(text: str) -> list[str]:
        """Soft check — returns warning strings, never raises."""
        found: list[str] = []
        for label, pattern in _PII_PATTERNS:
            if pattern.search(text):
                logger.warning("Possible PII detected in query (%s). Not forwarding.", label)
                found.append(f"Possible {label} detected in query; please remove sensitive data.")
        return found

    @staticmethod
    def _check_relevance(text: str) -> None:
        if not _RECRUITMENT_TERMS.search(text):
            raise GuardrailViolation(
                "OFF_TOPIC",
                "The job description does not appear to be recruitment-related. "
                "Please provide a valid job description.",
            )

    def _check_repetition(self, text: str) -> None:
        stripped = text.replace(" ", "").replace("\n", "")
        if not stripped:
            return
        most_common_count = max(stripped.count(ch) for ch in set(stripped))
        ratio = most_common_count / len(stripped)
        if ratio > self.MAX_REPETITION_RATIO:
            raise GuardrailViolation(
                "REPETITIVE_CONTENT",
                "The job description appears to consist mainly of repeated characters "
                "and cannot be processed.",
            )
