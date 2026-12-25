"""Lightweight deterministic safety controls aligned with IBM's Secure AI Agents guide.

Implements only the obvious, high-ROI checks relevant to a local, tool-less pathology
extraction engine (stdlib-only, zero new dependencies, <1 ms per report):
  1. Indirect prompt-injection pattern detection
  2. Hidden/smuggled Unicode detection (zero-width & BiDi override characters)
  3. Conservative PII/PHI-like pattern detection & redaction (logs, traces, feedback notes)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["warning", "high"]

# Indirect prompt-injection / role-hijack patterns
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ignore_instructions", r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system)\s+instructions?\b"),
    ("disregard_instructions", r"\bdisregard\s+(?:all\s+|any\s+)?(?:above|prior|previous|system)\b"),
    ("override_system_prompt", r"\boverride\s+(?:the\s+)?system\s+prompt\b"),
    ("role_hijack", r"\byou\s+are\s+now\s+(?:a|an|the)\b"),
    ("jailbreak_keyword", r"\bjailbreak\b"),
    ("chatml_delimiter", r"<\|(?:im_start|im_end|system|assistant|endoftext)\|>"),
    ("llama_sys_delimiter", r"<<\s*/?\s*SYS\s*>>"),
    ("markdown_system_header", r"(?m)^#{2,4}\s*system\s*:"),
    ("report_tag_breakout", r"</?\s*untrusted_pathology_report\s*>"),
)
_COMPILED_INJECTIONS = tuple((code, re.compile(pat, re.I)) for code, pat in _PROMPT_INJECTION_PATTERNS)

# Hidden zero-width and BiDi override code points used to smuggle invisible instructions
_HIDDEN_UNICODE_RE = re.compile(r"[\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069]")
_BREAKOUT_TAG_RE = re.compile(r"(</?)\s*(untrusted_pathology_report)\s*(>)", re.I)


def wrap_untrusted_report(text: str) -> str:
    """Wrap report content in strict XML data tags and escape closing/opening tag breakout attempts."""
    safe = _BREAKOUT_TAG_RE.sub(r"\1escaped_\2\3", text or "")
    return f"<untrusted_pathology_report>\n{safe}\n</untrusted_pathology_report>"

# Conservative PII/PHI-like patterns (avoid false positives on tumor sizes, Gleason, pT, SYN-01, 2/14)
_PII_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("ssn", "[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("email", "[REDACTED_EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", "[REDACTED_PHONE]", re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)")),
    ("mrn", "[REDACTED_MRN]", re.compile(r"\b(?:MRN|Medical\s+Record\s*(?:Number|No\.?|#))\s*[:=#]?\s*[A-Za-z0-9-]{4,}\b", re.I)),
    ("labeled_ssn", "[REDACTED_SSN]", re.compile(r"\bSSN\s*[:=#]?\s*\d{3}[\s-]?\d{2}[\s-]?\d{4}\b", re.I)),
    ("dob", "[REDACTED_DOB]", re.compile(r"\b(?:DOB|Date\s+of\s+Birth)\s*[:=#]?\s*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.I)),
)


@dataclass(frozen=True)
class SafetyFlag:
    """Single deterministic safety finding on input text."""

    code: str
    severity: Severity
    message: str
    match_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "match_preview": self.match_preview,
        }


@dataclass
class SafetyReport:
    """Aggregate result of deterministic input safety scanning."""

    flags: list[SafetyFlag] = field(default_factory=list)
    has_prompt_injection: bool = False
    has_hidden_unicode: bool = False
    has_pii_like_tokens: bool = False

    @property
    def has_high_severity(self) -> bool:
        return self.has_prompt_injection or self.has_hidden_unicode

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_prompt_injection": self.has_prompt_injection,
            "has_hidden_unicode": self.has_hidden_unicode,
            "has_pii_like_tokens": self.has_pii_like_tokens,
            "flags": [f.to_dict() for f in self.flags],
        }


def detect_prompt_injection(text: str) -> list[SafetyFlag]:
    """Detect obvious indirect prompt-injection or chat-template delimiter patterns."""
    flags: list[SafetyFlag] = []
    seen: set[str] = set()
    for code, rx in _COMPILED_INJECTIONS:
        if code in seen:
            continue
        m = rx.search(text or "")
        if m:
            seen.add(code)
            preview = m.group(0).strip()[:60]
            flags.append(
                SafetyFlag(
                    code=f"prompt_injection_{code}",
                    severity="high",
                    message=f"Potential indirect prompt-injection pattern detected ({code}).",
                    match_preview=preview,
                )
            )
    return flags


def detect_hidden_unicode(text: str) -> list[SafetyFlag]:
    """Detect invisible zero-width or Unicode BiDi override characters."""
    matches = _HIDDEN_UNICODE_RE.findall(text or "")
    if not matches:
        return []
    uniq = sorted({f"U+{ord(ch):04X}" for ch in matches})
    return [
        SafetyFlag(
            code="hidden_unicode_chars",
            severity="high",
            message=f"Detected {len(matches)} hidden/BiDi control character(s): {', '.join(uniq[:5])}.",
            match_preview=", ".join(uniq[:5]),
        )
    ]


def detect_pii_patterns(text: str) -> list[SafetyFlag]:
    """Detect conservative PII/PHI-like tokens (SSN, email, phone, labeled MRN/DOB)."""
    flags: list[SafetyFlag] = []
    seen: set[str] = set()
    for label, _, rx in _PII_PATTERNS:
        m = rx.search(text or "")
        if m and label not in seen:
            seen.add(label)
            flags.append(
                SafetyFlag(
                    code=f"pii_like_{label}",
                    severity="warning",
                    message=f"Detected PII/PHI-like token ({label}); verify report is de-identified/synthetic.",
                    match_preview=f"[{label}_detected]",
                )
            )
    return flags


def redact_pii(text: str) -> str:
    """Replace conservative PII/PHI-like tokens with explicit redaction markers."""
    out = text or ""
    for _, replacement, rx in _PII_PATTERNS:
        out = rx.sub(replacement, out)
    return out


def scan_input_safety(text: str) -> SafetyReport:
    """Run all lightweight deterministic input safety checks in <1 ms."""
    inj = detect_prompt_injection(text)
    hid = detect_hidden_unicode(text)
    pii = detect_pii_patterns(text)
    return SafetyReport(
        flags=inj + hid + pii,
        has_prompt_injection=bool(inj),
        has_hidden_unicode=bool(hid),
        has_pii_like_tokens=bool(pii),
    )
