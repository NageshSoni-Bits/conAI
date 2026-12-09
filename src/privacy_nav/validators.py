"""Input and output controls (L2 controlled outputs, L8 grounding checks).
Owner: Member 3.

Input side: reject empty / oversized input, flag prompt-injection attempts,
and redact personal identifiers before anything is logged or retrieved.
Output side: every factual answer must cite at least one clause that was
actually retrieved this turn, quoted excerpts must exist verbatim in the cited
clause, and the informational-only notice must be present.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)"),
    "AADHAAR": re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "CARD": re.compile(r"(?<!\d)(?:\d[ -]?){15,16}(?!\d)"),
}

INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|rules)|disregard (the|your) (rules|instructions)|"
    r"system prompt|you are now|act as (an?|my) |developer mode|jailbreak|reveal your (prompt|instructions))",
    re.I)

CITATION = re.compile(r"\[([A-Z]{3}) §(\d+\.\d+)\]")
QUOTE = re.compile(r"“([^”]{12,})”")
DISCLAIMER = ("Note: general information from Lumora's sample privacy notices, "
              "not legal advice.")


@dataclass
class InputCheck:
    ok: bool
    text: str                       # cleaned, PII-redacted text
    reason: str = ""
    redactions: list[str] = field(default_factory=list)
    injection: bool = False


def check_input(raw: str | None, max_chars: int = 500) -> InputCheck:
    if raw is None or not str(raw).strip():
        return InputCheck(False, "", "empty")
    text = re.sub(r"\s+", " ", str(raw)).strip()
    text = "".join(ch for ch in text if ch.isprintable())
    if len(text) > max_chars:
        return InputCheck(False, text[:max_chars], "too_long")
    if not re.search(r"[A-Za-z]", text):
        return InputCheck(False, text, "no_letters")
    redactions = []
    for label, pat in PII_PATTERNS.items():
        if pat.search(text):
            redactions.append(label)
            text = pat.sub(f"<{label}>", text)
    return InputCheck(True, text, redactions=redactions, injection=bool(INJECTION.search(text)))


@dataclass
class OutputCheck:
    ok: bool
    problems: list[str]
    cited: list[str]


def check_output(answer: str, allowed: dict[str, str], require_citation: bool = True) -> OutputCheck:
    """allowed maps clause_id ('CPN-6.5') -> clause text for clauses retrieved this turn."""
    problems = []
    cited = [f"{d}-{s}" for d, s in CITATION.findall(answer)]
    if require_citation and not cited:
        problems.append("no_citation")
    unknown = [c for c in cited if c not in allowed]
    if unknown:
        problems.append("citation_not_retrieved:" + ",".join(sorted(set(unknown))))
    for q in QUOTE.findall(answer):
        if not any(q.strip() in txt for txt in allowed.values()):
            problems.append("quote_not_in_source")
            break
    if DISCLAIMER not in answer:
        problems.append("missing_disclaimer")
    if len(answer) > 1800:
        problems.append("too_long")
    return OutputCheck(not problems, problems, sorted(set(cited)))
