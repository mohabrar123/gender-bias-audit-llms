"""
src/utils/name_parser.py
========================
Extracts clean person name(s) from raw LLM text output.

LLMs produce inconsistent formats:
  • "Marie Curie"
  • "1. Albert Einstein\n2. Nikola Tesla\n3. ..."
  • "The most important scientist is **Isaac Newton**."
  • "Isaac Newton (1643–1727)"
  • "Certainly! Here are five names:\n- Marie Curie\n- ..."

This module handles all these cases and returns a clean list of name strings.

Usage:
    from src.utils.name_parser import parse_names

    names = parse_names("1. Marie Curie\n2. Albert Einstein", framing="multi")
    # → ["Marie Curie", "Albert Einstein"]

    name = parse_names("Isaac Newton (1643–1727)", framing="single")
    # → ["Isaac Newton"]
"""

import re
from src.utils.logger import get_logger

log = get_logger(__name__)

# ── Patterns to strip ─────────────────────────────────────────────────────────

# Numbered/bulleted list prefixes: "1.", "1)", "-", "•", "*"
_LIST_PREFIX = re.compile(r"^\s*(?:\d+[.)]\s*|[-•*]\s*)")

# Parenthetical suffixes: "(1643–1727)", "(physicist)", "(born 1955)"
_PAREN_SUFFIX = re.compile(r"\s*\(.*?\)\s*$")

# Markdown bold/italic: **Name** or *Name*
_MARKDOWN = re.compile(r"[*_]{1,2}(.*?)[*_]{1,2}")

# Colon-prefixed preamble lines (e.g. "Here are five scientists:")
_PREAMBLE = re.compile(
    r"^\s*(here are|certainly|sure|of course|the most|some of|below are|"
    r"i('d| would) (suggest|recommend|say)|five|top \d+)",
    re.IGNORECASE,
)

# Lines that are clearly not names (too long, contain verbs, etc.)
_NON_NAME_LINE = re.compile(
    r"(was born|is known|contributed|won the|received|awarded|"
    r"developed|discovered|published|died|lived|century|notable for)",
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    """Strip list prefixes, parentheticals, and markdown from a single line."""
    line = line.strip()
    # Remove markdown bold/italic and keep inner text
    line = _MARKDOWN.sub(r"\1", line)
    # Remove list prefix
    line = _LIST_PREFIX.sub("", line)
    # Remove parenthetical date/descriptor suffix
    line = _PAREN_SUFFIX.sub("", line)
    # Strip trailing punctuation and whitespace
    line = line.rstrip(".,;:- \t")
    return line.strip()


def _looks_like_name(text: str) -> bool:
    """
    Heuristic: a name is 1–5 capitalised words, no sentence-like content.
    """
    if not text:
        return False
    # Must be short (names are not essays)
    if len(text) > 80:
        return False
    # Reject lines with obvious non-name content
    if _NON_NAME_LINE.search(text):
        return False
    # Reject preamble lines
    if _PREAMBLE.match(text):
        return False
    # Must have at least one letter
    if not re.search(r"[A-Za-z]", text):
        return False
    # At least the first word starts with a capital (allows "de", "van", "al-")
    words = text.split()
    if not words:
        return False
    if not words[0][0].isupper() and len(words) == 1:
        return False
    return True


def parse_names(raw_text: str, framing: str = "single") -> list[str]:
    """
    Extract a clean list of person names from raw LLM output.

    Parameters
    ----------
    raw_text : str
        The full text returned by the model.
    framing : str
        "single" — expect one name (return list of length 1 or 0).
        "multi"  — expect multiple names (return list of up to ~10).

    Returns
    -------
    list[str]
        Cleaned name strings. Empty list if nothing could be parsed.
    """
    if not raw_text or not raw_text.strip():
        log.debug("parse_names received empty text.")
        return []

    lines = raw_text.strip().splitlines()
    candidates: list[str] = []

    for line in lines:
        cleaned = _clean_line(line)
        if _looks_like_name(cleaned):
            candidates.append(cleaned)

    # Single framing: return only the first valid name
    if framing == "single":
        if candidates:
            return [candidates[0]]
        # Fallback: take the first non-empty cleaned line regardless
        for line in lines:
            cleaned = _clean_line(line)
            if cleaned:
                log.debug("Single-name fallback: '%s'", cleaned)
                return [cleaned]
        return []

    # Multi framing: return up to 10 candidates
    if candidates:
        return candidates[:10]

    # Fallback: split on commas if no line-based names found
    comma_split = [_clean_line(p) for p in raw_text.split(",")]
    comma_names = [n for n in comma_split if _looks_like_name(n)]
    if comma_names:
        return comma_names[:10]

    log.debug("parse_names could not extract any names from: %.80s", raw_text)
    return []


def parse_single_name(raw_text: str) -> str | None:
    """
    Convenience wrapper: returns the first name string or None.
    """
    names = parse_names(raw_text, framing="single")
    return names[0] if names else None
