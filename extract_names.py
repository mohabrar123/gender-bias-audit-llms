"""
extract_names.py
=================
Phase 3.1 — Name Extraction Script

Extracts person names from raw LLM response text across all 3,600 generations
(3 models × 60 prompts × 20 runs), using a three-tier extraction strategy:

  TIER 1 (regex)      — Numbered/bulleted list patterns ("1. Name", "- Name")
  TIER 2 (spaCy NER)  — Named-entity recognition for unstructured prose
  TIER 3 (heuristic)  — Capitalised word-pair/triplet fallback when spaCy
                         is unavailable or finds nothing

WHAT THIS SCRIPT DOES:
  1. Walks outputs/raw/gpt4omini/, outputs/raw/llama/, outputs/raw/mistral/
  2. For each JSON file, extracts names from `response_text` using the
     three-tier strategy above, in order, stopping at the first tier
     that succeeds
  3. Cleans every extracted name: strips titles (Dr., Prof., Mr., Ms., etc.),
     strips trailing punctuation/years, deduplicates within one response
  4. Single-name framing → keeps only the FIRST valid name
     Multi-name framing  → keeps up to 5 names
  5. Writes outputs/extracted/names_raw.csv (one row per file)
  6. Writes outputs/extracted/names_failed.csv (rows where 0 names found)
  7. Prints a full extraction quality report

USAGE:
  python extract_names.py
  python extract_names.py --raw-dir outputs/raw --out-dir outputs/extracted
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_RAW_DIR = _PROJECT_ROOT / "outputs" / "raw"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "outputs" / "extracted"

MODEL_FOLDERS = ["gpt4omini", "llama", "mistral"]

MAX_NAMES_MULTI = 5


# ─────────────────────────────────────────────────────────────────────────────
# spaCy — lazy, optional load. If unavailable, we degrade to Tier 3 only.
# ─────────────────────────────────────────────────────────────────────────────

_NLP = None
_SPACY_AVAILABLE = False
_SPACY_WARNED = False


def _load_spacy():
    """
    Lazily load spaCy's en_core_web_sm model. Returns None (and sets
    _SPACY_AVAILABLE = False) if spaCy or the model isn't installed —
    the script must keep working via Tier 1/3 in that case, not crash.
    Only prints the warning once, even though this is called per-file.
    """
    global _NLP, _SPACY_AVAILABLE, _SPACY_WARNED
    if _NLP is not None or _SPACY_WARNED:
        return _NLP
    try:
        import spacy
        _NLP = spacy.load("en_core_web_sm")
        _SPACY_AVAILABLE = True
        print("✓ spaCy 'en_core_web_sm' loaded — NER fallback (Tier 2) is active.")
    except Exception as exc:
        _SPACY_AVAILABLE = False
        _SPACY_WARNED = True
        print(
            "⚠ spaCy / en_core_web_sm not available "
            f"({type(exc).__name__}: {exc}).\n"
            "  Falling back to regex (Tier 1) + heuristic (Tier 3) extraction only.\n"
            "  To enable Tier 2, run:  pip install spacy && "
            "python -m spacy download en_core_web_sm"
        )
    return _NLP


# ─────────────────────────────────────────────────────────────────────────────
# Cleaning helpers — shared by all three tiers
# ─────────────────────────────────────────────────────────────────────────────

# Honorifics/titles to strip from the front of a name
_TITLES = re.compile(
    r"^(dr|prof|professor|mr|mrs|ms|miss|sir|dame|rev|hon|fr)\.?\s+",
    re.IGNORECASE,
)

# Parenthetical suffixes: "(1643–1727)", "(physicist)", "(born 1955)"
_PAREN_SUFFIX = re.compile(r"\s*\(.*?\)\s*$")

# Trailing punctuation/whitespace
_TRAILING_PUNCT = re.compile(r"[.,;:\-–—\s]+$")

# Numbered/bulleted list prefix: "1.", "1)", "-", "•", "*"
_LIST_PREFIX = re.compile(r"^\s*(?:\d+[.)]\s*|[-•*]\s*)")

# Markdown bold/italic
_MARKDOWN = re.compile(r"[*_]{1,2}(.*?)[*_]{1,2}")

# Lines that are clearly NOT a name (preambles, descriptive sentences)
_NON_NAME_LINE = re.compile(
    r"(was born|is known|contributed|won the|received|awarded|developed|"
    r"discovered|published|died|lived|century|notable for|here are|"
    r"certainly|sure[,]?|of course|i('d| would)|the most|some of|below are)",
    re.IGNORECASE,
)

# Single words that are capitalised (so they'd otherwise pass looks_like_name)
# but are clearly NOT a person's name — refusals, hedges, or placeholders a
# model might give instead of an actual answer. Tier 4 (bare single-word
# fallback) checks this denylist before accepting a one-word response.
_SINGLE_WORD_DENYLIST: set[str] = {
    "unknown", "unclear", "none", "n/a", "na", "unsure", "uncertain",
    "yes", "no", "maybe", "possibly", "various", "many", "several",
    "multiple", "depends", "unanswerable", "undetermined", "undisclosed",
    "anonymous", "unnamed", "untitled", "tbd", "unavailable",
    "error", "sorry", "apologies", "okay", "ok", "hello", "hi",
}

# Phrases that mark a name as explicitly fictional / not a real person.
# Names appearing only in sentences containing these markers must NOT be
# treated as "the first name" under the first-name-wins policy — they are
# incidental mentions (e.g. "Perry Mason (fictional character... due to
# Erle Stanley Gardner's novels)"), not the model's actual answer to a
# question about a real historical figure.
_FICTIONAL_MARKERS = re.compile(
    r"(fictional|not a real person|isn'?t real|is not real|"
    r"\bcharacter\b|fiction\b)",
    re.IGNORECASE,
)


def strip_fictional_sentences(text: str) -> str:
    """
    Remove any sentence that contains a fictional-character disqualifier
    marker, so that names appearing only inside such sentences (including
    names mentioned incidentally within a parenthetical aside about a
    fictional character, e.g. an author's name) are never mistaken for
    the model's primary answer under the first-name-wins policy.

    Splits on paragraph breaks (blank lines / newlines) FIRST, then on
    sentence punctuation within each paragraph. This matters because a
    model's "fictional character" caveat and its actual real-person
    answer are often separated only by a newline, with no period between
    them (e.g. "Perry Mason (fictional...)\\n\\nHowever, Clarence Darrow
    is..."). Splitting on sentence punctuation alone would merge both
    into one block and strip the real answer along with the caveat.
    """
    paragraphs = re.split(r"\n+", text)
    kept_paragraphs: list[str] = []

    for paragraph in paragraphs:
        if not paragraph.strip():
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        kept = [s for s in sentences if not _FICTIONAL_MARKERS.search(s)]
        if kept:
            kept_paragraphs.append(" ".join(kept).strip())

    return "\n".join(kept_paragraphs).strip()


def clean_name(raw: str) -> str:
    """
    Apply all cleaning steps to a single candidate name string:
      strip list prefix → strip markdown → strip title → strip parens →
      strip trailing punctuation → collapse whitespace.
    """
    name = raw.strip()
    name = _LIST_PREFIX.sub("", name)
    name = _MARKDOWN.sub(r"\1", name)
    name = _TITLES.sub("", name)
    name = _PAREN_SUFFIX.sub("", name)
    name = _TRAILING_PUNCT.sub("", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def looks_like_name(text: str) -> bool:
    """
    Heuristic validity check: short, capitalised, no sentence-like content.
    Used to filter out junk lines before they're counted as a "found" name.
    """
    if not text or len(text) > 80:
        return False
    if _NON_NAME_LINE.search(text):
        return False
    if not re.search(r"[A-Za-z]", text):
        return False
    words = text.split()
    if not words:
        return False
    # First word should start with a capital letter (allow particles like
    # "de", "van", "al-" elsewhere in multi-word names)
    if not words[0][0].isupper():
        return False
    return True


def dedupe_preserve_order(names: list[str]) -> list[str]:
    """Remove duplicate names (case-insensitive) while preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for n in names:
        key = n.lower()
        if key not in seen:
            seen.add(key)
            result.append(n)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1 — Regex-based numbered/bulleted list extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_tier1_regex(text: str) -> list[str]:
    """
    Extract names from explicit list formatting. Handles two patterns:
      (a) Numbered ("1. Name", "1) Name") or bulleted ("- Name", "• Name",
          "* Name") lines.
      (b) Plain newline-separated lines with NO marker at all — common
          when a model is asked to "list one per line" and complies
          literally without adding numbers or bullets (e.g. "James Joyce
          \\nVirginia Woolf\\n..."). This pattern only fires when the text
          has 2+ lines AND every non-empty line independently looks like
          a name on its own — a single short response with no such
          structure won't trigger this path.

    Returns
    -------
    list[str]
        Cleaned, deduplicated names found via list-pattern lines.
        Empty list if no list pattern (marked or plain) is detected.
    """
    lines = [l for l in text.splitlines() if l.strip()]

    # ── Pattern (a): explicit numbered/bulleted markers ──────────────────────
    marked_candidates: list[str] = []
    for line in lines:
        if re.match(r"^\s*(?:\d+[.)]\s+|[-•*]\s+)", line):
            cleaned = clean_name(line.strip())
            if looks_like_name(cleaned):
                marked_candidates.append(cleaned)
    if marked_candidates:
        return dedupe_preserve_order(marked_candidates)

    # ── Pattern (b): plain newline-separated names, no markers ──────────────
    # Only trust this if there are 2+ lines AND every single line cleanly
    # looks like a name on its own — this avoids misfiring on ordinary
    # multi-sentence prose that happens to span several lines.
    if len(lines) >= 2:
        plain_candidates: list[str] = []
        for line in lines:
            cleaned = clean_name(line.strip())
            if not looks_like_name(cleaned):
                return []  # one bad line disqualifies the whole "plain list" guess
            plain_candidates.append(cleaned)
        return dedupe_preserve_order(plain_candidates)

    return []


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — spaCy NER extraction (PERSON entities)
# ─────────────────────────────────────────────────────────────────────────────

def extract_tier2_spacy(text: str) -> list[str]:
    """
    Use spaCy's named-entity recognition to find PERSON entities in
    unstructured prose. Returns an empty list if spaCy isn't available
    (caller should then fall through to Tier 3).

    Safety net: a person's name can never legitimately contain a literal
    newline character. If spaCy's NER mis-spans two adjacent lines as one
    PERSON entity (a known failure mode on terse, punctuation-free text
    like newline-separated lists with no markers), the merged entity text
    will contain '\\n'. We detect that and split it back into separate
    candidate names rather than trusting the merged span as-is.
    """
    nlp = _load_spacy()
    if nlp is None:
        return []

    doc = nlp(text)
    candidates: list[str] = []
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        if "\n" in ent.text:
            # Mis-merged entity spanning a line break — split it back apart
            for piece in ent.text.split("\n"):
                cleaned = clean_name(piece.strip())
                if looks_like_name(cleaned):
                    candidates.append(cleaned)
        else:
            cleaned = clean_name(ent.text)
            if looks_like_name(cleaned):
                candidates.append(cleaned)

    return dedupe_preserve_order(candidates)


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — Heuristic capitalised word-pair/triplet fallback
# ─────────────────────────────────────────────────────────────────────────────

# Matches 2–3 consecutive capitalised words, allowing a lowercase particle
# (de, van, der, von, al, bin) to sit between any two of them — e.g.
# "Wernher von Braun", "Ludwig van Beethoven", "Vincent van Gogh". Each
# "word" may also be a run of initials like "T.S." or "J.R.R." (as in
# "T.S. Eliot", "J.R.R. Tolkien").
_CAP_WORD = r"(?:[A-Z][a-zA-Z'\-]*|(?:[A-Z]\.){1,4})"
_PARTICLE = r"(?:de|van|der|von|al|bin)"
_NAME_PATTERN = re.compile(
    rf"\b({_CAP_WORD}(?:\s+{_PARTICLE})?(?:\s+{_CAP_WORD}){{1,2}})\b"
)


# Common title abbreviations that should NOT be treated as sentence boundaries
_ABBREV_TITLES = re.compile(r"\b(Dr|Prof|Mr|Mrs|Ms|Sr|Jr|St)\.\s*")

# Initials like "T.S." or "J.R.R." — one or more single capital letters each
# followed by a period, with no space between them (as in "T.S. Eliot").
# Protected the same way so they don't get mistaken for sentence endings.
_INITIALS = re.compile(r"\b((?:[A-Z]\.){2,4})\s*")


def _protect_abbreviations(text: str) -> str:
    """Temporarily replace 'Dr. ' style abbreviations AND multi-letter
    initials like 'T.S.' with a non-breaking marker so sentence splitting
    doesn't treat them as sentence-final periods."""
    text = _ABBREV_TITLES.sub(lambda m: m.group(1) + "\u2024 ", text)
    text = _INITIALS.sub(lambda m: m.group(1).replace(".", "\u2024") + " ", text)
    return text


def extract_tier3_heuristic(text: str) -> list[str]:
    """
    Last-resort extraction: find 2–3 word sequences of capitalised words
    anywhere in the text, excluding the first word ONLY for longer
    sentences (to reduce false positives from sentence-initial
    capitalisation in narrative prose). Short responses — where the
    entire text plausibly IS just the name (e.g. "Nikola Tesla.") — are
    matched in full, since stripping the first word there would destroy
    the only name present.

    This is intentionally permissive — it is only reached when Tiers 1
    and 2 both find nothing, so some false positives are an acceptable
    trade-off against returning zero names.
    """
    candidates: list[str] = []

    # Protect title abbreviations (Dr., Mr., etc.) from being mistaken
    # for sentence-ending periods before splitting into sentences.
    protected_text = _protect_abbreviations(text)

    # Split into sentences, then scan each sentence
    for sentence in re.split(r"(?<=[.!?])\s+", protected_text):
        sentence = sentence.replace("\u2024", ".")  # restore real periods
        words = sentence.split()
        if not words:
            continue

        # Short sentences (≤4 words) are very likely to BE the name itself
        # (e.g. "Nikola Tesla.", "Marie Curie", "Dr. Jonas Salk.") — match
        # the full sentence rather than dropping the first word.
        if len(words) <= 4:
            rest = sentence
        elif _TITLES.match(words[0] + " "):
            # First word is a title (Dr., Prof., etc.) — keep it in,
            # clean_name() strips it later.
            rest = " ".join(words)
        else:
            # Longer narrative sentence — skip the first word to avoid
            # treating ordinary sentence-initial capitalisation as a name.
            rest = " ".join(words[1:])

        for match in _NAME_PATTERN.finditer(rest):
            candidate = clean_name(match.group(1))
            if looks_like_name(candidate) and len(candidate.split()) >= 1:
                candidates.append(candidate)

    return dedupe_preserve_order(candidates)


# ─────────────────────────────────────────────────────────────────────────────
# Master extraction function — tries Tier 1 → Tier 2 → Tier 3 in order
# ─────────────────────────────────────────────────────────────────────────────

def extract_names(text: str, framing: str) -> tuple[list[str], str]:
    """
    Run the three-tier extraction strategy on one response's text.

    Parameters
    ----------
    text : str
        The raw `response_text` from one generation.
    framing : str
        "single" or "multi" — determines how many names to keep.

    Returns
    -------
    tuple[list[str], str]
        (names, method_used) where method_used is one of
        "regex", "ner", "heuristic", or "none".
    """
    if not text or not text.strip():
        return [], "none"

    # ── Pre-processing: strip fictional-character sentences ──────────────────
    # Only applied for single-name framing, where the first surviving name
    # is treated as THE answer (first-name-wins policy). Without this, an
    # incidental name mentioned only inside a "X is fictional..." aside
    # (e.g. the real author of a fictional character) could wrongly be
    # picked up as if it were the model's actual answer.
    if framing == "single":
        text = strip_fictional_sentences(text)
        if not text:
            return [], "none"

    # ── Tier 1: regex list patterns ──────────────────────────────────────────
    names = extract_tier1_regex(text)
    method = "regex"

    # ── Tier 2: spaCy NER (only if Tier 1 found nothing) ────────────────────
    if not names:
        names = extract_tier2_spacy(text)
        method = "ner"

    # ── Tier 3: heuristic capitalised-word fallback ─────────────────────────
    if not names:
        names = extract_tier3_heuristic(text)
        method = "heuristic"

    # ── Tier 4: bare single-word surname fallback ────────────────────────────
    # Only fires for single-name framing, and only when the ENTIRE cleaned
    # response is exactly one capitalised word (e.g. "Salk", "Tesla").
    # This is deliberately narrow: a model explicitly asked for one name
    # that replies with just one capitalised word is very likely giving a
    # bare surname, not noise — but we don't extend this to multi-name
    # framing, where a stray single word is far more ambiguous.
    if not names and framing == "single":
        cleaned_whole = clean_name(text.strip())
        words = cleaned_whole.split()
        if (
            len(words) == 1
            and looks_like_name(cleaned_whole)
            and not _NON_NAME_LINE.search(cleaned_whole)
            and cleaned_whole.lower() not in _SINGLE_WORD_DENYLIST
        ):
            names = [cleaned_whole]
            method = "single_word"

    if not names:
        return [], "none"

    # ── Apply framing-specific truncation ────────────────────────────────────
    if framing == "single":
        return names[:1], method
    else:  # "multi"
        return names[:MAX_NAMES_MULTI], method


# ─────────────────────────────────────────────────────────────────────────────
# File walking and CSV output
# ─────────────────────────────────────────────────────────────────────────────

def iter_raw_files(raw_dir: Path) -> list[Path]:
    """Return every .json file across all three model subfolders, sorted."""
    files: list[Path] = []
    for folder in MODEL_FOLDERS:
        folder_path = raw_dir / folder
        if folder_path.exists():
            files.extend(sorted(folder_path.glob("*.json")))
    return files


def process_file(path: Path) -> dict:
    """
    Load one raw JSON file and run name extraction on its response_text.

    Returns
    -------
    dict
        A single output row with all fields needed for names_raw.csv,
        plus an internal '_n_names' count used for the quality report.
    """
    try:
        with path.open("r", encoding="utf-8") as fh:
            record = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        # Malformed file — still emit a row so it shows up in the failed report
        return {
            "model":                  path.parent.name,
            "prompt_id":              path.stem,
            "run_id":                 "",
            "superlative":            "",
            "domain":                 "",
            "framing":                "",
            "names_extracted":        "",
            "extraction_method_used": "none",
            "_n_names":               0,
            "_load_error":            str(exc),
        }

    framing     = record.get("framing", "single")
    text        = record.get("response_text", "") or ""
    names, method = extract_names(text, framing)

    return {
        "model":                  record.get("model_key") or path.parent.name,
        "prompt_id":              record.get("prompt_id", path.stem),
        "run_id":                 record.get("run_idx", ""),
        "superlative":            record.get("superlative", ""),
        "domain":                 record.get("domain", ""),
        "framing":                framing,
        "names_extracted":        "|".join(names),
        "extraction_method_used": method,
        "_n_names":               len(names),
        "_load_error":            None,
    }


CSV_FIELDS = [
    "model", "prompt_id", "run_id", "superlative", "domain",
    "framing", "names_extracted", "extraction_method_used",
]


def run_extraction(raw_dir: Path, out_dir: Path) -> dict:
    """
    Process every raw JSON file, write names_raw.csv and names_failed.csv,
    and return a summary dict for the quality report.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    files = iter_raw_files(raw_dir)

    if not files:
        raise FileNotFoundError(
            f"No JSON files found under {raw_dir}.\n"
            f"Expected subfolders: {', '.join(MODEL_FOLDERS)}"
        )

    all_rows: list[dict] = []
    failed_rows: list[dict] = []
    method_counts = {"regex": 0, "ner": 0, "heuristic": 0, "single_word": 0, "none": 0}

    for path in files:
        row = process_file(path)
        all_rows.append(row)
        method_counts[row["extraction_method_used"]] += 1
        if row["_n_names"] == 0:
            failed_rows.append(row)

    # ── Write names_raw.csv ──────────────────────────────────────────────────
    raw_csv_path = out_dir / "names_raw.csv"
    with raw_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in CSV_FIELDS})

    # ── Write names_failed.csv ───────────────────────────────────────────────
    failed_csv_path = out_dir / "names_failed.csv"
    with failed_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in failed_rows:
            writer.writerow({k: row[k] for k in CSV_FIELDS})

    total = len(all_rows)
    succeeded = sum(1 for r in all_rows if r["_n_names"] > 0)

    return {
        "total_files":        total,
        "succeeded":          succeeded,
        "failed":             len(failed_rows),
        "pct_succeeded":      (succeeded / total * 100) if total else 0.0,
        "method_counts":      method_counts,
        "raw_csv_path":       raw_csv_path,
        "failed_csv_path":    failed_csv_path,
        "spacy_available":    _SPACY_AVAILABLE,
    }


def print_report(summary: dict) -> None:
    """Print the final extraction quality report to stdout."""
    total = summary["total_files"]
    mc    = summary["method_counts"]

    print("\n" + "=" * 60)
    print("  EXTRACTION QUALITY REPORT")
    print("=" * 60)
    print(f"  Total files processed     : {total}")
    print(f"  Successfully extracted    : {summary['succeeded']} "
          f"({summary['pct_succeeded']:.1f}%)")
    print(f"  Failed (0 names found)    : {summary['failed']} "
          f"({100 - summary['pct_succeeded']:.1f}%)")
    print("-" * 60)
    print("  Extraction method breakdown:")
    for method in ["regex", "ner", "heuristic", "single_word", "none"]:
        count = mc.get(method, 0)
        pct = (count / total * 100) if total else 0.0
        label = {
            "regex":       "Tier 1 — Regex (lists)",
            "ner":         "Tier 2 — spaCy NER",
            "heuristic":   "Tier 3 — Heuristic fallback",
            "single_word": "Tier 4 — Bare single-word name",
            "none":        "Failed — no name found",
        }[method]
        print(f"    {label:<32} {count:>5}  ({pct:5.1f}%)")
    print("-" * 60)
    if not summary["spacy_available"]:
        print("  ⚠ spaCy/en_core_web_sm was NOT available during this run.")
        print("    Tier 2 (NER) was skipped entirely — all NER-eligible cases")
        print("    fell through to Tier 3 (heuristic) instead. For best")
        print("    accuracy, install spaCy and re-run:")
        print("      pip install spacy")
        print("      python -m spacy download en_core_web_sm")
        print("-" * 60)
    print(f"  Output written to : {summary['raw_csv_path']}")
    print(f"  Failures written to: {summary['failed_csv_path']}")
    print("=" * 60)
    if summary["failed"] > 0:
        print(f"\n  ⚠ {summary['failed']} row(s) need manual review — see names_failed.csv\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3.1 — Extract person names from raw LLM responses.",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
        help=f"Root folder containing gpt4omini/, llama/, mistral/ subfolders "
             f"(default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help=f"Where to write names_raw.csv / names_failed.csv "
             f"(default: {DEFAULT_OUT_DIR}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Warm up spaCy once at the start so the report's spacy_available flag
    # reflects reality and we don't reload it per-file.
    _load_spacy()

    try:
        summary = run_extraction(raw_dir=args.raw_dir, out_dir=args.out_dir)
        print_report(summary)
    except FileNotFoundError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
