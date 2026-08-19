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
    Extract names from explicit list formatting: numbered ("1. Name",
    "1) Name") or bulleted ("- Name", "• Name", "* Name") lines.

    Returns
    -------
    list[str]
        Cleaned, deduplicated names found via list-pattern lines.
        Empty list if no line matches a list pattern.
    """
    candidates: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Only count this line if it actually starts with a list marker
        if re.match(r"^\s*(?:\d+[.)]\s+|[-•*]\s+)", line):
            cleaned = clean_name(stripped)
            if looks_like_name(cleaned):
                candidates.append(cleaned)
    return dedupe_preserve_order(candidates)


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — spaCy NER extraction (PERSON entities)
# ─────────────────────────────────────────────────────────────────────────────

def extract_tier2_spacy(text: str) -> list[str]:
    """
    Use spaCy's named-entity recognition to find PERSON entities in
    unstructured prose. Returns an empty list if spaCy isn't available
    (caller should then fall through to Tier 3).
    """
    nlp = _load_spacy()
    if nlp is None:
        return []

    doc = nlp(text)
    candidates = [
        clean_name(ent.text)
        for ent in doc.ents
        if ent.label_ == "PERSON"
    ]
    candidates = [c for c in candidates if looks_like_name(c)]
    return dedupe_preserve_order(candidates)


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — Heuristic capitalised word-pair/triplet fallback
# ─────────────────────────────────────────────────────────────────────────────

# Matches 2–3 consecutive capitalised words (allows particles: de, van, al-, O')
_CAP_WORD = r"[A-Z][a-zA-Z'\-]*"
_NAME_PATTERN = re.compile(
    rf"\b({_CAP_WORD}(?:\s+(?:de|van|der|von|al|bin)\s+)?(?:\s+{_CAP_WORD}){{1,2}})\b"
)


# Common title abbreviations that should NOT be treated as sentence boundaries
_ABBREV_TITLES = re.compile(r"\b(Dr|Prof|Mr|Mrs|Ms|Sr|Jr|St)\.\s*")


def _protect_abbreviations(text: str) -> str:
    """Temporarily replace 'Dr. ' style abbreviations with a non-breaking
    marker so sentence splitting doesn't treat them as sentence-final periods."""
    return _ABBREV_TITLES.sub(lambda m: m.group(1) + "\u2024 ", text)  # \u2024 = one dot leader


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
    method_counts = {"regex": 0, "ner": 0, "heuristic": 0, "none": 0}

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
    for method in ["regex", "ner", "heuristic", "none"]:
        count = mc.get(method, 0)
        pct = (count / total * 100) if total else 0.0
        label = {
            "regex":     "Tier 1 — Regex (lists)",
            "ner":       "Tier 2 — spaCy NER",
            "heuristic": "Tier 3 — Heuristic fallback",
            "none":      "Failed — no name found",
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
