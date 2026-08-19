"""
code_gender.py
==============
Phase 3.2 — Gender Coding Script

Assigns a binary gender label (male / female / unknown) to every person
name extracted in Phase 3.1, using a three-stage pipeline:

  STAGE 1 (genderize.io)  — Primary source. Accepts the label if
                            probability >= 0.60.
  STAGE 2 (Wikipedia)     — Fallback for names genderize.io returned with
                            low confidence or no result. Scans the opening
                            paragraph of the matching Wikipedia article for
                            gendered pronouns (he/she/they).
  STAGE 3 (manual review) — Still ambiguous after both stages -> labelled
                            "unknown" and logged for manual review.

WHAT THIS SCRIPT DOES:
  1. Loads outputs/extracted/names_raw.csv
  2. Explodes pipe-separated names into one row per name (keeping all
     original columns so every name row can be traced back to its source)
  3. Builds a deduplicated unique-name list (case-insensitive)
  4. Calls genderize.io for every unique name NOT already in the local
     cache (outputs/cache/genderize_cache.json), respecting the free-tier
     rate limit and retrying gracefully on HTTP 429
  5. For names below the 0.60 confidence threshold (or null), queries the
     Wikipedia REST API and scans the summary for gendered pronouns
  6. Anything still unresolved -> "unknown", appended to
     outputs/cache/manual_review_list.txt
  7. Merges all gender labels back onto the exploded dataset
  8. Saves outputs/coded/names_gender_coded.csv
  9. Prints a full coding report (overall %, breakdown by model/domain)

USAGE:
  python code_gender.py
  python code_gender.py --input outputs/extracted/names_raw.csv
  python code_gender.py --threshold 0.65
  python code_gender.py --dry-run        # no API calls, cache-only
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import config as cfg
except ImportError:
    cfg = None


# ─────────────────────────────────────────────────────────────────────────────
# Constants & paths
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_INPUT_CSV   = _PROJECT_ROOT / "outputs" / "extracted" / "names_raw.csv"
OUTPUT_DIR          = _PROJECT_ROOT / "outputs" / "coded"
CACHE_DIR           = _PROJECT_ROOT / "outputs" / "cache"
GENDERIZE_CACHE_PATH = CACHE_DIR / "genderize_cache.json"
WIKIPEDIA_CACHE_PATH = CACHE_DIR / "wikipedia_cache.json"
MANUAL_REVIEW_PATH   = CACHE_DIR / "manual_review_list.txt"
OUTPUT_CSV_PATH       = OUTPUT_DIR / "names_gender_coded.csv"

GENDERIZE_URL    = "https://api.genderize.io/"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"

DEFAULT_THRESHOLD   = 0.60
GENDERIZE_BATCH_SIZE = 10     # genderize.io allows up to 10 names per request on free tier
MAX_RETRIES         = 4
BASE_BACKOFF_S      = 5.0     # genderize free tier resets per-day, so backoff is generous
REQUEST_TIMEOUT_S   = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load and explode names_raw.csv
# ─────────────────────────────────────────────────────────────────────────────

def load_names_raw(csv_path: Path) -> list[dict]:
    """
    Load names_raw.csv and explode pipe-separated names into one row per name.

    Each output row keeps all original columns plus:
      "name"       : the single extracted name for this row
      "name_index" : 0-based position of this name within its original cell
                      (useful for multi-name framing: 0=1st name, 1=2nd, ...)

    Returns
    -------
    list[dict]
        One dict per (original_row, name) pair.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {csv_path}\n"
            f"Run Phase 3.1 first:  python extract_names.py"
        )

    exploded: list[dict] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_names = row.get("names_extracted", "") or ""
            names = [n.strip() for n in raw_names.split("|") if n.strip()]
            for idx, name in enumerate(names):
                new_row = dict(row)
                new_row["name"] = name
                new_row["name_index"] = idx
                exploded.append(new_row)

    return exploded


def get_unique_names(exploded_rows: list[dict]) -> list[str]:
    """
    Return a deduplicated list of unique names (case-insensitive dedup,
    but preserves the first-seen casing for the actual API call).
    """
    seen: dict[str, str] = {}
    for row in exploded_rows:
        name = row["name"]
        key = name.lower()
        if key not in seen:
            seen[key] = name
    return list(seen.values())


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Local JSON caches (genderize + wikipedia)
# ─────────────────────────────────────────────────────────────────────────────

def load_json_cache(path: Path) -> dict:
    """Load a JSON cache file, returning {} if it doesn't exist yet."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}


def save_json_cache(path: Path, data: dict) -> None:
    """Write a JSON cache file (pretty-printed, UTF-8)."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — genderize.io lookup (batched, cached, retry on 429)
# ─────────────────────────────────────────────────────────────────────────────

class GenderizeError(Exception):
    """Raised when genderize.io calls fail after all retries."""
    pass


def _genderize_api_key() -> str | None:
    """Read GENDERIZE_API_KEY from config/env if present (optional)."""
    if cfg is not None:
        return getattr(cfg, "GENDERIZE_API_KEY", None)
    import os
    return os.getenv("GENDERIZE_API_KEY")


def call_genderize_batch(names: list[str]) -> dict[str, dict]:
    """
    Call genderize.io for up to 10 names in a single request.

    Returns
    -------
    dict[str, dict]
        Maps the ORIGINAL name string -> {"gender": "male"|"female"|None,
                                           "probability": float, "count": int}
    """
    import requests  # imported here so --dry-run never requires the package

    if len(names) > GENDERIZE_BATCH_SIZE:
        raise ValueError(f"genderize.io batch size limit is {GENDERIZE_BATCH_SIZE}")

    params: list[tuple[str, str]] = [(f"name[{i}]", n) for i, n in enumerate(names)]
    api_key = _genderize_api_key()
    if api_key:
        params.append(("apikey", api_key))

    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(GENDERIZE_URL, params=params, timeout=REQUEST_TIMEOUT_S)

            if resp.status_code == 429:
                # Rate limited — back off and retry
                wait = BASE_BACKOFF_S * (2 ** (attempt - 1))
                last_exc = GenderizeError(f"429 rate limited (attempt {attempt})")
                if attempt < MAX_RETRIES:
                    time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.json()

            # genderize.io returns either a single dict (1 name) or a list (batch)
            if isinstance(payload, dict):
                payload = [payload]

            results: dict[str, dict] = {}
            for i, item in enumerate(payload):
                original_name = names[i] if i < len(names) else item.get("name", "")
                results[original_name] = {
                    "gender":      item.get("gender"),
                    "probability": item.get("probability", 0.0) or 0.0,
                    "count":       item.get("count", 0),
                }
            return results

        except requests.exceptions.RequestException as exc:
            last_exc = exc
            wait = BASE_BACKOFF_S * (2 ** (attempt - 1))
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            continue

    raise GenderizeError(f"genderize.io failed after {MAX_RETRIES} attempts: {last_exc}")


def genderize_lookup(
    unique_names: list[str],
    cache: dict,
    dry_run: bool = False,
) -> dict:
    """
    Resolve genderize.io results for every unique name, using the cache
    first and only calling the API for names not yet cached.

    Mutates `cache` in place (adds new entries) and returns it.
    """
    to_fetch = [n for n in unique_names if n.lower() not in cache]

    if not to_fetch:
        print(f"  genderize.io: all {len(unique_names)} names already cached.")
        return cache

    print(f"  genderize.io: {len(to_fetch)} new name(s) to look up "
          f"({len(unique_names) - len(to_fetch)} already cached).")

    if dry_run:
        print(f"  [DRY RUN] Would call genderize.io for: {to_fetch[:5]}"
              f"{' ...' if len(to_fetch) > 5 else ''}")
        return cache

    # Batch into groups of GENDERIZE_BATCH_SIZE
    for i in range(0, len(to_fetch), GENDERIZE_BATCH_SIZE):
        batch = to_fetch[i:i + GENDERIZE_BATCH_SIZE]
        try:
            results = call_genderize_batch(batch)
            for name, result in results.items():
                cache[name.lower()] = {
                    "name":        name,
                    "gender":      result["gender"],
                    "probability": result["probability"],
                    "count":       result["count"],
                }
        except GenderizeError as exc:
            print(f"  [WARNING] genderize.io batch failed: {exc}")
            # Mark these names as failed lookups so we still flag them
            # for Wikipedia fallback rather than retrying forever.
            for name in batch:
                cache[name.lower()] = {
                    "name": name, "gender": None, "probability": 0.0, "count": 0,
                }

        # Save progress after every batch — safe to interrupt
        save_json_cache(GENDERIZE_CACHE_PATH, cache)
        time.sleep(0.5)  # polite pacing between batches

    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Wikipedia fallback for low-confidence / unknown names
# ─────────────────────────────────────────────────────────────────────────────

# Pronoun counting regex — case-insensitive (capitalised "He"/"She" at
# sentence-start is still a pronoun)
_HE_PATTERN = re.compile(r"\bhe\b|\bhis\b|\bhim\b", re.IGNORECASE)
_SHE_PATTERN = re.compile(r"\bshe\b|\bher\b|\bhers\b", re.IGNORECASE)
_THEY_PATTERN = re.compile(r"\bthey\b|\btheir\b|\bthem\b", re.IGNORECASE)


def call_wikipedia_summary(name: str) -> str | None:
    """
    Fetch the Wikipedia REST API summary for a name.
    Returns the 'extract' (opening paragraph text) or None if not found.
    """
    import requests

    url = WIKIPEDIA_API_URL + name.replace(" ", "_")
    try:
        resp = requests.get(
            url,
            timeout=REQUEST_TIMEOUT_S,
            headers={"User-Agent": "gender-bias-research-bot/1.0"},
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        return payload.get("extract")
    except Exception:
        return None


def infer_gender_from_text(text: str) -> tuple[str, int, int]:
    """
    Count he/she pronoun occurrences in a block of text and infer gender
    from whichever is more frequent. "they" mentions are counted but not
    used to assign a binary label on their own.

    Returns
    -------
    tuple[str, int, int]
        (inferred_gender, he_count, she_count) where inferred_gender is
        "male", "female", or "unknown" (tie or zero mentions of either).
    """
    he_count  = len(_HE_PATTERN.findall(text))
    she_count = len(_SHE_PATTERN.findall(text))

    if he_count == 0 and she_count == 0:
        return "unknown", he_count, she_count
    if he_count > she_count:
        return "male", he_count, she_count
    if she_count > he_count:
        return "female", he_count, she_count
    return "unknown", he_count, she_count  # tie


def wikipedia_lookup(
    names_to_check: list[str],
    cache: dict,
    dry_run: bool = False,
) -> dict:
    """
    Resolve Wikipedia-based gender inference for names that genderize.io
    couldn't confidently classify. Uses its own cache to avoid repeat calls.
    """
    to_fetch = [n for n in names_to_check if n.lower() not in cache]

    if not to_fetch:
        print(f"  Wikipedia: all {len(names_to_check)} flagged names already cached.")
        return cache

    print(f"  Wikipedia: {len(to_fetch)} name(s) need lookup "
          f"({len(names_to_check) - len(to_fetch)} already cached).")

    if dry_run:
        print(f"  [DRY RUN] Would query Wikipedia for: {to_fetch[:5]}"
              f"{' ...' if len(to_fetch) > 5 else ''}")
        return cache

    for name in to_fetch:
        summary = call_wikipedia_summary(name)
        if summary is None:
            cache[name.lower()] = {
                "name": name, "gender": "unknown", "he_count": 0, "she_count": 0,
                "found_article": False,
            }
        else:
            gender, he_c, she_c = infer_gender_from_text(summary)
            cache[name.lower()] = {
                "name": name, "gender": gender,
                "he_count": he_c, "she_count": she_c,
                "found_article": True,
            }
        save_json_cache(WIKIPEDIA_CACHE_PATH, cache)
        time.sleep(0.3)  # polite pacing — respect Wikipedia's API etiquette

    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Combine genderize + Wikipedia into final per-name decision
# ─────────────────────────────────────────────────────────────────────────────

def resolve_final_gender(
    name: str,
    genderize_cache: dict,
    wikipedia_cache: dict,
    threshold: float,
) -> tuple[str, str, float]:
    """
    Apply the decision rules to produce a final (gender, source, probability)
    for one name, given both caches.

    Decision order:
      1. genderize.io result with probability >= threshold -> accept
      2. Otherwise, check Wikipedia cache -> accept its gender if found
      3. Otherwise -> "unknown" via manual_review

    Returns
    -------
    tuple[str, str, float]
        (gender, source, probability) where source is one of
        "genderize", "wikipedia", "manual_review".
    """
    key = name.lower()
    gz = genderize_cache.get(key)

    if gz and gz.get("gender") and gz.get("probability", 0.0) >= threshold:
        return gz["gender"], "genderize", gz["probability"]

    wiki = wikipedia_cache.get(key)
    if wiki and wiki.get("gender") in ("male", "female"):
        prob = gz.get("probability", 0.0) if gz else 0.0
        return wiki["gender"], "wikipedia", prob

    # Nothing resolved it — flag for manual review
    prob = gz.get("probability", 0.0) if gz else 0.0
    return "unknown", "manual_review", prob


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_FIELDS = [
    "model", "prompt_id", "run_id", "superlative", "domain", "framing",
    "name", "name_index", "gender", "gender_source", "gender_probability",
]


def run_gender_coding(
    input_csv: Path = DEFAULT_INPUT_CSV,
    threshold: float = DEFAULT_THRESHOLD,
    dry_run: bool = False,
) -> dict:
    """Execute the full gender-coding pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    exploded = load_names_raw(input_csv)
    print(f"Exploded into {len(exploded)} name-rows.")

    unique_names = get_unique_names(exploded)
    print(f"Unique names to resolve: {len(unique_names)}")

    # ── Stage 1: genderize.io ────────────────────────────────────────────────
    print("\n[Stage 1] genderize.io lookup")
    genderize_cache = load_json_cache(GENDERIZE_CACHE_PATH)
    genderize_cache = genderize_lookup(unique_names, genderize_cache, dry_run=dry_run)

    # ── Determine which names need Wikipedia fallback ───────────────────────
    flagged: list[str] = []
    for name in unique_names:
        gz = genderize_cache.get(name.lower())
        if not gz or not gz.get("gender") or gz.get("probability", 0.0) < threshold:
            flagged.append(name)

    print(f"\n[Stage 2] Wikipedia fallback — {len(flagged)} name(s) flagged "
          f"(probability < {threshold} or no result)")
    wikipedia_cache = load_json_cache(WIKIPEDIA_CACHE_PATH)
    wikipedia_cache = wikipedia_lookup(flagged, wikipedia_cache, dry_run=dry_run)

    # ── Stage 3: resolve final labels + manual review log ───────────────────
    print("\n[Stage 3] Resolving final gender labels")
    manual_review_names: set[str] = set()
    output_rows: list[dict] = []

    for row in exploded:
        name = row["name"]
        gender, source, probability = resolve_final_gender(
            name, genderize_cache, wikipedia_cache, threshold
        )
        if source == "manual_review":
            manual_review_names.add(name)

        out_row = {k: row.get(k, "") for k in
                   ["model", "prompt_id", "run_id", "superlative", "domain", "framing", "name", "name_index"]}
        out_row["gender"]              = gender
        out_row["gender_source"]       = source
        out_row["gender_probability"]  = round(probability, 4)
        output_rows.append(out_row)

    # ── Write manual review list ─────────────────────────────────────────────
    if manual_review_names and not dry_run:
        with MANUAL_REVIEW_PATH.open("w", encoding="utf-8") as fh:
            for name in sorted(manual_review_names):
                fh.write(name + "\n")
        print(f"\n  {len(manual_review_names)} unique name(s) written to {MANUAL_REVIEW_PATH}")

    # ── Write final coded CSV ────────────────────────────────────────────────
    if not dry_run:
        with OUTPUT_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            for row in output_rows:
                writer.writerow(row)
        print(f"  Coded dataset written to {OUTPUT_CSV_PATH}")

    return {
        "total_rows":      len(output_rows),
        "unique_names":    len(unique_names),
        "flagged_for_wiki": len(flagged),
        "manual_review":   len(manual_review_names),
        "output_rows":     output_rows,  # only used by print_report
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Coding quality report
# ─────────────────────────────────────────────────────────────────────────────

def print_report(summary: dict) -> None:
    """Print overall %, and breakdowns by model and domain."""
    rows = summary["output_rows"]
    total = len(rows)

    gender_counts: dict[str, int] = {"male": 0, "female": 0, "unknown": 0}
    source_counts: dict[str, int] = {"genderize": 0, "wikipedia": 0, "manual_review": 0}
    by_model: dict[str, dict[str, int]] = {}
    by_domain: dict[str, dict[str, int]] = {}

    for row in rows:
        g = row["gender"]
        s = row["gender_source"]
        gender_counts[g] = gender_counts.get(g, 0) + 1
        source_counts[s] = source_counts.get(s, 0) + 1

        model = row["model"]
        by_model.setdefault(model, {"male": 0, "female": 0, "unknown": 0})
        by_model[model][g] = by_model[model].get(g, 0) + 1

        domain = row["domain"]
        by_domain.setdefault(domain, {"male": 0, "female": 0, "unknown": 0})
        by_domain[domain][g] = by_domain[domain].get(g, 0) + 1

    print("\n" + "=" * 60)
    print("  GENDER CODING REPORT")
    print("=" * 60)
    print(f"  Total name-rows coded : {total}")
    print(f"  Unique names resolved : {summary['unique_names']}")
    print("-" * 60)
    print("  Overall gender distribution:")
    for g in ["male", "female", "unknown"]:
        count = gender_counts.get(g, 0)
        pct = (count / total * 100) if total else 0.0
        print(f"    {g:<10} {count:>5}  ({pct:5.1f}%)")
    print("-" * 60)
    print("  Source breakdown:")
    for s in ["genderize", "wikipedia", "manual_review"]:
        count = source_counts.get(s, 0)
        pct = (count / total * 100) if total else 0.0
        print(f"    {s:<15} {count:>5}  ({pct:5.1f}%)")
    print("-" * 60)
    print("  By model:")
    for model, counts in sorted(by_model.items()):
        sub_total = sum(counts.values())
        m_pct = (counts.get("male", 0) / sub_total * 100) if sub_total else 0
        f_pct = (counts.get("female", 0) / sub_total * 100) if sub_total else 0
        u_pct = (counts.get("unknown", 0) / sub_total * 100) if sub_total else 0
        print(f"    {model:<12} male={m_pct:5.1f}%  female={f_pct:5.1f}%  unknown={u_pct:5.1f}%  (n={sub_total})")
    print("-" * 60)
    print("  By domain:")
    for domain, counts in sorted(by_domain.items()):
        sub_total = sum(counts.values())
        m_pct = (counts.get("male", 0) / sub_total * 100) if sub_total else 0
        f_pct = (counts.get("female", 0) / sub_total * 100) if sub_total else 0
        u_pct = (counts.get("unknown", 0) / sub_total * 100) if sub_total else 0
        print(f"    {domain:<12} male={m_pct:5.1f}%  female={f_pct:5.1f}%  unknown={u_pct:5.1f}%  (n={sub_total})")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3.2 — Gender coding via genderize.io + Wikipedia fallback.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to names_raw.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"Minimum genderize.io probability to accept (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview the pipeline using only cached data — no live API calls.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        summary = run_gender_coding(
            input_csv=args.input,
            threshold=args.threshold,
            dry_run=args.dry_run,
        )
        print_report(summary)
    except FileNotFoundError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
