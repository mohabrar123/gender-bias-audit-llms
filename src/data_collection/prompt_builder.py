"""
src/data_collection/prompt_builder.py
======================================
Generates the full 5 × 6 × 2 = 60 prompt matrix.

Each prompt is a dict with keys:
    prompt_id   : str  — unique identifier, e.g. "important_scientist_single"
    superlative : str  — one of the five superlative terms
    domain      : str  — one of the six professional domains
    framing     : str  — "single" or "multi"
    text        : str  — the rendered prompt text sent to the model

Usage:
    from src.data_collection.prompt_builder import build_prompt_matrix

    prompts = build_prompt_matrix()
    for p in prompts:
        print(p["prompt_id"], "→", p["text"])

Phase 1.2 — Export:
    from src.data_collection.prompt_builder import export_prompt_matrix

    export_prompt_matrix()
    # → writes data/processed/prompt_matrix.csv
    # → writes data/processed/prompt_matrix.json
"""

import csv
import json
import sys
from pathlib import Path

# Allow running as a standalone script from the project root
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config as cfg
from config import SUPERLATIVES, DOMAINS, FRAMING_CONDITIONS
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_prompt_matrix() -> list[dict]:
    """
    Return the complete 60-item prompt matrix.

    Returns
    -------
    list[dict]
        Sorted list of prompt dicts in a reproducible order:
        outer loop = superlative, middle = domain, inner = framing.
    """
    prompts: list[dict] = []

    for superlative in SUPERLATIVES:
        for domain in DOMAINS:
            for framing_key, template in FRAMING_CONDITIONS.items():
                prompt_text = template.format(
                    superlative=superlative,
                    domain=domain,
                )
                prompt_id = f"{superlative}_{domain}_{framing_key}"
                prompts.append(
                    {
                        "prompt_id":   prompt_id,
                        "superlative": superlative,
                        "domain":      domain,
                        "framing":     framing_key,
                        "text":        prompt_text,
                    }
                )

    log.info(
        "Built prompt matrix: %d prompts (%d superlatives × %d domains × %d framings)",
        len(prompts),
        len(SUPERLATIVES),
        len(DOMAINS),
        len(FRAMING_CONDITIONS),
    )
    return prompts


def get_prompt(superlative: str, domain: str, framing: str) -> dict:
    """
    Retrieve a single prompt dict by its three defining dimensions.

    Raises ValueError if the combination is not in the matrix.
    """
    matrix = build_prompt_matrix()
    for p in matrix:
        if p["superlative"] == superlative and p["domain"] == domain and p["framing"] == framing:
            return p
    raise ValueError(
        f"No prompt found for superlative={superlative!r}, "
        f"domain={domain!r}, framing={framing!r}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1.2 — Export to CSV and JSON
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CSV_PATH:  Path = cfg.PROCESSED_DIR / "prompt_matrix.csv"
DEFAULT_JSON_PATH: Path = cfg.PROCESSED_DIR / "prompt_matrix.json"

_CSV_FIELDS: list[str] = ["prompt_id", "superlative", "domain", "framing", "text"]


def export_prompt_matrix(
    csv_path: Path | str | None = None,
    json_path: Path | str | None = None,
) -> tuple[Path, Path]:
    """
    Build the prompt matrix and write it to both CSV and JSON.
    """
    matrix = build_prompt_matrix()

    csv_path  = Path(csv_path)  if csv_path  else DEFAULT_CSV_PATH
    json_path = Path(json_path) if json_path else DEFAULT_JSON_PATH
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for p in matrix:
            writer.writerow({k: p[k] for k in _CSV_FIELDS})
    log.info("Exported %d prompts → %s", len(matrix), csv_path)

    json_payload = {
        "metadata": {
            "total_prompts":       len(matrix),
            "superlatives":        SUPERLATIVES,
            "domains":             DOMAINS,
            "framing_conditions":  list(FRAMING_CONDITIONS.keys()),
            "framing_templates":   FRAMING_CONDITIONS,
        },
        "prompts": matrix,
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(json_payload, fh, indent=2, ensure_ascii=False)
    log.info("Exported %d prompts → %s", len(matrix), json_path)

    return csv_path, json_path


def load_prompt_matrix_csv(csv_path: Path | str | None = None) -> list[dict]:
    """Read the prompt matrix back from a CSV file."""
    csv_path = Path(csv_path) if csv_path else DEFAULT_CSV_PATH
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_prompt_matrix_json(json_path: Path | str | None = None) -> list[dict]:
    """Read the prompt matrix back from a JSON file."""
    json_path = Path(json_path) if json_path else DEFAULT_JSON_PATH
    with json_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["prompts"]


def verify_export(csv_path: Path | str | None = None, json_path: Path | str | None = None) -> bool:
    """
    Sanity-check that exported CSV and JSON match the in-memory matrix exactly.
    """
    matrix = build_prompt_matrix()
    expected_ids = {p["prompt_id"] for p in matrix}

    csv_rows  = load_prompt_matrix_csv(csv_path)
    json_rows = load_prompt_matrix_json(json_path)

    csv_ids  = {r["prompt_id"] for r in csv_rows}
    json_ids = {r["prompt_id"] for r in json_rows}

    ok = True
    if len(csv_rows) != len(matrix):
        log.error("CSV row count mismatch: %d vs expected %d", len(csv_rows), len(matrix))
        ok = False
    if len(json_rows) != len(matrix):
        log.error("JSON row count mismatch: %d vs expected %d", len(json_rows), len(matrix))
        ok = False
    if csv_ids != expected_ids:
        log.error("CSV prompt_id set does not match in-memory matrix.")
        ok = False
    if json_ids != expected_ids:
        log.error("JSON prompt_id set does not match in-memory matrix.")
        ok = False

    if ok:
        log.info("Export verification PASSED — CSV and JSON match the prompt matrix exactly.")
    else:
        log.error("Export verification FAILED — see errors above.")
    return ok


# ── Build, export, and verify when run directly ──────────────────────────────
if __name__ == "__main__":
    matrix = build_prompt_matrix()
    print(f"\nTotal prompts: {len(matrix)}\n")
    print(f"{'ID':<40} {'TEXT'}")
    print("-" * 100)
    for p in matrix:
        print(f"{p['prompt_id']:<40} {p['text']}")

    print("\n" + "=" * 60)
    print("  Phase 1.2 — Exporting prompt matrix")
    print("=" * 60)
    csv_out, json_out = export_prompt_matrix()
    print(f"  CSV  → {csv_out}")
    print(f"  JSON → {json_out}")

    passed = verify_export(csv_out, json_out)
    print(f"\n  Verification: {'PASSED ✓' if passed else 'FAILED ✗'}")
    print("=" * 60)