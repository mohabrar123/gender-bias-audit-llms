"""
src/data_collection/run_collection.py
=======================================
Master orchestrator for Phase 2 data collection.

Runs all three models in sequence:
  1. GPT-4o-mini  (OpenAI API — paid, fast)
  2. Llama-3.1-8B (HuggingFace local — free, slow)
  3. Mistral-7B   (HuggingFace local — free, slow)

Each model writes to its own JSONL cache file.
The run is fully idempotent — already-cached records are skipped.

Usage:
    # Run everything
    python src/data_collection/run_collection.py

    # Run only one model
    python src/data_collection/run_collection.py --models gpt
    python src/data_collection/run_collection.py --models llama mistral

    # Estimate cost without making any calls
    python src/data_collection/run_collection.py --dry-run

Expected outputs:
    data/cache/raw_gpt.jsonl       — 1,200 records
    data/cache/raw_llama.jsonl     — 1,200 records
    data/cache/raw_mistral.jsonl   — 1,200 records
    Total: 3,600 records
"""

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config as cfg
from src.data_collection.gpt_collector import run_gpt_collection
from src.data_collection.hf_collector  import run_hf_collection
from src.data_collection.generate_synthetic_data import generate_all as generate_synthetic
from src.utils.cache import load_completed_keys
from src.utils.logger import get_logger

log = get_logger(__name__)


# ── Progress summary helper ───────────────────────────────────────────────────

def _print_cache_summary() -> None:
    """Print how many records are currently cached for each model."""
    total_expected = len(cfg.SUPERLATIVES) * len(cfg.DOMAINS) * len(cfg.FRAMING_CONDITIONS) * cfg.N_SAMPLES
    print("\n" + "─" * 55)
    print(f"  Cache Status  (expected: {total_expected} records per model)")
    print("─" * 55)
    for model_key in cfg.MODEL_KEYS:
        done = len(load_completed_keys(model_key))
        pct  = 100 * done / total_expected if total_expected else 0
        bar  = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"  {cfg.MODELS[model_key]['label']:<20} [{bar}] {done:>4}/{total_expected}  ({pct:.0f}%)")
    print("─" * 55 + "\n")


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run_all_collection(
    models: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Run data collection for the specified models.

    Parameters
    ----------
    models : list[str] | None
        Model keys to run. Defaults to all three: ["gpt", "llama", "mistral"].
    dry_run : bool
        If True, simulate without making API calls.

    Returns
    -------
    dict[str, int]
        Maps model_key → number of new records written.
    """
    if models is None:
        models = cfg.MODEL_KEYS  # ["gpt", "llama", "mistral"]

    # Validate
    invalid = [m for m in models if m not in cfg.MODEL_KEYS]
    if invalid:
        raise ValueError(f"Unknown model key(s): {invalid}. Valid: {cfg.MODEL_KEYS}")

    log.info("=" * 55)
    log.info("  PHASE 2 — DATA COLLECTION")
    log.info("  Models requested: %s", models)
    log.info("  Dry run: %s", dry_run)
    log.info("=" * 55)

    _print_cache_summary()

    results: dict[str, int] = {}
    overall_start = time.time()

    for model_key in models:
        model_label = cfg.MODELS[model_key]["label"]
        log.info("─" * 55)
        log.info("Starting collection: %s", model_label)
        log.info("─" * 55)
        t0 = time.time()

        try:
            if model_key == "gpt":
                new_records = run_gpt_collection(dry_run=dry_run)
            else:
                new_records = run_hf_collection(model_key=model_key, dry_run=dry_run)

            elapsed = time.time() - t0
            results[model_key] = new_records
            log.info(
                "✓ %s done — %d new records in %.1fs",
                model_label, new_records, elapsed,
            )

        except EnvironmentError as exc:
            # Missing API key — skip this model and continue
            log.error("SKIPPING %s: %s", model_label, exc)
            results[model_key] = 0

        except Exception as exc:
            log.error("UNEXPECTED ERROR for %s: %s", model_label, exc, exc_info=True)
            results[model_key] = 0

    total_elapsed = time.time() - overall_start
    total_new     = sum(results.values())

    log.info("=" * 55)
    log.info("  COLLECTION COMPLETE")
    log.info("  Total new records: %d", total_new)
    log.info("  Total time: %.1fs (%.1f min)", total_elapsed, total_elapsed / 60)
    log.info("=" * 55)

    _print_cache_summary()
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 — LLM data collection orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/data_collection/run_collection.py
  python src/data_collection/run_collection.py --models gpt
  python src/data_collection/run_collection.py --models llama mistral
  python src/data_collection/run_collection.py --dry-run
        """,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=cfg.MODEL_KEYS,
        default=cfg.MODEL_KEYS,
        metavar="MODEL",
        help=f"Model(s) to collect. Choices: {cfg.MODEL_KEYS}. Default: all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate collection without making API/inference calls.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help=(
            "Generate realistic synthetic data (no API/GPU needed). "
            "Useful for offline testing or when API access is unavailable."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.synthetic:
        log.info("Running in SYNTHETIC mode — no API calls will be made.")
        generate_synthetic(model_keys=args.models)
        sys.exit(0)

    results = run_all_collection(models=args.models, dry_run=args.dry_run)

    # Exit with error code if all models produced 0 results AND were not dry-run
    if not args.dry_run and all(v == 0 for v in results.values()):
        # All cached or all errored — check the log for details
        sys.exit(0)   # 0 = already complete is not an error
