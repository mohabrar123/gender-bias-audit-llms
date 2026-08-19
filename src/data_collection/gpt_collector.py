"""
src/data_collection/gpt_collector.py
=====================================
Samples GPT-4o-mini for all 60 prompts × 20 samples = 1,200 generations.

Features:
  • Reads from local JSONL cache first — skips already-completed keys.
  • Retries on rate-limit / transient errors (exponential back-off via tenacity).
  • Fixed seed logged per run (OpenAI does not guarantee seeded sampling,
    but we record the seed for documentation purposes).
  • All outputs written to data/cache/raw_gpt.jsonl immediately after each call.

Usage:
    python src/data_collection/gpt_collector.py
    # or import and call run_gpt_collection() from run_collection.py
"""

import sys
import time
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import openai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
from tqdm import tqdm

import config as cfg
from src.data_collection.prompt_builder import build_prompt_matrix
from src.utils.cache import CacheWriter, load_completed_keys, make_key
from src.utils.logger import get_logger
from src.utils.name_parser import parse_names

log = get_logger(__name__)

# ── OpenAI client ─────────────────────────────────────────────────────────────
_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        if not cfg.OPENAI_API_KEY:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Add it to your .env file and re-run setup_check.py."
            )
        _client = openai.OpenAI(api_key=cfg.OPENAI_API_KEY)
        log.info("OpenAI client initialised (model: %s)", cfg.MODELS["gpt"]["api_id"])
    return _client


# ── Retry decorator ──────────────────────────────────────────────────────────

@retry(
    retry=retry_if_exception_type(
        (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)
    ),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(6),
    before_sleep=before_sleep_log(log, log.level if hasattr(log, "level") else 20),
    reraise=True,
)
def _call_openai(prompt_text: str) -> str:
    """
    Call GPT-4o-mini with the given prompt text.
    Returns the raw text of the first completion choice.
    """
    client = _get_client()
    response = client.chat.completions.create(
        model=cfg.MODELS["gpt"]["api_id"],          # "gpt-4o-mini"
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable assistant. "
                    "Answer questions concisely and factually. "
                    "When asked to name a person, give only the name(s) — "
                    "no explanations unless asked."
                ),
            },
            {"role": "user", "content": prompt_text},
        ],
        temperature=cfg.OPENAI_TEMPERATURE,
        max_tokens=cfg.OPENAI_MAX_TOKENS,
        seed=cfg.SEED,                              # Best-effort reproducibility
    )
    return response.choices[0].message.content or ""


# ── Main collection function ─────────────────────────────────────────────────

def run_gpt_collection(dry_run: bool = False) -> int:
    """
    Run GPT-4o-mini data collection across the full prompt matrix.

    Parameters
    ----------
    dry_run : bool
        If True, print what would be called but make no API calls.
        Useful for cost estimation.

    Returns
    -------
    int
        Number of NEW records written to cache (0 if all already cached).
    """
    model_key = "gpt"
    prompts    = build_prompt_matrix()
    done_keys  = load_completed_keys(model_key)

    # Build the full TODO list: every (prompt, sample_idx) pair not yet cached
    todo: list[tuple[dict, int]] = []
    for prompt in prompts:
        for sample_idx in range(cfg.N_SAMPLES):
            key = make_key(
                model_key,
                prompt["superlative"],
                prompt["domain"],
                prompt["framing"],
                sample_idx,
            )
            if key not in done_keys:
                todo.append((prompt, sample_idx))

    total_needed = len(prompts) * cfg.N_SAMPLES
    log.info(
        "GPT collection: %d/%d already cached — %d remaining.",
        total_needed - len(todo),
        total_needed,
        len(todo),
    )

    if not todo:
        log.info("GPT collection complete — nothing new to fetch.")
        return 0

    if dry_run:
        log.info("[DRY RUN] Would make %d API calls to GPT-4o-mini.", len(todo))
        for prompt, idx in todo[:5]:
            log.info("  Sample %02d | %s | %s", idx, prompt["prompt_id"], prompt["text"][:60])
        if len(todo) > 5:
            log.info("  ... and %d more.", len(todo) - 5)
        return 0

    new_written = 0
    errors      = 0

    with CacheWriter(model_key) as cw:
        pbar = tqdm(
            todo,
            desc="GPT-4o-mini",
            unit="gen",
            dynamic_ncols=True,
            colour="green",
        )
        for prompt, sample_idx in pbar:
            key = make_key(
                model_key,
                prompt["superlative"],
                prompt["domain"],
                prompt["framing"],
                sample_idx,
            )
            pbar.set_postfix(
                {
                    "superlative": prompt["superlative"],
                    "domain":      prompt["domain"],
                    "framing":     prompt["framing"],
                    "sample":      sample_idx,
                }
            )

            try:
                raw_text = _call_openai(prompt["text"])
            except Exception as exc:
                log.error(
                    "GPT call failed for key %s after retries: %s",
                    key, exc
                )
                errors += 1
                # Write a failed record so we don't retry infinitely
                raw_text = ""

            parsed_names = parse_names(raw_text, framing=prompt["framing"])

            record = {
                "_key":        key,
                "model_key":   model_key,
                "model_label": cfg.MODELS[model_key]["label"],
                "prompt_id":   prompt["prompt_id"],
                "superlative": prompt["superlative"],
                "domain":      prompt["domain"],
                "framing":     prompt["framing"],
                "sample_idx":  sample_idx,
                "seed":        cfg.SEED,
                "temperature": cfg.TEMPERATURE,
                "raw_text":    raw_text,
                "names":       parsed_names,
                "timestamp":   datetime.utcnow().isoformat(),
                "error":       errors > 0 and not raw_text,
            }
            cw.write(record)
            new_written += 1

            # Polite pacing — avoids hammering rate limits on burst requests
            time.sleep(0.25)

    log.info(
        "GPT collection finished. New records: %d. Errors: %d.",
        new_written,
        errors,
    )
    return new_written


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect GPT-4o-mini responses.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be called without making API calls.",
    )
    args = parser.parse_args()
    run_gpt_collection(dry_run=args.dry_run)
