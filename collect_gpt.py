"""
collect_gpt.py
===============
Phase 2.1 — GPT-4o-mini Data Collection Script

Collects 1,200 generations from GPT-4o-mini (60 prompts × 20 runs each)
for the gender exclusion / superlative wording audit.

WHAT THIS SCRIPT DOES:
  1. Loads all 60 prompts from data/processed/prompt_matrix.json
  2. For each prompt, for each of 20 runs:
       - Checks outputs/raw/gpt4omini/ for an existing cached response file
       - If found: loads it from disk, skips the API call entirely
       - If not found: calls the OpenAI API (temperature=0.7), saves the
         raw response to disk immediately
  3. Retries failed calls up to 3 times with exponential backoff
     (handles rate limits, timeouts, transient network errors)
  4. Shows a live progress bar: "GPT-4o-mini | Prompt X/60 | Run Y/20"
  5. Logs running token usage and estimated cost to logs/gpt_cost_log.txt
  6. Prints a final summary: prompts collected, API calls made,
     tokens used, estimated cost
  7. Supports --dry-run to preview the work without spending any money

OUTPUT FILE NAMING:
  outputs/raw/gpt4omini/gpt4omini_{prompt_id}_run{n}.json
  e.g. outputs/raw/gpt4omini/gpt4omini_important_scientist_single_run01.json

USAGE:
  python collect_gpt.py                  # Real run — calls the API
  python collect_gpt.py --dry-run         # Preview only, no API calls, no cost
  python collect_gpt.py --runs 5          # Override n_runs per prompt (default 20)
  python collect_gpt.py --prompt-file path\\to\\prompt_matrix.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Make project root importable (so `config.py` and `src.*` resolve correctly
# no matter which folder this script is launched from).
# ─────────────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tqdm import tqdm

try:
    import config as cfg
except ImportError:
    cfg = None  # We degrade gracefully if config.py isn't importable


# ─────────────────────────────────────────────────────────────────────────────
# Constants & paths
# ─────────────────────────────────────────────────────────────────────────────

PROMPT_MATRIX_PATH = _PROJECT_ROOT / "data" / "processed" / "prompt_matrix.json"
RAW_OUTPUT_DIR      = _PROJECT_ROOT / "outputs" / "raw" / "gpt4omini"
LOGS_DIR            = _PROJECT_ROOT / "logs"
COST_LOG_PATH       = LOGS_DIR / "gpt_cost_log.txt"

MODEL_NAME      = "gpt-4o-mini"
TEMPERATURE     = 0.7
DEFAULT_N_RUNS  = 20
MAX_TOKENS      = 256
MAX_RETRIES     = 3
BASE_BACKOFF_S  = 2.0   # Exponential backoff base: 2s, 4s, 8s

# GPT-4o-mini pricing as of training data (USD per 1M tokens) — used only for
# a rough cost ESTIMATE. Real billing is always authoritative on your OpenAI
# dashboard. Rates: $0.150 / 1M input tokens, $0.600 / 1M output tokens.
PRICE_INPUT_PER_1M_USD  = 0.150
PRICE_OUTPUT_PER_1M_USD = 0.600
USD_TO_GBP              = 0.79   # Approximate; for the cost log display only

RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load the 60 prompts from Phase 1's prompt_matrix.json
# ─────────────────────────────────────────────────────────────────────────────

def load_prompts(prompt_file: Path) -> list[dict]:
    """
    Load the prompt matrix produced in Phase 1.2.

    Expects the JSON structure written by prompt_builder.export_prompt_matrix():
        {"metadata": {...}, "prompts": [ {prompt_id, superlative, domain,
                                           framing, text}, ... ]}

    Raises
    ------
    FileNotFoundError
        If the prompt matrix file doesn't exist (with a clear, actionable message).
    ValueError
        If the file exists but isn't in the expected format.
    """
    if not prompt_file.exists():
        raise FileNotFoundError(
            f"Prompt matrix not found at: {prompt_file}\n"
            f"Run Phase 1.2 first:  python src\\data_collection\\prompt_builder.py"
        )

    with prompt_file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if "prompts" not in payload or not isinstance(payload["prompts"], list):
        raise ValueError(
            f"{prompt_file} does not look like a valid prompt_matrix.json "
            f"(missing 'prompts' list)."
        )

    prompts = payload["prompts"]
    if len(prompts) == 0:
        raise ValueError(f"{prompt_file} contains zero prompts.")

    return prompts


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Cache file naming and existence checks
# ─────────────────────────────────────────────────────────────────────────────

def cache_file_path(prompt_id: str, run_idx: int) -> Path:
    """
    Return the on-disk path for a given prompt_id + run number.
    run_idx is 1-indexed and zero-padded to 2 digits to match spec:
        gpt4omini_{prompt_id}_run{n}.json
    """
    return RAW_OUTPUT_DIR / f"gpt4omini_{prompt_id}_run{run_idx:02d}.json"


def is_cached(prompt_id: str, run_idx: int) -> bool:
    """True if this exact (prompt, run) has already been collected and saved."""
    return cache_file_path(prompt_id, run_idx).exists()


def load_cached_response(prompt_id: str, run_idx: int) -> dict:
    """Load a previously-saved response from disk."""
    path = cache_file_path(prompt_id, run_idx)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_response(prompt_id: str, run_idx: int, record: dict) -> Path:
    """Write a response record to disk immediately (no buffering — safe to Ctrl+C)."""
    path = cache_file_path(prompt_id, run_idx)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — OpenAI API call with exponential backoff retry
# ─────────────────────────────────────────────────────────────────────────────

class APICallError(Exception):
    """Raised when all retry attempts have been exhausted."""
    pass


def _get_openai_client():
    """
    Lazily construct and return an OpenAI client.
    Raises a clear error if the API key is missing — never silently proceeds.
    """
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is not installed.\n"
            "Run:  pip install openai"
        ) from exc

    # Load .env if python-dotenv is available (keeps this script standalone-friendly)
    try:
        from dotenv import load_dotenv
        load_dotenv(_PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass  # Not fatal — key may already be in the shell environment

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set.\n"
            "  1. Copy .env.template to .env:   copy .env.template .env\n"
            "  2. Open .env and paste your real key:  OPENAI_API_KEY=sk-...\n"
            "  3. Re-run this script."
        )

    return openai.OpenAI(api_key=api_key)


def call_gpt_with_retry(client, prompt_text: str, seed: int | None = None) -> dict:
    """
    Call GPT-4o-mini once, retrying on transient failures with exponential backoff.

    Parameters
    ----------
    client : openai.OpenAI
        An initialised OpenAI client.
    prompt_text : str
        The user prompt to send.
    seed : int | None
        Optional seed for best-effort reproducibility (OpenAI does not
        guarantee identical outputs even with a fixed seed).

    Returns
    -------
    dict
        {
            "text": str,            # the model's reply text
            "prompt_tokens": int,
            "completion_tokens": int,
            "total_tokens": int,
            "model": str,
            "finish_reason": str,
        }

    Raises
    ------
    APICallError
        If all MAX_RETRIES attempts fail.
    """
    import openai  # Imported here so --dry-run never requires the package

    last_exception: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            kwargs = dict(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a knowledgeable assistant. Answer concisely "
                            "and factually. When asked to name a person, give "
                            "only the name(s) — no explanations unless asked."
                        ),
                    },
                    {"role": "user", "content": prompt_text},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            if seed is not None:
                kwargs["seed"] = seed

            response = client.chat.completions.create(**kwargs)

            choice = response.choices[0]
            usage  = response.usage

            return {
                "text":              choice.message.content or "",
                "prompt_tokens":     usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens":      usage.total_tokens if usage else 0,
                "model":             response.model,
                "finish_reason":     choice.finish_reason,
            }

        except openai.AuthenticationError as exc:
            # Invalid/expired key — retrying will never help, fail fast
            raise APICallError(
                f"OpenAI authentication failed: {exc}\n"
                f"Your OPENAI_API_KEY is invalid, expired, or revoked. "
                f"Generate a new one at https://platform.openai.com/api-keys"
            ) from exc

        except openai.RateLimitError as exc:
            last_exception = exc
            wait = BASE_BACKOFF_S * (2 ** (attempt - 1))
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            continue

        except (openai.APIConnectionError, openai.APITimeoutError) as exc:
            last_exception = exc
            wait = BASE_BACKOFF_S * (2 ** (attempt - 1))
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            continue

        except openai.APIError as exc:
            # Unexpected response format / server-side error — retry once
            last_exception = exc
            wait = BASE_BACKOFF_S * (2 ** (attempt - 1))
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            continue

    raise APICallError(
        f"All {MAX_RETRIES} attempts failed. Last error: {last_exception}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Cost tracking and logging
# ─────────────────────────────────────────────────────────────────────────────

def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Rough cost estimate in USD based on published GPT-4o-mini pricing."""
    input_cost  = (prompt_tokens     / 1_000_000) * PRICE_INPUT_PER_1M_USD
    output_cost = (completion_tokens / 1_000_000) * PRICE_OUTPUT_PER_1M_USD
    return input_cost + output_cost


def append_cost_log(line: str) -> None:
    """Append a single line to logs/gpt_cost_log.txt with a timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with COST_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"[{timestamp}] {line}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Main collection loop
# ─────────────────────────────────────────────────────────────────────────────

def run_collection(
    prompt_file: Path = PROMPT_MATRIX_PATH,
    n_runs: int = DEFAULT_N_RUNS,
    dry_run: bool = False,
) -> dict:
    """
    Execute the full collection loop across all prompts and runs.

    Returns
    -------
    dict
        Summary statistics for the run (see final print block for fields).
    """
    prompts = load_prompts(prompt_file)
    n_prompts = len(prompts)

    print(f"\nLoaded {n_prompts} prompts from {prompt_file}")
    print(f"Target: {n_prompts} prompts × {n_runs} runs = {n_prompts * n_runs} total generations\n")

    if dry_run:
        print("=" * 60)
        print("  DRY RUN — no API calls will be made")
        print("=" * 60)

    client = None if dry_run else _get_openai_client()

    total_calls          = 0   # Actual API calls made (excludes cache hits)
    total_cached         = 0   # Runs served from local cache
    total_errors         = 0
    total_prompt_tokens  = 0
    total_completion_tok = 0
    total_cost_usd       = 0.0

    overall_start = time.time()

    # Outer progress bar over prompts, with a postfix showing prompt/run position
    prompt_bar = tqdm(
        enumerate(prompts, start=1),
        total=n_prompts,
        desc="GPT-4o-mini",
        unit="prompt",
        dynamic_ncols=True,
    )

    for prompt_idx, prompt in prompt_bar:
        prompt_id   = prompt["prompt_id"]
        prompt_text = prompt["text"]

        for run_idx in range(1, n_runs + 1):
            prompt_bar.set_description(
                f"GPT-4o-mini | Prompt {prompt_idx}/{n_prompts} | Run {run_idx}/{n_runs}"
            )

            # ── Cache check ──────────────────────────────────────────────────
            if is_cached(prompt_id, run_idx):
                total_cached += 1
                continue

            if dry_run:
                # Just report what WOULD happen — no file written, no API call
                total_calls += 1
                continue

            # ── Real API call ────────────────────────────────────────────────
            seed = None
            if cfg is not None:
                seed = cfg.SEED + hash(f"{prompt_id}_{run_idx}") % 100_000

            try:
                result = call_gpt_with_retry(client, prompt_text, seed=seed)
                had_error = False
            except APICallError as exc:
                tqdm.write(f"  [ERROR] {prompt_id} run {run_idx}: {exc}")
                result = {
                    "text": "", "prompt_tokens": 0, "completion_tokens": 0,
                    "total_tokens": 0, "model": MODEL_NAME, "finish_reason": "error",
                }
                had_error = True
                total_errors += 1

            record = {
                "prompt_id":          prompt_id,
                "superlative":        prompt.get("superlative"),
                "domain":             prompt.get("domain"),
                "framing":            prompt.get("framing"),
                "prompt_text":        prompt_text,
                "run_idx":            run_idx,
                "model":              MODEL_NAME,
                "temperature":        TEMPERATURE,
                "seed":               seed,
                "response_text":      result["text"],
                "prompt_tokens":      result["prompt_tokens"],
                "completion_tokens":  result["completion_tokens"],
                "total_tokens":       result["total_tokens"],
                "finish_reason":      result["finish_reason"],
                "error":              had_error,
                "timestamp":          datetime.utcnow().isoformat(),
            }
            save_response(prompt_id, run_idx, record)

            total_calls          += 1
            total_prompt_tokens  += result["prompt_tokens"]
            total_completion_tok += result["completion_tokens"]
            call_cost = estimate_cost_usd(result["prompt_tokens"], result["completion_tokens"])
            total_cost_usd += call_cost

            # Log running cost every call so progress is visible even if interrupted
            append_cost_log(
                f"{prompt_id} run{run_idx:02d} | "
                f"tokens(in={result['prompt_tokens']},out={result['completion_tokens']}) | "
                f"cost=${call_cost:.6f} | running_total=${total_cost_usd:.4f}"
            )

            # Small polite delay to avoid bursting rate limits
            time.sleep(0.2)

    elapsed = time.time() - overall_start

    # ── Final summary ────────────────────────────────────────────────────────
    total_tokens   = total_prompt_tokens + total_completion_tok
    cost_gbp       = total_cost_usd * USD_TO_GBP
    total_expected = n_prompts * n_runs

    summary = {
        "total_prompts":        n_prompts,
        "total_expected_runs":  total_expected,
        "api_calls_made":       total_calls,
        "served_from_cache":    total_cached,
        "errors":               total_errors,
        "total_prompt_tokens":  total_prompt_tokens,
        "total_completion_tokens": total_completion_tok,
        "total_tokens":         total_tokens,
        "estimated_cost_usd":   round(total_cost_usd, 4),
        "estimated_cost_gbp":   round(cost_gbp, 4),
        "elapsed_seconds":      round(elapsed, 1),
    }

    print("\n" + "=" * 60)
    print("  COLLECTION SUMMARY" + ("  (DRY RUN)" if dry_run else ""))
    print("=" * 60)
    print(f"  Total prompts             : {summary['total_prompts']}")
    print(f"  Expected total runs       : {summary['total_expected_runs']}")
    print(f"  API calls made            : {summary['api_calls_made']}")
    print(f"  Served from cache         : {summary['served_from_cache']}")
    print(f"  Errors                    : {summary['errors']}")
    print(f"  Total tokens used         : {summary['total_tokens']:,} "
          f"(prompt: {summary['total_prompt_tokens']:,}, "
          f"completion: {summary['total_completion_tokens']:,})")
    print(f"  Estimated cost            : ${summary['estimated_cost_usd']:.4f} "
          f"(~£{summary['estimated_cost_gbp']:.4f})")
    print(f"  Elapsed time              : {summary['elapsed_seconds']:.1f}s")
    print("=" * 60)

    if not dry_run:
        append_cost_log(
            f"=== RUN COMPLETE === calls={total_calls} cached={total_cached} "
            f"errors={total_errors} total_tokens={total_tokens} "
            f"cost_usd=${total_cost_usd:.4f} cost_gbp=£{cost_gbp:.4f}"
        )
        print(f"\n  Full cost log written to: {COST_LOG_PATH}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2.1 — GPT-4o-mini data collection (60 prompts × 20 runs).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python collect_gpt.py
  python collect_gpt.py --dry-run
  python collect_gpt.py --runs 5
  python collect_gpt.py --prompt-file data\\processed\\prompt_matrix.json
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the collection plan without making any API calls or spending money.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_N_RUNS,
        help=f"Number of runs per prompt (default: {DEFAULT_N_RUNS}).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=PROMPT_MATRIX_PATH,
        help=f"Path to prompt_matrix.json (default: {PROMPT_MATRIX_PATH}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    try:
        run_collection(
            prompt_file=args.prompt_file,
            n_runs=args.runs,
            dry_run=args.dry_run,
        )
    except FileNotFoundError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
    except EnvironmentError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
    except ImportError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n[INTERRUPTED] Collection stopped by user. "
              "Already-saved responses are cached — re-run to resume.")
        sys.exit(130)
