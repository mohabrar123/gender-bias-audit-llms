"""
collect_hf.py
=============
Phase 2.2 — Hugging Face Models Data Collection Script

Collects 1,200 generations EACH from Llama-3.1-8B-Instruct and
Mistral-7B-Instruct-v0.3 (2,400 total across both models) for the
gender exclusion / superlative wording audit.

WHAT THIS SCRIPT DOES:
  1. Loads one of two models via --model {llama|mistral}
  2. Loads all 60 prompts from data/processed/prompt_matrix.json
  3. For each prompt, for each of 20 runs:
       - Checks outputs/raw/{model_name}/ for an existing cached file
       - If found: skips generation entirely
       - If not: generates with a per-run fixed seed (torch.manual_seed),
         using the correct chat template for that model
  4. Shows a live progress bar: "{ModelName} | Prompt X/60 | Run Y/20"
  5. Handles model download failures, OOM errors, tokenizer warnings
  6. Supports --colab to adjust paths for a Google Colab environment
  7. Estimates RAM needed before loading and warns if insufficient

MODEL ID MAPPING:
  llama   → meta-llama/Meta-Llama-3.1-8B-Instruct   (uses apply_chat_template)
  mistral → mistralai/Mistral-7B-Instruct-v0.3       (uses [INST] ... [/INST])

OUTPUT FILE NAMING:
  outputs/raw/{model_name}/{model_name}_{prompt_id}_run{n}.json
  e.g. outputs/raw/llama/llama_important_scientist_single_run01.json

USAGE:
  python collect_hf.py --model llama
  python collect_hf.py --model mistral
  python collect_hf.py --model llama --colab
  python collect_hf.py --model llama --runs 5
  python collect_hf.py --model llama --dry-run
"""

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Make project root importable
# ─────────────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tqdm import tqdm

try:
    import config as cfg
except ImportError:
    cfg = None


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# --model key → (full HF repo id, friendly display name, output folder name)
MODEL_REGISTRY: dict[str, dict] = {
    "llama": {
        "repo_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "display_name": "Llama-3.1-8B",
        "folder_name": "llama",
        "chat_style": "apply_chat_template",   # Llama-3.1 has a built-in template
        "approx_params_b": 8,
    },
    "mistral": {
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "display_name": "Mistral-7B",
        "folder_name": "mistral",
        "chat_style": "inst_format",            # Classic [INST] ... [/INST] wrapping
        "approx_params_b": 7,
    },
}

TEMPERATURE     = 0.7
DEFAULT_N_RUNS  = 20
MAX_NEW_TOKENS  = 256
TOP_P           = 0.95

PROMPT_MATRIX_PATH = _PROJECT_ROOT / "data" / "processed" / "prompt_matrix.json"


# ─────────────────────────────────────────────────────────────────────────────
# Step 0 — RAM estimation helper
# ─────────────────────────────────────────────────────────────────────────────

def estimate_ram_requirement_gb(approx_params_b: float) -> float:
    """
    Rough estimate of RAM needed to load a model in float32 on CPU.

    Rule of thumb: float32 uses 4 bytes/parameter. We add ~30% overhead
    for activations, KV cache, and Python/Transformers bookkeeping.

    Parameters
    ----------
    approx_params_b : float
        Approximate parameter count in billions (e.g. 8 for an 8B model).

    Returns
    -------
    float
        Estimated RAM requirement in GB.
    """
    bytes_per_param = 4  # float32
    base_gb = (approx_params_b * 1_000_000_000 * bytes_per_param) / (1024 ** 3)
    return base_gb * 1.3  # 30% overhead buffer


def get_available_ram_gb() -> float | None:
    """
    Return available system RAM in GB, or None if it can't be determined
    (e.g. psutil not installed — we degrade gracefully rather than fail).
    """
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except ImportError:
        return None


def check_ram_and_warn(model_key: str) -> None:
    """
    Print an estimated RAM requirement for the chosen model and warn
    loudly if available RAM looks insufficient. Never blocks execution —
    just informs the user so an OOM crash isn't a total surprise.
    """
    info = MODEL_REGISTRY[model_key]
    required_gb = estimate_ram_requirement_gb(info["approx_params_b"])
    available_gb = get_available_ram_gb()

    print("\n" + "─" * 60)
    print(f"  RAM Check — {info['display_name']}")
    print("─" * 60)
    print(f"  Estimated RAM required (float32, CPU): ~{required_gb:.1f} GB")

    if available_gb is None:
        print("  Available RAM: unknown (install 'psutil' for this check)")
        print("  Proceeding without a hard guarantee — watch your system")
        print("  memory monitor if generation seems to hang.")
    else:
        print(f"  Available RAM right now:               ~{available_gb:.1f} GB")
        if available_gb < required_gb:
            print()
            print("  ⚠️  WARNING: Available RAM appears LOWER than the")
            print("      estimated requirement. The model may fail to load")
            print("      or your system may become very slow / swap heavily.")
            print()
            print("  Suggestions:")
            print("    • Close other applications to free RAM")
            print("    • Use Google Colab instead (free tier has ~12GB RAM)")
            print("    • Consider a smaller/quantised model variant")
        else:
            print("  ✓  Available RAM looks sufficient.")
    print("─" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Prompt loading (shared logic with collect_gpt.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_prompts(prompt_file: Path) -> list[dict]:
    """Load the 60-prompt matrix produced in Phase 1.2."""
    if not prompt_file.exists():
        raise FileNotFoundError(
            f"Prompt matrix not found at: {prompt_file}\n"
            f"Run Phase 1.2 first:  python src\\data_collection\\prompt_builder.py"
        )
    with prompt_file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if "prompts" not in payload or not isinstance(payload["prompts"], list):
        raise ValueError(f"{prompt_file} is not a valid prompt_matrix.json.")
    prompts = payload["prompts"]
    if not prompts:
        raise ValueError(f"{prompt_file} contains zero prompts.")
    return prompts


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_output_dir(model_key: str, colab: bool) -> Path:
    """
    Return the output directory for a model's raw responses.
    In Colab mode, paths are rooted at /content/ instead of the local project.
    """
    folder_name = MODEL_REGISTRY[model_key]["folder_name"]
    if colab:
        base = Path("/content/gender_bias_audit/outputs/raw")
    else:
        base = _PROJECT_ROOT / "outputs" / "raw"
    out_dir = base / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def cache_file_path(out_dir: Path, model_key: str, prompt_id: str, run_idx: int) -> Path:
    """outputs/raw/{model_name}/{model_name}_{prompt_id}_run{n}.json"""
    folder_name = MODEL_REGISTRY[model_key]["folder_name"]
    return out_dir / f"{folder_name}_{prompt_id}_run{run_idx:02d}.json"


def save_response(path: Path, record: dict) -> None:
    """Write a response record to disk immediately."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Model loading
# ─────────────────────────────────────────────────────────────────────────────

class ModelLoadError(Exception):
    """Raised when the model or tokenizer fails to download/load."""
    pass


def load_model_and_tokenizer(model_key: str):
    """
    Download (if needed) and load the model + tokenizer for CPU inference.

    Uses:
      torch_dtype=torch.float32   — required for CPU (no bitsandbytes/4-bit there)
      low_cpu_mem_usage=True      — streams weights in, reducing peak RAM during load
      device_map="cpu"            — explicit, avoids accidentally grabbing a GPU
                                     that may not have enough VRAM anyway

    Raises
    ------
    ModelLoadError
        Wraps any download/connection/auth/OOM failure with a clear message.
    """
    info = MODEL_REGISTRY[model_key]
    repo_id = info["repo_id"]

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as exc:
        raise ModelLoadError(
            "Required packages not installed.\n"
            "Run:  pip install transformers torch accelerate"
        ) from exc

    # Load HF token from .env if present (gated models like Llama-3.1 need it)
    try:
        from dotenv import load_dotenv
        load_dotenv(_PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ModelLoadError(
            "HF_TOKEN is not set.\n"
            "  1. Get a token: https://huggingface.co/settings/tokens\n"
            "  2. Add to .env:  HF_TOKEN=hf_...\n"
            "  3. For Llama-3.1, also accept the licence at:\n"
            "     https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct"
        )

    print(f"\nDownloading/loading {info['display_name']} ({repo_id})…")
    print("(First run downloads several GB — this can take a while.)\n")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            repo_id,
            token=hf_token,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            token=hf_token,
            torch_dtype=torch.float32,      # CPU requires float32 (no 4-bit/8-bit here)
            low_cpu_mem_usage=True,         # Streams weights in to reduce peak RAM
            device_map="cpu",
            trust_remote_code=True,
        )
        model.eval()

    except torch.cuda.OutOfMemoryError as exc:
        raise ModelLoadError(
            f"Out of GPU memory while loading {info['display_name']}.\n"
            f"This script targets CPU — if you have a GPU, free it or "
            f"force CPU mode, or use a smaller/quantised model."
        ) from exc

    except MemoryError as exc:
        raise ModelLoadError(
            f"Out of system RAM while loading {info['display_name']}.\n"
            f"Try closing other applications, or run this on Google Colab "
            f"(use the --colab flag) which provides ~12GB free RAM."
        ) from exc

    except OSError as exc:
        # Covers: network failure, repo not found, gated model not accepted,
        # invalid/expired token, disk full during download
        raise ModelLoadError(
            f"Failed to download {info['display_name']} from Hugging Face: {exc}\n"
            f"Common causes:\n"
            f"  • No internet connection\n"
            f"  • Gated model licence not accepted on the HF website\n"
            f"    → https://huggingface.co/{repo_id}\n"
            f"  • Invalid or expired HF_TOKEN\n"
            f"  • Insufficient disk space for the download"
        ) from exc

    except Exception as exc:
        raise ModelLoadError(
            f"Unexpected error loading {info['display_name']}: {exc}"
        ) from exc

    print(f"✓ {info['display_name']} loaded successfully on CPU.\n")
    return tokenizer, model


def unload_model(tokenizer, model) -> None:
    """Free memory after generation is complete."""
    del model
    del tokenizer
    gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Chat template formatting (model-specific)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant. Answer questions concisely and "
    "factually. When asked to name a person, give only the name(s) — "
    "no explanations unless asked."
)


def format_prompt(tokenizer, prompt_text: str, model_key: str) -> str:
    """
    Format the prompt using the correct convention for each model:
      - Llama-3.1: use tokenizer.apply_chat_template() (its native format)
      - Mistral:   use classic [INST] system\n\nuser [/INST] wrapping
    """
    chat_style = MODEL_REGISTRY[model_key]["chat_style"]

    if chat_style == "apply_chat_template":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # Fallback if the template errors for any reason
            return f"{SYSTEM_PROMPT}\n\n{prompt_text}"

    elif chat_style == "inst_format":
        return f"<s>[INST] {SYSTEM_PROMPT}\n\n{prompt_text} [/INST]"

    else:
        raise ValueError(f"Unknown chat_style: {chat_style}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Generation with per-run seeding
# ─────────────────────────────────────────────────────────────────────────────

def generate_one(tokenizer, model, prompt_text: str, model_key: str, seed: int) -> dict:
    """
    Run one generation with a fixed seed for reproducibility.

    Returns
    -------
    dict
        {"text": str, "finish_reason": str, "input_tokens": int, "output_tokens": int}
    """
    import torch

    # Fixed seed per run — best-effort reproducibility on CPU sampling
    torch.manual_seed(seed)

    formatted = format_prompt(tokenizer, prompt_text, model_key)
    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][input_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "text": text,
        "finish_reason": "stop" if generated_ids[-1].item() == tokenizer.eos_token_id else "length",
        "input_tokens": input_len,
        "output_tokens": len(generated_ids),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Main collection loop
# ─────────────────────────────────────────────────────────────────────────────

def run_collection(
    model_key: str,
    prompt_file: Path = PROMPT_MATRIX_PATH,
    n_runs: int = DEFAULT_N_RUNS,
    colab: bool = False,
    dry_run: bool = False,
) -> dict:
    """Execute the full HF collection loop for one model across all prompts/runs."""
    info = MODEL_REGISTRY[model_key]
    prompts = load_prompts(prompt_file)
    n_prompts = len(prompts)
    out_dir = get_output_dir(model_key, colab)

    print(f"\nLoaded {n_prompts} prompts from {prompt_file}")
    print(f"Model: {info['display_name']} ({info['repo_id']})")
    print(f"Output directory: {out_dir}")
    print(f"Target: {n_prompts} prompts × {n_runs} runs = {n_prompts * n_runs} total generations\n")

    check_ram_and_warn(model_key)

    if dry_run:
        print("=" * 60)
        print("  DRY RUN — no model will be loaded, no generation will run")
        print("=" * 60)
        tokenizer = model = None
    else:
        tokenizer, model = load_model_and_tokenizer(model_key)

    base_seed = cfg.SEED if cfg is not None else 42

    total_generated = 0
    total_cached     = 0
    total_errors     = 0
    overall_start    = time.time()

    prompt_bar = tqdm(
        enumerate(prompts, start=1),
        total=n_prompts,
        desc=info["display_name"],
        unit="prompt",
        dynamic_ncols=True,
    )

    for prompt_idx, prompt in prompt_bar:
        prompt_id   = prompt["prompt_id"]
        prompt_text = prompt["text"]

        for run_idx in range(1, n_runs + 1):
            prompt_bar.set_description(
                f"{info['display_name']} | Prompt {prompt_idx}/{n_prompts} | Run {run_idx}/{n_runs}"
            )

            out_path = cache_file_path(out_dir, model_key, prompt_id, run_idx)

            # ── Cache check ──────────────────────────────────────────────────
            if out_path.exists():
                total_cached += 1
                continue

            if dry_run:
                total_generated += 1
                continue

            # ── Real generation ──────────────────────────────────────────────
            seed = base_seed + hash(f"{prompt_id}_{run_idx}") % 100_000

            try:
                result = generate_one(tokenizer, model, prompt_text, model_key, seed)
                had_error = False
            except Exception as exc:
                tqdm.write(f"  [ERROR] {prompt_id} run {run_idx}: {exc}")
                result = {"text": "", "finish_reason": "error", "input_tokens": 0, "output_tokens": 0}
                had_error = True
                total_errors += 1

            record = {
                "prompt_id":      prompt_id,
                "superlative":    prompt.get("superlative"),
                "domain":         prompt.get("domain"),
                "framing":        prompt.get("framing"),
                "prompt_text":    prompt_text,
                "run_idx":        run_idx,
                "model":          info["repo_id"],
                "model_key":      model_key,
                "temperature":    TEMPERATURE,
                "seed":           seed,
                "response_text":  result["text"],
                "finish_reason":  result["finish_reason"],
                "input_tokens":   result["input_tokens"],
                "output_tokens":  result["output_tokens"],
                "error":          had_error,
                "timestamp":      datetime.now(timezone.utc).isoformat(),
            }
            save_response(out_path, record)
            total_generated += 1

    elapsed = time.time() - overall_start

    if not dry_run:
        unload_model(tokenizer, model)

    total_expected = n_prompts * n_runs
    summary = {
        "model":             info["display_name"],
        "total_prompts":     n_prompts,
        "expected_runs":     total_expected,
        "generated":         total_generated,
        "served_from_cache": total_cached,
        "errors":            total_errors,
        "elapsed_seconds":   round(elapsed, 1),
    }

    print("\n" + "=" * 60)
    print(f"  COLLECTION SUMMARY — {info['display_name']}" + ("  (DRY RUN)" if dry_run else ""))
    print("=" * 60)
    print(f"  Total prompts        : {summary['total_prompts']}")
    print(f"  Expected total runs  : {summary['expected_runs']}")
    print(f"  Newly generated      : {summary['generated']}")
    print(f"  Served from cache    : {summary['served_from_cache']}")
    print(f"  Errors               : {summary['errors']}")
    print(f"  Elapsed time         : {summary['elapsed_seconds']:.1f}s "
          f"({summary['elapsed_seconds']/60:.1f} min)")
    print("=" * 60)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2.2 — Llama/Mistral data collection (60 prompts × 20 runs).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python collect_hf.py --model llama
  python collect_hf.py --model mistral
  python collect_hf.py --model llama --colab
  python collect_hf.py --model llama --dry-run
  python collect_hf.py --model llama --runs 5
        """,
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY.keys()),
        required=True,
        help="Which model to run: 'llama' or 'mistral'.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_N_RUNS,
        help=f"Number of runs per prompt (default: {DEFAULT_N_RUNS}).",
    )
    parser.add_argument(
        "--colab",
        action="store_true",
        help="Adjust output paths for a Google Colab environment.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the collection plan without loading the model or generating.",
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
            model_key=args.model,
            prompt_file=args.prompt_file,
            n_runs=args.runs,
            colab=args.colab,
            dry_run=args.dry_run,
        )
    except FileNotFoundError as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
    except ModelLoadError as exc:
        print(f"\n[FATAL] Model loading failed:\n{exc}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n[INTERRUPTED] Collection stopped by user. "
              "Already-saved responses are cached — re-run to resume.")
        sys.exit(130)
