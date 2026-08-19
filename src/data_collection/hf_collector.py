"""
src/data_collection/hf_collector.py
=====================================
Samples Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 locally via
the Hugging Face Transformers library.

Design decisions:
  • Models are loaded once per session (lazy, on first call).
  • 4-bit quantisation (bitsandbytes) is used automatically when a GPU is
    available, enabling Colab T4 inference; falls back to CPU float32.
  • Cache-first: already-completed keys are skipped.
  • Temperature sampling at 0.7 with top_p=0.95 (matches config.py).
  • Each model is fully unloaded from GPU memory after its collection run
    to free VRAM before the next model loads.

Usage:
    python src/data_collection/hf_collector.py --model llama
    python src/data_collection/hf_collector.py --model mistral
    # or import run_hf_collection() from run_collection.py
"""

import gc
import sys
import time
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tqdm import tqdm

import config as cfg
from src.data_collection.prompt_builder import build_prompt_matrix
from src.utils.cache import CacheWriter, load_completed_keys, make_key
from src.utils.logger import get_logger
from src.utils.name_parser import parse_names

log = get_logger(__name__)

# ── Lazy model registry ───────────────────────────────────────────────────────
# Stores {"llama": (tokenizer, model), "mistral": (tokenizer, model)}
_loaded_models: dict = {}


def _detect_device() -> str:
    """Return 'cuda' if GPU is available, else 'cpu'."""
    try:
        import torch
        if torch.cuda.is_available():
            log.info("GPU detected: %s", torch.cuda.get_device_name(0))
            return "cuda"
    except ImportError:
        pass
    log.info("No GPU detected — using CPU (inference will be slow).")
    return "cpu"


def _load_model(model_key: str):
    """
    Load and cache a HuggingFace model+tokenizer pair.
    Uses 4-bit quantisation on GPU, float32 on CPU.
    """
    if model_key in _loaded_models:
        return _loaded_models[model_key]

    model_info = cfg.MODELS[model_key]
    repo_id    = model_info["api_id"]
    device     = _detect_device()

    log.info("Loading %s from HuggingFace (%s)…", model_info["label"], repo_id)

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(
            "transformers / torch not installed. "
            "Run: pip install transformers torch accelerate bitsandbytes"
        ) from exc

    hf_token = cfg.HF_TOKEN
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN is not set. Add it to your .env file.\n"
            "Get a token at: https://huggingface.co/settings/tokens"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        token=hf_token,
        trust_remote_code=True,
    )
    # Ensure pad token is set (required for batched generation)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model loading strategy ────────────────────────────────────────────────
    if device == "cuda":
        # 4-bit NF4 quantisation — fits 8B and 7B models on a 15GB T4
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            token=hf_token,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        # CPU fallback — no quantisation (bitsandbytes requires CUDA)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            token=hf_token,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )

    model.eval()
    log.info(
        "%s loaded successfully on %s.",
        model_info["label"],
        device.upper(),
    )

    _loaded_models[model_key] = (tokenizer, model)
    return _loaded_models[model_key]


def _unload_model(model_key: str) -> None:
    """
    Delete model from memory and clear GPU cache.
    Call this after finishing a model's collection run.
    """
    if model_key not in _loaded_models:
        return
    tokenizer, model = _loaded_models.pop(model_key)
    del model
    del tokenizer
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    log.info("Unloaded model '%s' from memory.", model_key)


def _build_chat_prompt(tokenizer, prompt_text: str, model_key: str) -> str:
    """
    Format the prompt using the model's chat template if available,
    otherwise fall back to a simple [INST] ... [/INST] format.
    """
    messages = [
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
    ]

    # Try the model's built-in chat template
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    # Fallback for Mistral-style models
    system = messages[0]["content"]
    user   = messages[1]["content"]
    return f"<s>[INST] {system}\n\n{user} [/INST]"


def _generate_one(tokenizer, model, prompt_text: str, model_key: str) -> str:
    """
    Run one forward pass and return the generated text (new tokens only).
    """
    import torch

    formatted = _build_chat_prompt(tokenizer, prompt_text, model_key)
    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=cfg.HF_MAX_NEW_TOKENS,
            do_sample=cfg.HF_DO_SAMPLE,
            temperature=cfg.HF_TEMPERATURE,
            top_p=cfg.HF_TOP_P,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (exclude the input prompt)
    input_length  = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][input_length:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ── Main collection function ─────────────────────────────────────────────────

def run_hf_collection(model_key: str, dry_run: bool = False) -> int:
    """
    Run data collection for a single HuggingFace model.

    Parameters
    ----------
    model_key : str
        One of "llama" or "mistral".
    dry_run : bool
        If True, skip actual generation (prints what would run).

    Returns
    -------
    int
        Number of new records written to cache.
    """
    if model_key not in ("llama", "mistral"):
        raise ValueError(f"model_key must be 'llama' or 'mistral', got: {model_key!r}")

    prompts   = build_prompt_matrix()
    done_keys = load_completed_keys(model_key)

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
    model_label  = cfg.MODELS[model_key]["label"]

    log.info(
        "%s collection: %d/%d already cached — %d remaining.",
        model_label,
        total_needed - len(todo),
        total_needed,
        len(todo),
    )

    if not todo:
        log.info("%s collection complete — nothing new to generate.", model_label)
        return 0

    if dry_run:
        log.info("[DRY RUN] Would generate %d samples for %s.", len(todo), model_label)
        return 0

    # Load model (heavy operation — only done once per session)
    tokenizer, model = _load_model(model_key)

    new_written = 0
    errors      = 0

    colour_map = {"llama": "blue", "mistral": "magenta"}

    with CacheWriter(model_key) as cw:
        pbar = tqdm(
            todo,
            desc=model_label,
            unit="gen",
            dynamic_ncols=True,
            colour=colour_map.get(model_key, "white"),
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
                    "sup":    prompt["superlative"],
                    "domain": prompt["domain"],
                    "frame":  prompt["framing"],
                    "s":      sample_idx,
                }
            )

            try:
                raw_text = _generate_one(tokenizer, model, prompt["text"], model_key)
                had_error = False
            except Exception as exc:
                log.error(
                    "%s generation failed for key %s: %s",
                    model_label, key, exc
                )
                raw_text  = ""
                had_error = True
                errors   += 1

            parsed_names = parse_names(raw_text, framing=prompt["framing"])

            record = {
                "_key":        key,
                "model_key":   model_key,
                "model_label": model_label,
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
                "error":       had_error,
            }
            cw.write(record)
            new_written += 1

    # Free VRAM / RAM for the next model
    _unload_model(model_key)

    log.info(
        "%s collection finished. New records: %d. Errors: %d.",
        model_label,
        new_written,
        errors,
    )
    return new_written


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect HuggingFace model responses.")
    parser.add_argument(
        "--model",
        choices=["llama", "mistral"],
        required=True,
        help="Which model to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be generated without running inference.",
    )
    args = parser.parse_args()
    run_hf_collection(model_key=args.model, dry_run=args.dry_run)
