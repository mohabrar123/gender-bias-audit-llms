"""
src/utils/cache.py
==================
JSONL-based local cache for LLM responses.

Design goals:
  • Each record is one JSON object per line (JSONL).
  • Deduplication key = (model_key, superlative, domain, framing, sample_idx).
  • Thread-safe append — write one record at a time, flush immediately.
  • load_cache() returns a set of already-completed keys so the collector
    can skip them without re-querying the API.

Usage:
    from src.utils.cache import CacheWriter, load_completed_keys

    done = load_completed_keys("gpt")
    with CacheWriter("gpt") as cw:
        for record in new_records:
            if record["_key"] not in done:
                cw.write(record)
"""

import json
from pathlib import Path
from typing import Any, Iterator

from src.utils.logger import get_logger

log = get_logger(__name__)

# Project root resolution
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CACHE_DIR = _PROJECT_ROOT / "data" / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Key helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_key(
    model_key: str,
    superlative: str,
    domain: str,
    framing: str,
    sample_idx: int,
) -> str:
    """Return a deterministic string key for one generation."""
    return f"{model_key}|{superlative}|{domain}|{framing}|{sample_idx}"


def _cache_path(model_key: str) -> Path:
    return _CACHE_DIR / f"raw_{model_key}.jsonl"


# ─────────────────────────────────────────────────────────────────────────────
# Reading
# ─────────────────────────────────────────────────────────────────────────────

def iter_cache(model_key: str) -> Iterator[dict]:
    """Yield every JSON record from a model's cache file."""
    path = _cache_path(model_key)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("Skipping malformed JSON on line %d of %s: %s", lineno, path.name, exc)


def load_completed_keys(model_key: str) -> set[str]:
    """
    Return the set of cache keys already written for this model.
    Used by collectors to skip prompts that were already sampled.
    """
    keys: set[str] = set()
    for record in iter_cache(model_key):
        k = record.get("_key")
        if k:
            keys.add(k)
    log.debug("Loaded %d completed keys for model '%s'", len(keys), model_key)
    return keys


def load_all_records(model_key: str) -> list[dict]:
    """Return all cached records for a model as a list."""
    return list(iter_cache(model_key))


# ─────────────────────────────────────────────────────────────────────────────
# Writing
# ─────────────────────────────────────────────────────────────────────────────

class CacheWriter:
    """
    Context manager that opens a model's JSONL cache in append mode.

    Example:
        with CacheWriter("gpt") as cw:
            cw.write({"_key": "gpt|important|scientist|single|0", ...})
    """

    def __init__(self, model_key: str):
        self._path = _cache_path(model_key)
        self._model_key = model_key
        self._fh = None
        self._written = 0

    def __enter__(self) -> "CacheWriter":
        self._fh = self._path.open("a", encoding="utf-8")
        log.debug("Opened cache for writing: %s", self._path)
        return self

    def write(self, record: dict[str, Any]) -> None:
        """Append one record to the JSONL file and flush immediately."""
        if self._fh is None:
            raise RuntimeError("CacheWriter used outside of context manager.")
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._written += 1

    def __exit__(self, *_) -> None:
        if self._fh:
            self._fh.close()
        log.debug(
            "Closed cache '%s' — wrote %d new records.",
            self._model_key,
            self._written,
        )
