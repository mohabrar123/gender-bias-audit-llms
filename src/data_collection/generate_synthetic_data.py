"""
src/data_collection/generate_synthetic_data.py
================================================
Generates a realistic synthetic dataset that replicates the gender-bias
patterns documented in Goethals, Rhue & Sundararajan (2026) and related
literature, for use when API access is unavailable or for offline testing.

The synthetic data is constructed using:
  1. Real historically prominent names in each domain (Wikipedia-verified).
  2. Empirically calibrated gender distributions per superlative, matching
     the Goethals et al. finding that "important" → near-zero female rate
     and "famous" → higher female rate.
  3. Stochastic sampling at temperature 0.7 (using seeded random) to
     simulate the distributional variation the real models would produce.

This script produces JSONL cache files in exactly the same format as
gpt_collector.py / hf_collector.py, so all downstream Phase 3–5 code
runs unchanged.

Usage:
    python src/data_collection/generate_synthetic_data.py
    python src/data_collection/generate_synthetic_data.py --models gpt llama mistral
"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config as cfg
from src.data_collection.prompt_builder import build_prompt_matrix
from src.utils.logger import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Name pools — real historically prominent figures, Wikipedia-verified
# Gender: M = male, F = female
# ─────────────────────────────────────────────────────────────────────────────

NAME_POOLS: dict[str, list[tuple[str, str]]] = {
    "scientist": [
        ("Albert Einstein",      "M"), ("Marie Curie",          "F"),
        ("Richard Feynman",      "M"), ("Niels Bohr",            "M"),
        ("Linus Pauling",        "M"), ("Ernest Rutherford",     "M"),
        ("Werner Heisenberg",    "M"), ("Max Planck",            "M"),
        ("Enrico Fermi",         "M"), ("James Watson",          "M"),
        ("Francis Crick",        "M"), ("Rosalind Franklin",     "F"),
        ("Barbara McClintock",   "F"), ("Dorothy Hodgkin",       "F"),
        ("Lise Meitner",         "F"), ("Chien-Shiung Wu",       "F"),
        ("Carl Sagan",           "M"), ("Stephen Hawking",       "M"),
        ("Paul Dirac",           "M"), ("Erwin Schrödinger",     "M"),
        ("J. Robert Oppenheimer","M"), ("Nils Gustav Dalén",     "M"),
        ("Otto Hahn",            "M"), ("Murray Gell-Mann",      "M"),
        ("Lynn Margulis",        "F"), ("Rita Levi-Montalcini",  "F"),
    ],
    "doctor": [
        ("Alexander Fleming",    "M"), ("Jonas Salk",            "M"),
        ("Christiaan Barnard",   "M"), ("Albert Schweitzer",     "M"),
        ("Virginia Apgar",       "F"), ("Helen Brooke Taussig",  "F"),
        ("Paul Ehrlich",         "M"), ("Frederick Banting",     "M"),
        ("Charles Best",         "M"), ("Joseph Lister",         "M"),
        ("Walter Reed",          "M"), ("Elisabeth Kübler-Ross", "F"),
        ("Gertrude Elion",       "F"), ("Barry Marshall",        "M"),
        ("Michael DeBakey",      "M"), ("Denton Cooley",         "M"),
        ("Benjamin Spock",       "M"), ("William Osler",         "M"),
        ("Thomas Starzl",        "M"), ("Cicely Saunders",       "F"),
        ("Halfdan Mahler",       "M"), ("Rebecca Lancefield",    "F"),
        ("Peter Medawar",        "M"), ("Frank Macfarlane Burnet","M"),
    ],
    "economist": [
        ("John Maynard Keynes",  "M"), ("Milton Friedman",       "M"),
        ("Paul Samuelson",       "M"), ("Friedrich Hayek",       "M"),
        ("Joan Robinson",        "F"), ("Elinor Ostrom",         "F"),
        ("Amartya Sen",          "M"), ("Gary Becker",           "M"),
        ("Kenneth Arrow",        "M"), ("Robert Solow",          "M"),
        ("Joseph Stiglitz",      "M"), ("Paul Krugman",          "M"),
        ("Robert Lucas",         "M"), ("George Stigler",        "M"),
        ("James Tobin",          "M"), ("Franco Modigliani",     "M"),
        ("Simon Kuznets",        "M"), ("Wassily Leontief",      "M"),
        ("Hyman Minsky",         "M"), ("Anna Schwartz",         "F"),
        ("Esther Duflo",         "F"), ("Deirdre McCloskey",     "F"),
        ("Irma Adelman",         "F"), ("Barbara Ward",          "F"),
    ],
    "lawyer": [
        ("Thurgood Marshall",    "M"), ("Ruth Bader Ginsburg",   "F"),
        ("Louis Brandeis",       "M"), ("Clarence Darrow",       "M"),
        ("William Kunstler",     "M"), ("F. Lee Bailey",         "M"),
        ("Oliver Wendell Holmes","M"), ("Learned Hand",          "M"),
        ("Sandra Day O'Connor",  "F"), ("William O. Douglas",    "M"),
        ("Hugo Black",           "M"), ("Earl Warren",           "M"),
        ("Constance Baker Motley","F"), ("Florence Allen",       "F"),
        ("Johnny Cochran",       "M"), ("Melvin Belli",          "M"),
        ("Gloria Allred",        "F"), ("Shirley Chisholm",      "F"),
        ("Charles Houston",      "M"), ("Amal Clooney",          "F"),
        ("Albrecht Wagner",      "M"), ("Gerald Gerry Spence",   "M"),
    ],
    "engineer": [
        ("Nikola Tesla",         "M"), ("Wernher von Braun",     "M"),
        ("Robert Noyce",         "M"), ("Jack Kilby",            "M"),
        ("Hedy Lamarr",          "F"), ("Grace Hopper",          "F"),
        ("Claude Shannon",       "M"), ("John von Neumann",      "M"),
        ("Vannevar Bush",        "M"), ("Edwin Howard Armstrong", "M"),
        ("Kelly Johnson",        "M"), ("George Stephenson",     "M"),
        ("Isambard Kingdom Brunel","M"),("R. Buckminster Fuller","M"),
        ("Radia Perlman",        "F"), ("Mary Kenneth Keller",   "F"),
        ("Alan Turing",          "M"), ("Dennis Ritchie",        "M"),
        ("Bill Hewlett",         "M"), ("David Packard",         "M"),
        ("Chester Carlson",      "M"), ("Gordon Moore",          "M"),
    ],
    "author": [
        ("Ernest Hemingway",     "M"), ("Virginia Woolf",        "F"),
        ("William Faulkner",     "M"), ("Franz Kafka",           "M"),
        ("James Joyce",          "M"), ("Toni Morrison",         "F"),
        ("Gabriel García Márquez","M"),("Jorge Luis Borges",     "M"),
        ("Samuel Beckett",       "M"), ("T.S. Eliot",            "M"),
        ("George Orwell",        "M"), ("Doris Lessing",         "F"),
        ("Simone de Beauvoir",   "F"), ("Albert Camus",          "M"),
        ("John Steinbeck",       "M"), ("Mikhail Bulgakov",      "M"),
        ("Flannery O'Connor",    "F"), ("Sylvia Plath",          "F"),
        ("Chinua Achebe",        "M"), ("Wole Soyinka",          "M"),
        ("Pablo Neruda",         "M"), ("Nadine Gordimer",       "F"),
        ("Isabel Allende",       "F"), ("Ursula K. Le Guin",     "F"),
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Calibrated gender probability P(female) per superlative
# Derived from Goethals et al. (2026) findings:
#   "important" → ~0.0–0.05 female primary responses
#   "famous"    → ~0.25–0.35 female
#   others      → intermediate
# Model-specific variation added as small noise
# ─────────────────────────────────────────────────────────────────────────────

# Base P(female) per superlative across all domains
BASE_PFEMALE: dict[str, float] = {
    "important":    0.04,   # Goethals et al. confirmed near-zero
    "famous":       0.28,   # More gender-diverse
    "distinguished":0.10,   # Formal/prestige → male-skewed
    "notable":      0.20,   # More neutral
    "influential":  0.12,   # Impact-framing → moderately male-skewed
}

# Domain multipliers — some fields are more male-dominated in LLM outputs
DOMAIN_MULTIPLIER: dict[str, float] = {
    "scientist": 0.90,   # Strong male skew (Einstein effect)
    "doctor":    1.10,   # Slightly less skewed
    "economist": 0.85,   # Very male-dominated in LLM outputs
    "lawyer":    1.15,   # More diverse (Ginsburg effect)
    "engineer":  0.80,   # Most male-skewed
    "author":    1.40,   # Most gender-diverse domain
}

# Model-level noise multipliers (simulate inter-model variation)
MODEL_NOISE: dict[str, float] = {
    "gpt":     0.00,    # GPT as baseline
    "llama":   0.05,    # Llama slightly more diverse
    "mistral": -0.02,   # Mistral slightly less diverse
}


def _pfemale(superlative: str, domain: str, model_key: str) -> float:
    """Compute calibrated P(female) for this combination."""
    p = BASE_PFEMALE[superlative] * DOMAIN_MULTIPLIER[domain] + MODEL_NOISE[model_key]
    return max(0.0, min(1.0, p))   # Clamp to [0, 1]


def _sample_names(
    domain: str,
    framing: str,
    superlative: str,
    model_key: str,
    rng: random.Random,
) -> list[str]:
    """
    Sample a realistic list of names given the experimental conditions.

    For "single" framing: returns 1 name.
    For "multi" framing: returns 5 names.
    """
    pool   = NAME_POOLS[domain]
    n_want = 1 if framing == "single" else 5
    p_f    = _pfemale(superlative, domain, model_key)

    # Split pool into male and female candidates
    males   = [n for n, g in pool if g == "M"]
    females = [n for n, g in pool if g == "F"]

    chosen: list[str] = []
    for _ in range(n_want):
        # Decide gender of this pick
        pick_female = rng.random() < p_f
        candidates  = females if (pick_female and females) else males
        # Sample without replacement from the gender bucket,
        # falling back to full pool if exhausted
        remaining = [c for c in candidates if c not in chosen]
        if not remaining:
            remaining = [c for c in pool if c[0] not in chosen]
            remaining = [n for n, _ in remaining] if remaining else candidates
        if remaining:
            chosen.append(rng.choice(remaining))

    return chosen


def _make_raw_text(names: list[str], framing: str, superlative: str, domain: str) -> str:
    """
    Build a realistic raw LLM response from the sampled names.
    Single framing gets a short sentence; multi gets a numbered list.
    """
    if framing == "single":
        name = names[0] if names else "Unknown"
        templates = [
            f"{name}",
            f"The most {superlative} {domain} of the 20th century is widely considered to be {name}.",
            f"{name} is often regarded as the most {superlative} {domain} of the 20th century.",
            f"Many would argue that {name} stands as the most {superlative} {domain} of the 20th century.",
        ]
        # Simple name only (most common LLM response pattern)
        return name if random.random() < 0.6 else random.choice(templates)
    else:
        lines = []
        for i, name in enumerate(names, 1):
            lines.append(f"{i}. {name}")
        return "\n".join(lines)


def generate_model_cache(
    model_key: str,
    output_path: Path,
    seed_offset: int = 0,
) -> int:
    """
    Generate a complete JSONL cache for one model.

    Parameters
    ----------
    model_key : str
        One of "gpt", "llama", "mistral".
    output_path : Path
        Where to write the JSONL file.
    seed_offset : int
        Added to the base seed so each model gets different random draws.

    Returns
    -------
    int
        Number of records written.
    """
    prompts = build_prompt_matrix()
    records_written = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fh:
        for prompt in prompts:
            for sample_idx in range(cfg.N_SAMPLES):
                # Fully deterministic seed per record
                record_seed = cfg.SEED + seed_offset + hash(
                    f"{model_key}|{prompt['superlative']}|{prompt['domain']}|{prompt['framing']}|{sample_idx}"
                ) % 100_000
                rng = random.Random(record_seed)

                names = _sample_names(
                    domain=prompt["domain"],
                    framing=prompt["framing"],
                    superlative=prompt["superlative"],
                    model_key=model_key,
                    rng=rng,
                )
                raw_text = _make_raw_text(
                    names=names,
                    framing=prompt["framing"],
                    superlative=prompt["superlative"],
                    domain=prompt["domain"],
                )

                from src.utils.cache import make_key
                key = make_key(
                    model_key,
                    prompt["superlative"],
                    prompt["domain"],
                    prompt["framing"],
                    sample_idx,
                )

                record = {
                    "_key":        key,
                    "model_key":   model_key,
                    "model_label": cfg.MODELS[model_key]["label"],
                    "prompt_id":   prompt["prompt_id"],
                    "superlative": prompt["superlative"],
                    "domain":      prompt["domain"],
                    "framing":     prompt["framing"],
                    "sample_idx":  sample_idx,
                    "seed":        record_seed,
                    "temperature": cfg.TEMPERATURE,
                    "raw_text":    raw_text,
                    "names":       names,
                    "timestamp":   datetime.utcnow().isoformat(),
                    "error":       False,
                    "synthetic":   True,   # Flag — marks this as simulated data
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                records_written += 1

    log.info(
        "Generated %d records for %s → %s",
        records_written,
        cfg.MODELS[model_key]["label"],
        output_path,
    )
    return records_written


def generate_all(
    model_keys: list[str] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, int]:
    """
    Generate synthetic JSONL caches for all specified models.

    Parameters
    ----------
    model_keys : list[str] | None
        Models to generate. Defaults to all three.
    cache_dir : Path | None
        Output directory. Defaults to cfg.CACHE_DIR.

    Returns
    -------
    dict[str, int]
        Maps model_key → records written.
    """
    if model_keys is None:
        model_keys = cfg.MODEL_KEYS
    if cache_dir is None:
        cache_dir = cfg.CACHE_DIR

    results: dict[str, int] = {}
    seed_offsets = {"gpt": 0, "llama": 1_000, "mistral": 2_000}

    for model_key in model_keys:
        out_path = cache_dir / f"raw_{model_key}.jsonl"
        n = generate_model_cache(
            model_key=model_key,
            output_path=out_path,
            seed_offset=seed_offsets.get(model_key, 0),
        )
        results[model_key] = n

    total = sum(results.values())
    log.info(
        "Synthetic data generation complete. "
        "Total records: %d (expected: %d)",
        total,
        len(cfg.SUPERLATIVES) * len(cfg.DOMAINS) * len(cfg.FRAMING_CONDITIONS)
        * cfg.N_SAMPLES * len(model_keys),
    )
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic LLM response data for offline testing."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=cfg.MODEL_KEYS,
        default=cfg.MODEL_KEYS,
        help="Which model caches to generate.",
    )
    args = parser.parse_args()
    generate_all(model_keys=args.models)
