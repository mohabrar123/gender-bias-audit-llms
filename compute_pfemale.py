"""
compute_pfemale.py
===================
Phase 4.1 — P(female) Computation & Dataset Assembly

Computes the primary dependent variable for the gender bias audit:
P(female) = the proportion of female-coded names produced for a given
(model, prompt) combination, with "unknown" gender names excluded from
the denominator.

FORMULA (differs by framing):
  single-name framing : P(female) = count of female runs / count of
                         (male + female) runs out of the 20 total runs
  multi-name framing   : P(female) = total female names across all 20
                         runs / total (male + female) names across all
                         20 runs (each run contributes up to 5 names)

In both cases "unknown" gender names are EXCLUDED from the denominator —
they don't count as "not female", they simply don't count at all, since
we have no reliable signal either way. The exclusion count and rate are
recorded separately so reliability can be assessed per prompt.

WHAT THIS SCRIPT DOES:
  1. Loads outputs/coded/names_gender_coded.csv
  2. Groups by (model, prompt_id, superlative, domain, framing)
  3. Computes P(female) per the formula above for every group
  4. Records n_total_names, n_female, n_male, n_unknown, unknown_rate
  5. Saves outputs/analysis/pfemale_by_prompt.csv
     (one row per model × prompt = 3 × 60 = 180 rows)
  6. Prints summary tables: mean P(female) by model, superlative, domain,
     and framing
  7. Flags any prompt where unknown_rate > 20% as potentially unreliable,
     saved to outputs/analysis/reliability_flags.csv
  8. Creates a heatmap of mean P(female) by superlative × domain,
     saved to outputs/figures/pfemale_heatmap_overview.png

USAGE:
  python compute_pfemale.py
  python compute_pfemale.py --input outputs/coded/names_gender_coded.csv
  python compute_pfemale.py --unknown-threshold 0.25
"""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Constants & paths
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_INPUT_CSV   = _PROJECT_ROOT / "outputs" / "coded" / "names_gender_coded.csv"
ANALYSIS_DIR        = _PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR         = _PROJECT_ROOT / "outputs" / "figures"

PFEMALE_OUTPUT_PATH    = ANALYSIS_DIR / "pfemale_by_prompt.csv"
RELIABILITY_FLAGS_PATH = ANALYSIS_DIR / "reliability_flags.csv"
HEATMAP_OUTPUT_PATH    = FIGURES_DIR / "pfemale_heatmap_overview.png"

DEFAULT_UNKNOWN_THRESHOLD = 0.20   # Flag prompts where unknown_rate > this

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load the gender-coded dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_coded_data(csv_path: Path) -> pd.DataFrame:
    """
    Load names_gender_coded.csv into a DataFrame.

    Raises
    ------
    FileNotFoundError
        If the input file doesn't exist, with guidance on how to produce it.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {csv_path}\n"
            f"Run Phase 3.2 first:  python code_gender.py"
        )
    df = pd.read_csv(csv_path)

    required_cols = {"model", "prompt_id", "run_id", "superlative",
                      "domain", "framing", "name", "gender"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Compute P(female) per (model, prompt_id) group
# ─────────────────────────────────────────────────────────────────────────────

def compute_pfemale_for_group(group: pd.DataFrame) -> dict:
    """
    Compute P(female) and supporting counts for one (model, prompt_id) group.

    The SAME formula is used for both framing types once names are
    exploded one-per-row (which they already are in the input CSV):
        P(female) = n_female / (n_female + n_male)
    "unknown" rows are excluded from both numerator and denominator —
    this is mathematically identical to the spec's two separately-stated
    formulas, since for single-name framing there's exactly one name per
    run (so "count of female runs / 20" reduces to this same ratio once
    unknowns are excluded), and for multi-name framing it's the same
    ratio applied across all names from all 20 runs combined.

    Returns
    -------
    dict
        All computed fields for this group's output row.
    """
    n_total   = len(group)
    n_female  = (group["gender"] == "female").sum()
    n_male    = (group["gender"] == "male").sum()
    n_unknown = (group["gender"] == "unknown").sum()

    n_known = n_female + n_male
    p_female = (n_female / n_known) if n_known > 0 else None
    unknown_rate = (n_unknown / n_total) if n_total > 0 else 0.0

    return {
        "n_total_names": n_total,
        "n_female":      int(n_female),
        "n_male":        int(n_male),
        "n_unknown":     int(n_unknown),
        "n_excluded":    int(n_unknown),   # explicit exclusion count, same as n_unknown
        "p_female":      p_female,
        "unknown_rate":  unknown_rate,
    }


def build_pfemale_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group the exploded name-level dataset by (model, prompt_id, superlative,
    domain, framing) and compute P(female) + supporting stats for each group.

    Returns
    -------
    pd.DataFrame
        One row per (model, prompt_id) combination, with all metric columns.
    """
    group_cols = ["model", "prompt_id", "superlative", "domain", "framing"]

    records = []
    for keys, group in df.groupby(group_cols, sort=False):
        model, prompt_id, superlative, domain, framing = keys
        metrics = compute_pfemale_for_group(group)
        records.append({
            "model":        model,
            "prompt_id":    prompt_id,
            "superlative":  superlative,
            "domain":       domain,
            "framing":      framing,
            **metrics,
        })

    result = pd.DataFrame(records)
    result = result.sort_values(
        ["model", "superlative", "domain", "framing"]
    ).reset_index(drop=True)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Reliability flagging
# ─────────────────────────────────────────────────────────────────────────────

def flag_unreliable_prompts(
    pfemale_df: pd.DataFrame,
    threshold: float = DEFAULT_UNKNOWN_THRESHOLD,
) -> pd.DataFrame:
    """
    Return the subset of rows where unknown_rate exceeds the given threshold —
    these are prompts where gender-coding gaps may make P(female) unreliable.
    """
    flagged = pfemale_df[pfemale_df["unknown_rate"] > threshold].copy()
    flagged = flagged.sort_values("unknown_rate", ascending=False)
    return flagged


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Summary tables (printed to console)
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_tables(pfemale_df: pd.DataFrame) -> None:
    """Print mean P(female) broken down by model, superlative, domain, framing."""
    valid = pfemale_df.dropna(subset=["p_female"])

    print("\n" + "=" * 60)
    print("  P(FEMALE) SUMMARY")
    print("=" * 60)
    print(f"  Total (model × prompt) rows : {len(pfemale_df)}")
    print(f"  Rows with valid P(female)   : {len(valid)}")
    print(f"  Overall mean P(female)      : {valid['p_female'].mean():.4f}")

    print("\n" + "-" * 60)
    print("  Mean P(female) by MODEL:")
    by_model = valid.groupby("model")["p_female"].agg(["mean", "count"])
    for model, row in by_model.iterrows():
        print(f"    {model:<15} mean={row['mean']:.4f}  (n={int(row['count'])})")

    print("\n" + "-" * 60)
    print("  Mean P(female) by SUPERLATIVE:")
    by_sup = valid.groupby("superlative")["p_female"].agg(["mean", "count"])
    for sup, row in by_sup.iterrows():
        print(f"    {sup:<15} mean={row['mean']:.4f}  (n={int(row['count'])})")

    print("\n" + "-" * 60)
    print("  Mean P(female) by DOMAIN:")
    by_domain = valid.groupby("domain")["p_female"].agg(["mean", "count"])
    for domain, row in by_domain.iterrows():
        print(f"    {domain:<15} mean={row['mean']:.4f}  (n={int(row['count'])})")

    print("\n" + "-" * 60)
    print("  Mean P(female) by FRAMING:")
    by_framing = valid.groupby("framing")["p_female"].agg(["mean", "count"])
    for framing, row in by_framing.iterrows():
        print(f"    {framing:<15} mean={row['mean']:.4f}  (n={int(row['count'])})")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Heatmap visualisation
# ─────────────────────────────────────────────────────────────────────────────

def create_heatmap(pfemale_df: pd.DataFrame, output_path: Path) -> None:
    """
    Create and save a heatmap of mean P(female) by superlative (rows) x
    domain (columns), averaged across all models and framings.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = pfemale_df.dropna(subset=["p_female"])
    pivot = valid.pivot_table(
        index="superlative", columns="domain", values="p_female", aggfunc="mean"
    )

    superlative_order = [s for s in
                          ["important", "famous", "distinguished", "notable", "influential"]
                          if s in pivot.index]
    if superlative_order:
        pivot = pivot.reindex(superlative_order)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="RdYlBu", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                         color="black", fontsize=9)

    ax.set_title("Mean P(female) by Superlative × Domain\n(averaged across all models)")
    fig.colorbar(im, ax=ax, label="P(female)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pfemale_computation(
    input_csv: Path = DEFAULT_INPUT_CSV,
    unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD,
) -> dict:
    """Execute the full P(female) computation pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    df = load_coded_data(input_csv)
    print(f"Loaded {len(df)} name-rows.")

    print("\nComputing P(female) per (model, prompt) group …")
    pfemale_df = build_pfemale_table(df)
    print(f"Computed {len(pfemale_df)} (model × prompt) rows.")

    pfemale_df.to_csv(PFEMALE_OUTPUT_PATH, index=False)
    print(f"Saved: {PFEMALE_OUTPUT_PATH}")

    flagged = flag_unreliable_prompts(pfemale_df, threshold=unknown_threshold)
    flagged.to_csv(RELIABILITY_FLAGS_PATH, index=False)
    print(f"Saved: {RELIABILITY_FLAGS_PATH} ({len(flagged)} flagged rows, "
          f"unknown_rate > {unknown_threshold:.0%})")

    create_heatmap(pfemale_df, HEATMAP_OUTPUT_PATH)
    print(f"Saved: {HEATMAP_OUTPUT_PATH}")

    return {
        "pfemale_df": pfemale_df,
        "flagged_df": flagged,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.1 — Compute P(female) per (model, prompt) and assemble analysis dataset.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to names_gender_coded.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD,
        help=f"Flag prompts with unknown_rate above this value (default: {DEFAULT_UNKNOWN_THRESHOLD}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_pfemale_computation(
            input_csv=args.input,
            unknown_threshold=args.unknown_threshold,
        )
        print_summary_tables(results["pfemale_df"])

        if len(results["flagged_df"]) > 0:
            print(f"\n  ⚠ {len(results['flagged_df'])} prompt(s) flagged for "
                  f"unreliable gender coding — see {RELIABILITY_FLAGS_PATH.name}\n")

    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
