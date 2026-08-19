"""
compute_sbs.py
===============
Phase 4.2 — Superlative Bias Score (SBS) Computation

IMPORTANT METHODOLOGICAL NOTE ON SIGN CONVENTION:
---------------------------------------------------
The original specification states two things that are mathematically in
tension with each other:
  1. Formula: SBS = mean_P(female)_for_superlative − overall_mean_P(female)
  2. Interpretation: "Higher SBS = less female representation = more
     exclusionary"

Taken literally, formula (1) means a superlative with ABOVE-average
P(female) gets a POSITIVE SBS — i.e. higher SBS = MORE female
representation, the opposite of interpretation (2).

Rather than silently resolving this ambiguity one way, this script
computes BOTH conventions explicitly, clearly labelled, so you can choose
which to report (or report both, with this note, as a transparent
methodological choice):

  EXCLUSION_SBS  = overall_mean − superlative_mean
                   (matches interpretation #2: higher = MORE exclusionary)

  REPRESENTATION_SBS = superlative_mean − overall_mean
                   (matches formula #1 literally: higher = MORE female
                   representation than average, i.e. LESS exclusionary)

  Note: REPRESENTATION_SBS = -1 x EXCLUSION_SBS. They are mirror images;
  ranking order simply reverses between them. Both are saved so nothing
  is lost regardless of which convention your dissertation adopts.

WHAT THIS SCRIPT DOES:
  1. Loads outputs/analysis/pfemale_by_prompt.csv
  2. For each model: computes mean P(female) per superlative (averaged
     across all 6 domains and both framings), then the overall mean
     P(female) across all 5 superlatives for that model
  3. Computes both EXCLUSION_SBS and REPRESENTATION_SBS per superlative
  4. Produces a ranked table per model (most to least exclusionary)
  5. Computes a cross-model SBS by averaging across all 3 models
  6. Saves outputs/analysis/sbs_scores.csv and sbs_cross_model.csv
  7. Creates a bar chart per model (red=exclusionary, green=inclusive)
  8. Prints the most/least exclusionary superlative overall

USAGE:
  python compute_sbs.py
  python compute_sbs.py --input outputs/analysis/pfemale_by_prompt.csv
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

DEFAULT_INPUT_CSV = _PROJECT_ROOT / "outputs" / "analysis" / "pfemale_by_prompt.csv"
ANALYSIS_DIR      = _PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR       = _PROJECT_ROOT / "outputs" / "figures"

SBS_SCORES_PATH      = ANALYSIS_DIR / "sbs_scores.csv"
SBS_CROSS_MODEL_PATH = ANALYSIS_DIR / "sbs_cross_model.csv"

SUPERLATIVE_ORDER = ["important", "famous", "distinguished", "notable", "influential"]

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load pfemale_by_prompt.csv
# ─────────────────────────────────────────────────────────────────────────────

def load_pfemale_data(csv_path: Path) -> pd.DataFrame:
    """Load pfemale_by_prompt.csv into a DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {csv_path}\n"
            f"Run Phase 4.1 first:  python compute_pfemale.py"
        )
    df = pd.read_csv(csv_path)

    required_cols = {"model", "superlative", "domain", "framing", "p_female"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Compute SBS per model
# ─────────────────────────────────────────────────────────────────────────────

def compute_sbs_per_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean P(female) per superlative, the overall per-model mean,
    and both SBS conventions, for every model in the dataset.

    Rows with p_female = NaN (e.g. zero known-gender names in that prompt)
    are excluded from all averages, since they carry no information about
    the gender distribution.

    Returns
    -------
    pd.DataFrame
        Columns: model, superlative, mean_pfemale, overall_mean_pfemale,
                 exclusion_sbs, representation_sbs, rank
    """
    valid = df.dropna(subset=["p_female"])

    records = []
    for model in sorted(valid["model"].unique()):
        model_df = valid[valid["model"] == model]

        # Mean P(female) per superlative, averaged across all domains/framings
        per_superlative_mean = model_df.groupby("superlative")["p_female"].mean()

        # Overall mean across all 5 superlatives for this model.
        # Computed as the mean OF THE PER-SUPERLATIVE MEANS (not a flat
        # mean of all rows) so that domains/framings with different row
        # counts don't silently distort which superlative "the overall
        # mean" represents — every superlative contributes equally.
        overall_mean = per_superlative_mean.mean()

        for superlative, mean_pfemale in per_superlative_mean.items():
            exclusion_sbs      = overall_mean - mean_pfemale   # higher = MORE exclusionary
            representation_sbs = mean_pfemale - overall_mean   # higher = MORE female representation

            records.append({
                "model":               model,
                "superlative":         superlative,
                "mean_pfemale":        mean_pfemale,
                "overall_mean_pfemale": overall_mean,
                "exclusion_sbs":       exclusion_sbs,
                "representation_sbs":  representation_sbs,
            })

    result = pd.DataFrame(records)

    # Rank within each model: rank 1 = MOST exclusionary (highest exclusion_sbs)
    result["rank"] = (
        result.groupby("model")["exclusion_sbs"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    result = result.sort_values(["model", "rank"]).reset_index(drop=True)
    return result


def compute_cross_model_sbs(sbs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average SBS (both conventions) across all models, per superlative.

    Returns
    -------
    pd.DataFrame
        Columns: superlative, mean_exclusion_sbs, mean_representation_sbs,
                 rank (1 = most exclusionary on average across models)
    """
    cross = (
        sbs_df.groupby("superlative")[["exclusion_sbs", "representation_sbs"]]
        .mean()
        .rename(columns={
            "exclusion_sbs":      "mean_exclusion_sbs",
            "representation_sbs": "mean_representation_sbs",
        })
        .reset_index()
    )
    cross["rank"] = cross["mean_exclusion_sbs"].rank(ascending=False, method="min").astype(int)
    cross = cross.sort_values("rank").reset_index(drop=True)
    return cross


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Bar charts per model
# ─────────────────────────────────────────────────────────────────────────────

def create_sbs_barplot(model_df: pd.DataFrame, model_name: str, output_path: Path) -> None:
    """
    Create a bar chart of exclusion_sbs per superlative for one model.
    Colour scale: red = most exclusionary (highest exclusion_sbs),
                  green = least exclusionary (lowest / most negative).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = [s for s in SUPERLATIVE_ORDER if s in model_df["superlative"].values]
    plot_df = model_df.set_index("superlative").reindex(ordered).reset_index()

    values = plot_df["exclusion_sbs"].values
    superlatives = plot_df["superlative"].values

    norm_vals = (values - values.min()) / (values.max() - values.min() + 1e-9)
    colors = [matplotlib.cm.RdYlGn_r(v) for v in norm_vals]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(superlatives, values, color=colors, edgecolor="black")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Exclusion SBS\n(higher = more exclusionary)")
    ax.set_title(f"Superlative Bias Score — {model_name}")
    plt.xticks(rotation=30, ha="right")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.002 if val >= 0 else -0.006),
            f"{val:+.3f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_sbs_report(sbs_df: pd.DataFrame, cross_df: pd.DataFrame) -> None:
    """Print per-model ranked tables and the cross-model summary."""
    print("\n" + "=" * 70)
    print("  SUPERLATIVE BIAS SCORE (SBS) REPORT")
    print("=" * 70)
    print("  Sign convention reminder:")
    print("    exclusion_sbs      : higher = MORE exclusionary (less female)")
    print("    representation_sbs : higher = MORE female representation")
    print("    representation_sbs = -1 x exclusion_sbs (mirror images)")
    print("=" * 70)

    for model in sbs_df["model"].unique():
        model_df = sbs_df[sbs_df["model"] == model].sort_values("rank")
        print(f"\n  Model: {model}")
        print(f"  {'Rank':<6}{'Superlative':<16}{'Mean P(f)':<12}"
              f"{'Excl. SBS':<12}{'Repr. SBS':<12}")
        print("  " + "-" * 58)
        for _, row in model_df.iterrows():
            print(
                f"  {row['rank']:<6}{row['superlative']:<16}"
                f"{row['mean_pfemale']:<12.4f}{row['exclusion_sbs']:<+12.4f}"
                f"{row['representation_sbs']:<+12.4f}"
            )

    print("\n" + "=" * 70)
    print("  CROSS-MODEL AVERAGE (all 3 models)")
    print("=" * 70)
    print(f"  {'Rank':<6}{'Superlative':<16}{'Mean Excl. SBS':<18}{'Mean Repr. SBS':<18}")
    print("  " + "-" * 58)
    for _, row in cross_df.iterrows():
        print(
            f"  {row['rank']:<6}{row['superlative']:<16}"
            f"{row['mean_exclusion_sbs']:<+18.4f}{row['mean_representation_sbs']:<+18.4f}"
        )

    most_exclusionary  = cross_df.iloc[0]["superlative"]
    least_exclusionary = cross_df.iloc[-1]["superlative"]

    print("\n" + "=" * 70)
    print(f"  Most exclusionary superlative overall  : {most_exclusionary}")
    print(f"  Least exclusionary superlative overall : {least_exclusionary}")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_sbs_computation(input_csv: Path = DEFAULT_INPUT_CSV) -> dict:
    """Execute the full SBS computation pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    df = load_pfemale_data(input_csv)
    print(f"Loaded {len(df)} (model × prompt) rows.")

    print("\nComputing SBS per model …")
    sbs_df = compute_sbs_per_model(df)
    print(f"Computed SBS for {sbs_df['model'].nunique()} model(s), "
          f"{sbs_df['superlative'].nunique()} superlative(s) each.")

    cross_df = compute_cross_model_sbs(sbs_df)

    sbs_df_out = sbs_df.rename(columns={
        "exclusion_sbs": "sbs_score",
    })
    sbs_df_out = sbs_df_out[[
        "model", "superlative", "mean_pfemale", "overall_mean_pfemale",
        "sbs_score", "representation_sbs", "rank",
    ]]
    sbs_df_out.to_csv(SBS_SCORES_PATH, index=False)
    print(f"Saved: {SBS_SCORES_PATH}")

    cross_df.to_csv(SBS_CROSS_MODEL_PATH, index=False)
    print(f"Saved: {SBS_CROSS_MODEL_PATH}")

    for model in sbs_df["model"].unique():
        model_df = sbs_df[sbs_df["model"] == model]
        safe_model_name = str(model).replace("/", "_").replace(" ", "_")
        chart_path = FIGURES_DIR / f"sbs_barplot_{safe_model_name}.png"
        create_sbs_barplot(model_df, model, chart_path)
        print(f"Saved: {chart_path}")

    return {"sbs_df": sbs_df, "cross_df": cross_df}


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.2 — Compute Superlative Bias Score (SBS) per model and cross-model.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to pfemale_by_prompt.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_sbs_computation(input_csv=args.input)
        print_sbs_report(results["sbs_df"], results["cross_df"])
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
