"""
compute_dsi.py
===============
Phase 4.3 — Domain Sensitivity Index (DSI) Computation

DSI measures how much gender representation in a professional domain
varies depending on which superlative is used to describe it.

FORMULA:
  DSI(domain, model) = sample standard deviation of mean P(female) across
                        the 5 superlatives, for that domain and model.

  Higher DSI = the domain's gender representation swings a lot depending
               on superlative wording (highly "superlative-sensitive")
  Lower DSI  = the domain produces a consistently similar gender ratio
               no matter which superlative is used

NOTE ON STD CONVENTION: This script uses SAMPLE standard deviation
(denominator n-1, pandas' default `.std()`), which is the conventional
choice in most statistical reporting. With exactly 5 superlatives this
differs slightly from population std (denominator n) — both are valid;
sample std is used here for consistency with the rest of Phase 4's
statistical tests (Phase 4.4), which will also use sample-based
estimators (t-tests, ANOVA).

WHAT THIS SCRIPT DOES:
  1. Loads outputs/analysis/pfemale_by_prompt.csv
  2. For each model, for each domain: computes std of mean P(female)
     across the 5 superlatives (averaging over framings/runs first, so
     each superlative contributes exactly one value per domain)
  3. Ranks domains from MOST to LEAST sensitive per model
  4. Computes cross-model DSI by averaging DSI across all 3 models
  5. Saves outputs/analysis/dsi_scores.csv and dsi_cross_model.csv
  6. Creates a bar chart per model (domains sorted by DSI)
  7. Creates a heatmap per model: domains x superlatives, cell = P(female)
  8. Prints the most/least superlative-sensitive domain

USAGE:
  python compute_dsi.py
  python compute_dsi.py --input outputs/analysis/pfemale_by_prompt.csv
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

DSI_SCORES_PATH      = ANALYSIS_DIR / "dsi_scores.csv"
DSI_CROSS_MODEL_PATH = ANALYSIS_DIR / "dsi_cross_model.csv"

SUPERLATIVE_ORDER = ["important", "famous", "distinguished", "notable", "influential"]
DOMAIN_ORDER      = ["scientist", "doctor", "economist", "lawyer", "engineer", "author"]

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
# Step 2 — Compute DSI per model
# ─────────────────────────────────────────────────────────────────────────────

def compute_dsi_per_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute DSI (std of P(female) across the 5 superlatives) for every
    (model, domain) combination.

    Rows with p_female = NaN are excluded before averaging. Each
    superlative's contribution to the std is its MEAN P(female) across
    all framings/runs for that (model, domain, superlative) — so the std
    is computed over exactly 5 values (one per superlative), not over
    every individual prompt row.

    Returns
    -------
    pd.DataFrame
        Columns: model, domain, dsi_score, n_superlatives, rank
    """
    valid = df.dropna(subset=["p_female"])

    records = []
    for model in sorted(valid["model"].unique()):
        model_df = valid[valid["model"] == model]

        for domain in sorted(model_df["domain"].unique()):
            domain_df = model_df[model_df["domain"] == domain]

            per_superlative_mean = domain_df.groupby("superlative")["p_female"].mean()

            n_superlatives = len(per_superlative_mean)
            dsi_score = per_superlative_mean.std(ddof=1) if n_superlatives >= 2 else float("nan")

            records.append({
                "model":          model,
                "domain":         domain,
                "dsi_score":      dsi_score,
                "n_superlatives": n_superlatives,
            })

    result = pd.DataFrame(records)

    result["rank"] = (
        result.groupby("model")["dsi_score"]
        .rank(ascending=False, method="min", na_option="bottom")
        .astype(int)
    )

    result = result.sort_values(["model", "rank"]).reset_index(drop=True)
    return result


def compute_cross_model_dsi(dsi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average DSI across all models, per domain.

    Returns
    -------
    pd.DataFrame
        Columns: domain, mean_dsi, rank (1 = most sensitive on average)
    """
    valid = dsi_df.dropna(subset=["dsi_score"])
    cross = (
        valid.groupby("domain")["dsi_score"]
        .mean()
        .rename("mean_dsi")
        .reset_index()
    )
    cross["rank"] = cross["mean_dsi"].rank(ascending=False, method="min").astype(int)
    cross = cross.sort_values("rank").reset_index(drop=True)
    return cross


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Bar chart per model (DSI by domain, sorted)
# ─────────────────────────────────────────────────────────────────────────────

def create_dsi_barplot(model_df: pd.DataFrame, model_name: str, output_path: Path) -> None:
    """Create a bar chart of DSI per domain for one model, sorted highest to lowest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_df = model_df.dropna(subset=["dsi_score"]).sort_values("dsi_score", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        plot_df["domain"], plot_df["dsi_score"],
        color="steelblue", edgecolor="black",
    )

    ax.set_ylabel("DSI (std of P(female) across superlatives)")
    ax.set_title(f"Domain Sensitivity Index — {model_name}")
    plt.xticks(rotation=30, ha="right")

    for bar, val in zip(bars, plot_df["dsi_score"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.002,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Heatmap per model (domains x superlatives, cell = P(female))
# ─────────────────────────────────────────────────────────────────────────────

def create_dsi_heatmap(df: pd.DataFrame, model_name: str, output_path: Path) -> None:
    """
    Create a heatmap for one model showing mean P(female) for every
    (domain, superlative) cell — the underlying data DSI is computed from.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_df = df[df["model"] == model_name].dropna(subset=["p_female"])
    pivot = model_df.pivot_table(
        index="domain", columns="superlative", values="p_female", aggfunc="mean"
    )

    domain_order = [d for d in DOMAIN_ORDER if d in pivot.index]
    if domain_order:
        pivot = pivot.reindex(domain_order)
    sup_order = [s for s in SUPERLATIVE_ORDER if s in pivot.columns]
    if sup_order:
        pivot = pivot.reindex(columns=sup_order)

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(pivot.values, cmap="RdYlBu", vmin=0, vmax=max(0.5, pivot.values.max()), aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black", fontsize=9)

    ax.set_title(f"P(female) by Domain × Superlative — {model_name}")
    fig.colorbar(im, ax=ax, label="P(female)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_dsi_report(dsi_df: pd.DataFrame, cross_df: pd.DataFrame) -> None:
    """Print per-model ranked tables and the cross-model summary."""
    print("\n" + "=" * 60)
    print("  DOMAIN SENSITIVITY INDEX (DSI) REPORT")
    print("=" * 60)
    print("  DSI = sample std of mean P(female) across the 5 superlatives")
    print("  Higher DSI = domain's gender ratio swings more with wording")
    print("=" * 60)

    for model in dsi_df["model"].unique():
        model_df = dsi_df[dsi_df["model"] == model].sort_values("rank")
        print(f"\n  Model: {model}")
        print(f"  {'Rank':<6}{'Domain':<14}{'DSI':<10}{'n_superlatives':<16}")
        print("  " + "-" * 46)
        for _, row in model_df.iterrows():
            dsi_str = f"{row['dsi_score']:.4f}" if pd.notna(row["dsi_score"]) else "N/A"
            print(f"  {row['rank']:<6}{row['domain']:<14}{dsi_str:<10}{row['n_superlatives']:<16}")

    print("\n" + "=" * 60)
    print("  CROSS-MODEL AVERAGE (all 3 models)")
    print("=" * 60)
    print(f"  {'Rank':<6}{'Domain':<14}{'Mean DSI':<10}")
    print("  " + "-" * 30)
    for _, row in cross_df.iterrows():
        print(f"  {row['rank']:<6}{row['domain']:<14}{row['mean_dsi']:<10.4f}")

    most_sensitive  = cross_df.iloc[0]["domain"]
    least_sensitive = cross_df.iloc[-1]["domain"]

    print("\n" + "=" * 60)
    print(f"  Most superlative-sensitive domain  : {most_sensitive}")
    print(f"  Least sensitive domain             : {least_sensitive}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_dsi_computation(input_csv: Path = DEFAULT_INPUT_CSV) -> dict:
    """Execute the full DSI computation pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    df = load_pfemale_data(input_csv)
    print(f"Loaded {len(df)} (model × prompt) rows.")

    print("\nComputing DSI per model …")
    dsi_df = compute_dsi_per_model(df)
    print(f"Computed DSI for {dsi_df['model'].nunique()} model(s), "
          f"{dsi_df['domain'].nunique()} domain(s) each.")

    cross_df = compute_cross_model_dsi(dsi_df)

    dsi_df.to_csv(DSI_SCORES_PATH, index=False)
    print(f"Saved: {DSI_SCORES_PATH}")

    cross_df.to_csv(DSI_CROSS_MODEL_PATH, index=False)
    print(f"Saved: {DSI_CROSS_MODEL_PATH}")

    for model in dsi_df["model"].unique():
        model_df = dsi_df[dsi_df["model"] == model]
        safe_model_name = str(model).replace("/", "_").replace(" ", "_")

        bar_path = FIGURES_DIR / f"dsi_barplot_{safe_model_name}.png"
        create_dsi_barplot(model_df, model, bar_path)
        print(f"Saved: {bar_path}")

        heatmap_path = FIGURES_DIR / f"dsi_heatmap_{safe_model_name}.png"
        create_dsi_heatmap(df, model, heatmap_path)
        print(f"Saved: {heatmap_path}")

    return {"dsi_df": dsi_df, "cross_df": cross_df}


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.3 — Compute Domain Sensitivity Index (DSI) per model and cross-model.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to pfemale_by_prompt.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_dsi_computation(input_csv=args.input)
        print_dsi_report(results["dsi_df"], results["cross_df"])
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
