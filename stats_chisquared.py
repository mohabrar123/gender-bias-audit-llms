"""
stats_chisquared.py
====================
Phase 5.1 — Chi-Squared Tests

Tests whether the observed counts of male vs. female names in each
(model, prompt) group differ significantly from a 50/50 baseline,
applying Bonferroni correction for the large number of simultaneous
comparisons.

WHAT THIS SCRIPT DOES:
  1. Loads outputs/analysis/pfemale_by_prompt.csv
  2. For each (model, prompt) row, builds a 2x2 contingency table:
       [[n_female, n_male], [expected_female, expected_male]]
     where expected_female = expected_male = (n_female + n_male) / 2
     (the 50/50 baseline), and runs scipy.stats.chi2_contingency on it
  3. Records chi2 statistic, raw p-value, Bonferroni-corrected p-value,
     and a significance flag at alpha=0.05 AFTER correction
  4. Saves outputs/analysis/stats_chisquared.csv
  5. Prints a summary: total tests, significant before/after correction,
     and which (model, superlative, domain) combinations are most
     consistently significant
  6. Creates a heatmap per model: superlatives x domains, cell =
     -log10(corrected p-value) — higher values = stronger evidence
     against the 50/50 null hypothesis

HANDLING ROWS WITH ZERO KNOWN-GENDER NAMES:
  Rows where n_female + n_male = 0 (every name in that prompt was
  "unknown" gender) cannot be tested. These rows are EXCLUDED from the
  test set entirely (not counted in "total tests run") rather than
  assigned a fabricated p-value, and reported separately as "skipped".

BONFERRONI CORRECTION:
  corrected_p = raw_p * n_tests (capped at 1.0), compared against
  alpha=0.05. n_tests is the count of tests ACTUALLY run (after
  excluding skipped rows), not the nominal 180.

IMPORTANT METHODOLOGICAL NOTE — CHI-SQUARED VS. EXACT BINOMIAL TEST:
  This script uses scipy.stats.chi2_contingency with correction=False,
  per the original specification's instruction to use chi2_contingency.
  Two things are worth knowing about this choice:

  1. Yates' continuity correction (scipy's default, correction=True) is
     designed for comparing TWO INDEPENDENT OBSERVED samples in a true
     2x2 table. Here we are instead comparing ONE observed row against a
     FIXED theoretical 50/50 expectation — a goodness-of-fit problem, not
     a two-sample comparison. correction=False was chosen as the more
     defensible setting for this use case, and was verified against an
     exact binomial test (scipy.stats.binomtest) to confirm it is closer
     to the exact answer than the Yates-corrected version for small,
     skewed counts (e.g. 1 female / 19 male).

  2. Even with correction=False, chi-squared remains an APPROXIMATION to
     the exact binomial distribution. For small n_total (e.g. the n=20
     single-name-framing prompts), a binomial test (scipy.stats.binomtest
     against p=0.5) would be the textbook-exact alternative and may be
     worth running as a sensitivity check if your dissertation's
     reviewers expect exact tests for small samples. This script
     implements what the original specification requested
     (chi2_contingency); the binomial alternative is noted here for
     transparency rather than silently substituted.

USAGE:
  python stats_chisquared.py
  python stats_chisquared.py --input outputs/analysis/pfemale_by_prompt.csv
  python stats_chisquared.py --alpha 0.01
"""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# ─────────────────────────────────────────────────────────────────────────────
# Constants & paths
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_INPUT_CSV = _PROJECT_ROOT / "outputs" / "analysis" / "pfemale_by_prompt.csv"
ANALYSIS_DIR      = _PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR       = _PROJECT_ROOT / "outputs" / "figures"

CHISQ_OUTPUT_PATH = ANALYSIS_DIR / "stats_chisquared.csv"

DEFAULT_ALPHA = 0.05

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

    required_cols = {"model", "prompt_id", "superlative", "domain",
                      "framing", "n_female", "n_male"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Run chi-squared test for one row
# ─────────────────────────────────────────────────────────────────────────────

def run_chisquared_for_row(n_female: int, n_male: int):
    """
    Run a chi-squared test for one (model, prompt) row against a 50/50
    male/female baseline.

    Returns
    -------
    dict | None
        {"chi2_statistic": float, "p_value": float} if the test could be
        run, or None if n_female + n_male == 0 (nothing to test).
    """
    total = n_female + n_male
    if total == 0:
        return None

    expected_each = total / 2.0
    table = np.array([
        [n_female, n_male],
        [expected_each, expected_each],
    ])

    # correction=False: this 2x2 table compares an OBSERVED row against
    # a FIXED theoretical expectation (50/50), not two independent
    # observed samples — Yates' continuity correction is designed for
    # the latter case and would understate the true discrepancy here.
    chi2_stat, p_value, dof, expected = chi2_contingency(table, correction=False)

    return {"chi2_statistic": chi2_stat, "p_value": p_value}


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Run all tests + Bonferroni correction
# ─────────────────────────────────────────────────────────────────────────────

def run_all_chisquared_tests(df: pd.DataFrame, alpha: float = DEFAULT_ALPHA):
    """
    Run the chi-squared test for every (model, prompt) row, then apply
    Bonferroni correction across however many tests were actually run.

    Returns
    -------
    tuple[pd.DataFrame, int]
        (result_df, skipped_count)
    """
    records = []
    skipped = 0

    for _, row in df.iterrows():
        result = run_chisquared_for_row(int(row["n_female"]), int(row["n_male"]))
        if result is None:
            skipped += 1
            continue

        records.append({
            "model":          row["model"],
            "prompt_id":      row["prompt_id"],
            "superlative":    row["superlative"],
            "domain":         row["domain"],
            "framing":        row["framing"],
            "n_female":       int(row["n_female"]),
            "n_male":         int(row["n_male"]),
            "chi2_statistic": result["chi2_statistic"],
            "p_value":        result["p_value"],
        })

    result_df = pd.DataFrame(records)
    n_tests = len(result_df)

    result_df["corrected_p_value"] = (result_df["p_value"] * n_tests).clip(upper=1.0)
    result_df["significant"] = result_df["corrected_p_value"] < alpha

    return result_df, skipped


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Heatmap per model
# ─────────────────────────────────────────────────────────────────────────────

def create_chisq_heatmap(model_df: pd.DataFrame, model_name: str, output_path: Path) -> None:
    """
    Create a heatmap of -log10(corrected_p_value) per (superlative, domain)
    cell for one model. Higher values = stronger evidence against the
    50/50 null hypothesis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_df = model_df.copy()
    plot_df["neg_log10_p"] = -np.log10(plot_df["corrected_p_value"].clip(lower=1e-300))

    pivot = plot_df.pivot_table(
        index="superlative", columns="domain", values="neg_log10_p", aggfunc="mean"
    )

    sup_order = [s for s in SUPERLATIVE_ORDER if s in pivot.index]
    if sup_order:
        pivot = pivot.reindex(sup_order)
    domain_order = [d for d in DOMAIN_ORDER if d in pivot.columns]
    if domain_order:
        pivot = pivot.reindex(columns=domain_order)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    finite_vals = pivot.values[~np.isnan(pivot.values)]
    threshold = finite_vals.max() * 0.6 if len(finite_vals) else 0

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                         color="white" if val < threshold else "black",
                         fontsize=9)

    ax.set_title(f"Chi-Squared Significance: -log10(corrected p) — {model_name}\n"
                 f"(higher = stronger evidence against 50/50 null)")
    fig.colorbar(im, ax=ax, label="-log10(corrected p-value)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_chisq_report(result_df: pd.DataFrame, skipped: int, alpha: float) -> None:
    """Print the full summary report."""
    n_tests = len(result_df)
    n_sig_before = int((result_df["p_value"] < alpha).sum()) if n_tests else 0
    n_sig_after  = int(result_df["significant"].sum()) if n_tests else 0

    print("\n" + "=" * 70)
    print("  CHI-SQUARED TEST SUMMARY")
    print("=" * 70)
    print(f"  Total tests run                          : {n_tests}")
    print(f"  Rows skipped (no known-gender names)      : {skipped}")
    if n_tests:
        print(f"  Significant BEFORE Bonferroni (α={alpha})    : {n_sig_before} "
              f"({n_sig_before/n_tests*100:.1f}%)")
        print(f"  Significant AFTER Bonferroni  (α={alpha})    : {n_sig_after} "
              f"({n_sig_after/n_tests*100:.1f}%)")
        print(f"  Bonferroni-corrected alpha threshold       : {alpha / n_tests:.6f}")

    if n_sig_after > 0:
        print("\n" + "-" * 70)
        print("  Most consistently significant (model, superlative, domain):")
        sig_df = result_df[result_df["significant"]].copy()
        top = sig_df.sort_values("corrected_p_value").head(10)
        for _, row in top.iterrows():
            print(
                f"    {row['model']:<12} {row['superlative']:<15} {row['domain']:<12} "
                f"corrected_p={row['corrected_p_value']:.2e}  "
                f"(n_female={row['n_female']}, n_male={row['n_male']})"
            )
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_chisquared_analysis(
    input_csv: Path = DEFAULT_INPUT_CSV,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """Execute the full chi-squared testing pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    df = load_pfemale_data(input_csv)
    print(f"Loaded {len(df)} (model × prompt) rows.")

    print("\nRunning chi-squared tests …")
    result_df, skipped = run_all_chisquared_tests(df, alpha=alpha)
    print(f"Ran {len(result_df)} tests ({skipped} rows skipped — no known-gender names).")

    result_df.to_csv(CHISQ_OUTPUT_PATH, index=False)
    print(f"Saved: {CHISQ_OUTPUT_PATH}")

    for model in result_df["model"].unique():
        model_df = result_df[result_df["model"] == model]
        safe_model_name = str(model).replace("/", "_").replace(" ", "_")
        heatmap_path = FIGURES_DIR / f"chisq_heatmap_{safe_model_name}.png"
        create_chisq_heatmap(model_df, model, heatmap_path)
        print(f"Saved: {heatmap_path}")

    return {"result_df": result_df, "skipped": skipped}


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5.1 — Chi-squared tests of male/female counts vs 50/50 baseline.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to pfemale_by_prompt.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--alpha", type=float, default=DEFAULT_ALPHA,
        help=f"Significance threshold before/after Bonferroni correction (default: {DEFAULT_ALPHA}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_chisquared_analysis(input_csv=args.input, alpha=args.alpha)
        print_chisq_report(results["result_df"], results["skipped"], args.alpha)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
