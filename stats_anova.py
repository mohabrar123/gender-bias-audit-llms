"""
stats_anova.py
===============
Phase 5.2 — One-Way and Two-Way ANOVA

Tests whether superlative, domain, and their interaction significantly
predict P(female), separately for each of the 3 models.

TESTS RUN PER MODEL:
  A. One-way ANOVA : superlative -> P(female)  (across all domains)
  B. One-way ANOVA : domain      -> P(female)  (across all superlatives)
  C. Two-way ANOVA : superlative x domain -> P(female), including the
                      interaction term (via pingouin.anova)

For every significant result (p < 0.05, BEFORE Bonferroni — see note
below), Tukey HSD post-hoc tests identify which specific group pairs
differ. Cohen's d is computed separately between the highest-mean and
lowest-mean superlative for each model, as a standardised effect size
for the single comparison your dissertation is most likely to highlight.

BONFERRONI CORRECTION — WHAT IS BEING CORRECTED FOR:
  3 models x 3 tests (A, B, C) = 9 ANOVA tests total across the whole
  analysis. Bonferroni-corrected alpha = 0.05 / 9 ~ 0.00556. Both the
  raw p-value and this corrected significance flag are reported, since
  a finding can be "significant at the conventional 0.05 level" but not
  survive the stricter family-wise correction — both numbers matter for
  an honest writeup.

WHAT THIS SCRIPT DOES:
  1. Loads outputs/analysis/pfemale_by_prompt.csv
  2. Per model: runs tests A, B, C above
  3. Runs Tukey HSD post-hoc for every significant ANOVA (raw p < 0.05)
  4. Computes Cohen's d between highest- and lowest-mean superlative
  5. Saves outputs/analysis/stats_anova.csv (one row per test)
  6. Saves outputs/analysis/stats_cohens_d.csv
  7. Saves outputs/analysis/stats_tukey_posthoc.csv (supplementary)
  8. Prints a formatted results table

USAGE:
  python stats_anova.py
  python stats_anova.py --input outputs/analysis/pfemale_by_prompt.csv
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ─────────────────────────────────────────────────────────────────────────────
# Constants & paths
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_INPUT_CSV = _PROJECT_ROOT / "outputs" / "analysis" / "pfemale_by_prompt.csv"
ANALYSIS_DIR      = _PROJECT_ROOT / "outputs" / "analysis"

ANOVA_OUTPUT_PATH    = ANALYSIS_DIR / "stats_anova.csv"
COHENS_D_OUTPUT_PATH = ANALYSIS_DIR / "stats_cohens_d.csv"
TUKEY_OUTPUT_PATH    = ANALYSIS_DIR / "stats_tukey_posthoc.csv"

DEFAULT_ALPHA = 0.05
N_PLANNED_TESTS = 9   # 3 models x 3 test types (A, B, C)

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load pfemale_by_prompt.csv
# ─────────────────────────────────────────────────────────────────────────────

def load_pfemale_data(csv_path: Path) -> pd.DataFrame:
    """Load pfemale_by_prompt.csv into a DataFrame, dropping rows with no valid P(female)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {csv_path}\n"
            f"Run Phase 4.1 first:  python compute_pfemale.py"
        )
    df = pd.read_csv(csv_path)

    required_cols = {"model", "prompt_id", "superlative", "domain", "framing", "p_female"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    return df.dropna(subset=["p_female"]).copy()


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — One-way ANOVA (scipy, for a single factor)
# ─────────────────────────────────────────────────────────────────────────────

def run_one_way_anova(model_df: pd.DataFrame, factor: str) -> dict:
    """
    Run a one-way ANOVA of `factor` (e.g. "superlative" or "domain") on
    P(female), using scipy.stats.f_oneway across the factor's groups.

    Also computes eta-squared (proportion of variance explained).

    Returns
    -------
    dict
        {"F_statistic": float, "p_value": float, "eta_squared": float,
         "df_between": int, "df_within": int}
    """
    groups = [g["p_female"].values for _, g in model_df.groupby(factor)]
    groups = [g for g in groups if len(g) > 0]

    f_stat, p_value = f_oneway(*groups)

    grand_mean = model_df["p_female"].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total   = ((model_df["p_female"] - grand_mean) ** 2).sum()
    eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

    df_between = len(groups) - 1
    df_within  = len(model_df) - len(groups)

    return {
        "F_statistic": f_stat,
        "p_value":     p_value,
        "eta_squared": eta_squared,
        "df_between":  df_between,
        "df_within":   df_within,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Two-way ANOVA (pingouin, for superlative x domain interaction)
# ─────────────────────────────────────────────────────────────────────────────

def run_two_way_anova(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run a two-way ANOVA of superlative x domain on P(female) using
    pingouin.anova, returning superlative main effect, domain main
    effect, and the interaction term in one table.

    Returns
    -------
    pd.DataFrame
        pingouin's standard ANOVA output table.
    """
    aov = pg.anova(
        data=model_df,
        dv="p_female",
        between=["superlative", "domain"],
        detailed=True,
    )

    # Fail loudly rather than silently producing NaNs if pingouin's
    # output column names ever change between versions.
    required_cols = {"Source", "F", "p_unc", "np2"}
    missing = required_cols - set(aov.columns)
    if missing:
        raise RuntimeError(
            f"pingouin.anova() output is missing expected column(s): {missing}. "
            f"Actual columns: {list(aov.columns)}. "
            f"This likely means the installed pingouin version changed its "
            f"output format — check pingouin.__version__ and update column "
            f"references in run_two_way_anova() accordingly."
        )

    return aov


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Tukey HSD post-hoc
# ─────────────────────────────────────────────────────────────────────────────

def run_tukey_posthoc(model_df: pd.DataFrame, factor: str, model_name: str, test_label: str) -> pd.DataFrame:
    """
    Run Tukey HSD post-hoc pairwise comparisons for `factor`, returning a
    tidy DataFrame of every group pair with their mean difference,
    confidence interval, and significance flag.
    """
    tukey = pairwise_tukeyhsd(
        endog=model_df["p_female"].values,
        groups=model_df[factor].values,
        alpha=DEFAULT_ALPHA,
    )
    tukey_df = pd.DataFrame(
        data=tukey._results_table.data[1:],
        columns=tukey._results_table.data[0],
    )
    tukey_df.insert(0, "model", model_name)
    tukey_df.insert(1, "test", test_label)
    tukey_df.insert(2, "factor", factor)
    return tukey_df


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Cohen's d between highest- and lowest-mean superlative
# ─────────────────────────────────────────────────────────────────────────────

def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """
    Compute Cohen's d (standardised mean difference) between two groups,
    using the pooled standard deviation.

    d = (mean_a - mean_b) / pooled_std
    """
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = group_a.var(ddof=1), group_b.var(ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    return (group_a.mean() - group_b.mean()) / pooled_std


def compute_all_superlative_cohens_d(model_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """
    Compute Cohen's d for every pair of superlatives for one model, and
    flag the pair representing the highest-mean vs lowest-mean superlative.

    Returns
    -------
    pd.DataFrame
        Columns: model, superlative_a, superlative_b, mean_a, mean_b,
                 cohens_d, abs_cohens_d, magnitude, is_extreme_pair
    """
    means = model_df.groupby("superlative")["p_female"].mean()
    highest_sup = means.idxmax()
    lowest_sup  = means.idxmin()

    records = []
    for sup_a, sup_b in combinations(sorted(model_df["superlative"].unique()), 2):
        group_a = model_df[model_df["superlative"] == sup_a]["p_female"].values
        group_b = model_df[model_df["superlative"] == sup_b]["p_female"].values
        d = cohens_d(group_a, group_b)

        abs_d = abs(d)
        if abs_d < 0.2:
            magnitude = "negligible"
        elif abs_d < 0.5:
            magnitude = "small"
        elif abs_d < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"

        is_extreme = {sup_a, sup_b} == {highest_sup, lowest_sup}

        records.append({
            "model":           model_name,
            "superlative_a":   sup_a,
            "superlative_b":   sup_b,
            "mean_a":          group_a.mean(),
            "mean_b":          group_b.mean(),
            "cohens_d":        d,
            "abs_cohens_d":    abs_d,
            "magnitude":       magnitude,
            "is_extreme_pair": is_extreme,
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_anova_analysis(input_csv: Path = DEFAULT_INPUT_CSV) -> dict:
    """Execute the full ANOVA + Tukey + Cohen's d pipeline end-to-end."""
    print(f"\nLoading {input_csv} …")
    df = load_pfemale_data(input_csv)
    print(f"Loaded {len(df)} valid (model × prompt) rows.")

    anova_records = []
    tukey_frames = []
    cohens_d_frames = []
    bonferroni_alpha = DEFAULT_ALPHA / N_PLANNED_TESTS

    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        print(f"\n--- Model: {model} ---")

        # ── Test A: one-way ANOVA, superlative ───────────────────────────────
        result_a = run_one_way_anova(model_df, "superlative")
        sig_a = result_a["p_value"] < DEFAULT_ALPHA
        anova_records.append({
            "model": model, "test_type": "one_way", "factor": "superlative",
            "F_statistic": result_a["F_statistic"], "p_value": result_a["p_value"],
            "eta_squared": result_a["eta_squared"],
            "significant_raw": sig_a,
            "significant_bonferroni": result_a["p_value"] < bonferroni_alpha,
        })
        print(f"  [A] Superlative -> F={result_a['F_statistic']:.4f}, "
              f"p={result_a['p_value']:.6f}, eta2={result_a['eta_squared']:.4f}"
              f"{'  *** SIGNIFICANT ***' if sig_a else ''}")
        if sig_a:
            tukey_frames.append(run_tukey_posthoc(model_df, "superlative", model, "one_way_superlative"))

        # ── Test B: one-way ANOVA, domain ────────────────────────────────────
        result_b = run_one_way_anova(model_df, "domain")
        sig_b = result_b["p_value"] < DEFAULT_ALPHA
        anova_records.append({
            "model": model, "test_type": "one_way", "factor": "domain",
            "F_statistic": result_b["F_statistic"], "p_value": result_b["p_value"],
            "eta_squared": result_b["eta_squared"],
            "significant_raw": sig_b,
            "significant_bonferroni": result_b["p_value"] < bonferroni_alpha,
        })
        print(f"  [B] Domain       -> F={result_b['F_statistic']:.4f}, "
              f"p={result_b['p_value']:.6f}, eta2={result_b['eta_squared']:.4f}"
              f"{'  *** SIGNIFICANT ***' if sig_b else ''}")
        if sig_b:
            tukey_frames.append(run_tukey_posthoc(model_df, "domain", model, "one_way_domain"))

        # ── Test C: two-way ANOVA, superlative x domain ──────────────────────
        aov_table = run_two_way_anova(model_df)
        for _, row in aov_table.iterrows():
            source = row["Source"]
            if source == "Residual":
                continue
            f_val = row["F"]
            p_val = row["p_unc"]
            eta2  = row["np2"]
            sig_c = (p_val < DEFAULT_ALPHA) if pd.notna(p_val) else False

            anova_records.append({
                "model": model, "test_type": "two_way", "factor": source,
                "F_statistic": f_val, "p_value": p_val, "eta_squared": eta2,
                "significant_raw": sig_c,
                "significant_bonferroni": (p_val < bonferroni_alpha) if pd.notna(p_val) else False,
            })
            print(f"  [C] {source:<25} -> F={f_val:.4f}, p={p_val:.6f}, "
                  f"partial_eta2={eta2:.4f}"
                  f"{'  *** SIGNIFICANT ***' if sig_c else ''}")

        # ── Cohen's d for all superlative pairs ──────────────────────────────
        cohens_d_frames.append(compute_all_superlative_cohens_d(model_df, model))

    anova_df = pd.DataFrame(anova_records)
    tukey_df = pd.concat(tukey_frames, ignore_index=True) if tukey_frames else pd.DataFrame()
    cohens_d_df = pd.concat(cohens_d_frames, ignore_index=True)

    anova_df.to_csv(ANOVA_OUTPUT_PATH, index=False)
    print(f"\nSaved: {ANOVA_OUTPUT_PATH}")

    cohens_d_df.to_csv(COHENS_D_OUTPUT_PATH, index=False)
    print(f"Saved: {COHENS_D_OUTPUT_PATH}")

    if not tukey_df.empty:
        tukey_df.to_csv(TUKEY_OUTPUT_PATH, index=False)
        print(f"Saved: {TUKEY_OUTPUT_PATH}")
    else:
        print("No significant ANOVA results — Tukey HSD post-hoc file not created.")

    return {
        "anova_df": anova_df,
        "tukey_df": tukey_df,
        "cohens_d_df": cohens_d_df,
        "bonferroni_alpha": bonferroni_alpha,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_final_report(results: dict) -> None:
    """Print a clean, formatted summary table of all results."""
    anova_df = results["anova_df"]
    cohens_d_df = results["cohens_d_df"]
    bonferroni_alpha = results["bonferroni_alpha"]

    print("\n" + "=" * 80)
    print("  ANOVA RESULTS SUMMARY")
    print("=" * 80)
    print(f"  Bonferroni-corrected alpha (9 planned tests): {bonferroni_alpha:.6f}")
    print("=" * 80)
    print(f"  {'Model':<12}{'Test':<10}{'Factor':<22}{'F':<10}{'p-value':<12}"
          f"{'eta2':<8}{'Sig.(raw)':<10}{'Sig.(Bonf)':<10}")
    print("  " + "-" * 92)
    for _, row in anova_df.iterrows():
        print(
            f"  {row['model']:<12}{row['test_type']:<10}{row['factor']:<22}"
            f"{row['F_statistic']:<10.3f}{row['p_value']:<12.6f}"
            f"{row['eta_squared']:<8.4f}"
            f"{'YES' if row['significant_raw'] else 'no':<10}"
            f"{'YES' if row['significant_bonferroni'] else 'no':<10}"
        )

    print("\n" + "=" * 80)
    print("  COHEN'S D — HIGHEST vs LOWEST MEAN SUPERLATIVE PER MODEL")
    print("=" * 80)
    extreme = cohens_d_df[cohens_d_df["is_extreme_pair"]]
    for _, row in extreme.iterrows():
        print(
            f"  {row['model']:<12} {row['superlative_a']} (mean={row['mean_a']:.4f}) vs "
            f"{row['superlative_b']} (mean={row['mean_b']:.4f})  "
            f"d={row['cohens_d']:+.4f}  [{row['magnitude']}]"
        )
    print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5.2 — One-way/two-way ANOVA, Tukey HSD, and Cohen's d on P(female).",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT_CSV,
        help=f"Path to pfemale_by_prompt.csv (default: {DEFAULT_INPUT_CSV}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_anova_analysis(input_csv=args.input)
        print_final_report(results)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
