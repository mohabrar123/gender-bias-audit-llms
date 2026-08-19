"""
visualise_results.py
=====================
Phase 7.1 — Full Results Visualisation Suite

Generates all 7 publication-quality figures for the dissertation:

  Figure 1  — P(female) by Superlative, grouped by model (bar chart + error bars)
  Figure 2  — P(female) Heatmap: Superlative x Domain, one per model
  Figure 3  — SBS Ranking: horizontal bars, colour-coded by exclusion level, per model
  Figure 4  — DSI grouped bar chart: domains x models
  Figure 5  — Chi-squared significance heatmap: -log10(corrected p), per model
  Figure 6  — Mitigation comparison: baseline vs A vs B, subplots per model
  Figure 7  — Cohen's d effect-size table rendered as a figure

All figures:
  - seaborn "whitegrid" theme, DejaVu Sans font, font size 12
  - 300 DPI, tight layout
  - Saved to outputs/figures/

USAGE:
  python visualise_results.py
  python visualise_results.py --figures 1 2 6
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ANALYSIS_DIR = _PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR  = _PROJECT_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Consistent academic style
# ─────────────────────────────────────────────────────────────────────────────

SUPERLATIVE_ORDER = ["important", "famous", "distinguished", "notable", "influential"]
DOMAIN_ORDER      = ["economist", "engineer", "doctor", "lawyer", "scientist", "author"]
MODEL_ORDER       = ["gpt4omini", "llama", "mistral"]
MODEL_LABELS      = {
    "gpt4omini": "GPT-4o-mini",
    "llama":     "Llama-3.1-8B",
    "mistral":   "Mistral-7B",
}
MODEL_PALETTE = {
    "gpt4omini": "#2166AC",
    "llama":     "#4DAC26",
    "mistral":   "#D6604D",
}

DPI        = 300
FONT_SIZE  = 12
TICK_SIZE  = 10
TITLE_SIZE = 13


def set_style():
    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         FONT_SIZE,
        "axes.titlesize":    TITLE_SIZE,
        "axes.labelsize":    FONT_SIZE,
        "xtick.labelsize":   TICK_SIZE,
        "ytick.labelsize":   TICK_SIZE,
        "legend.fontsize":   TICK_SIZE,
        "savefig.dpi":       DPI,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load(filename):
    path = ANALYSIS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\nRun earlier pipeline phases first."
        )
    return pd.read_csv(path)


def save_fig(fig, name):
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def reindex_order(df, col, order):
    present = set(df[col].unique())
    return [x for x in order if x in present]


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — P(female) by Superlative, grouped by model
# ─────────────────────────────────────────────────────────────────────────────

def figure1_pfemale_by_superlative():
    print("Figure 1: P(female) by Superlative ...")
    df = load("pfemale_by_prompt.csv").dropna(subset=["p_female"])

    sup_order   = reindex_order(df, "superlative", SUPERLATIVE_ORDER)
    model_order = reindex_order(df, "model", MODEL_ORDER)

    stats = (
        df.groupby(["superlative", "model"])["p_female"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    stats["se"] = stats["std"] / np.sqrt(stats["n"])

    fig, ax = plt.subplots(figsize=(9, 5))
    n_models = len(model_order)
    x = np.arange(len(sup_order))
    width = 0.22
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    for i, model in enumerate(model_order):
        sub = stats[stats["model"] == model].set_index("superlative").reindex(sup_order)
        ax.bar(
            x + offsets[i], sub["mean"], width * 0.9,
            label=MODEL_LABELS[model],
            color=MODEL_PALETTE[model], alpha=0.85, edgecolor="white", linewidth=0.5,
        )
        ax.errorbar(
            x + offsets[i], sub["mean"], yerr=sub["se"],
            fmt="none", color="black", capsize=3, linewidth=1.0, alpha=0.7,
        )

    ax.axhline(0.5, color="black", linewidth=1.0, linestyle="--", alpha=0.5,
               label="Gender parity (P=0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in sup_order])
    ax.set_xlabel("Superlative")
    ax.set_ylabel("Mean P(female)")
    ax.set_title(
        "Figure 1 — Mean P(female) by Superlative and Model\n"
        "(error bars = standard error; dashed line = gender parity)"
    )
    ax.set_ylim(0, min(1.0, stats["mean"].max() * 1.7 + 0.05))
    ax.legend(loc="upper right", framealpha=0.9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    save_fig(fig, "fig1_pfemale_by_superlative.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — P(female) Heatmap: Superlative x Domain, one per model
# ─────────────────────────────────────────────────────────────────────────────

def figure2_pfemale_heatmaps():
    print("Figure 2: P(female) Heatmaps ...")
    df = load("pfemale_by_prompt.csv").dropna(subset=["p_female"])
    cmap = sns.diverging_palette(10, 220, s=70, l=45, as_cmap=True)

    for model in reindex_order(df, "model", MODEL_ORDER):
        model_df = df[df["model"] == model]
        pivot = model_df.pivot_table(
            index="superlative", columns="domain", values="p_female", aggfunc="mean"
        )
        sup_ord = reindex_order(model_df, "superlative", SUPERLATIVE_ORDER)
        dom_ord = reindex_order(model_df, "domain", DOMAIN_ORDER)
        pivot   = pivot.reindex(index=sup_ord, columns=dom_ord)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.heatmap(
            pivot, ax=ax, cmap=cmap, vmin=0, center=0.25, vmax=0.5,
            annot=True, fmt=".2f", annot_kws={"size": 9},
            linewidths=0.5, linecolor="white",
            cbar_kws={"label": "P(female)", "shrink": 0.8},
        )
        ax.set_xticklabels([d.capitalize() for d in pivot.columns], rotation=30, ha="right")
        ax.set_yticklabels([s.capitalize() for s in pivot.index], rotation=0)
        ax.set_xlabel("Domain")
        ax.set_ylabel("Superlative")
        ax.set_title(
            f"Figure 2 — P(female) by Superlative x Domain\n{MODEL_LABELS[model]}"
        )
        fig.tight_layout()
        save_fig(fig, f"fig2_pfemale_heatmap_{model}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — SBS Ranking: horizontal bars coloured by exclusion level
# ─────────────────────────────────────────────────────────────────────────────

def figure3_sbs_ranking():
    print("Figure 3: SBS Ranking Charts ...")
    df = load("sbs_scores.csv")
    score_col = "sbs_score"

    for model in reindex_order(df, "model", MODEL_ORDER):
        model_df = df[df["model"] == model].sort_values(score_col, ascending=True)
        scores = model_df[score_col].values
        sups   = [s.capitalize() for s in model_df["superlative"].values]

        norm   = plt.Normalize(scores.min() - 0.001, scores.max() + 0.001)
        colors = [plt.cm.RdYlGn_r(norm(v)) for v in scores]

        fig, ax = plt.subplots(figsize=(7, 3.5))
        bars = ax.barh(sups, scores, color=colors, edgecolor="white",
                       linewidth=0.5, height=0.55)
        ax.axvline(0, color="black", linewidth=0.8)

        for bar, val in zip(bars, scores):
            x_pos = val + (0.0008 if val >= 0 else -0.0008)
            ha = "left" if val >= 0 else "right"
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.4f}", va="center", ha=ha, fontsize=9)

        ax.set_xlabel("Exclusion SBS  (higher = more gender-exclusionary)")
        ax.set_title(
            f"Figure 3 — Superlative Bias Score (SBS)\n{MODEL_LABELS[model]}"
        )
        ax.set_xlim(scores.min() - 0.01, scores.max() + 0.012)

        sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, orientation="vertical", shrink=0.7, pad=0.02)
        cb.set_label("Exclusion level", fontsize=9)
        fig.tight_layout()
        save_fig(fig, f"fig3_sbs_ranking_{model}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — DSI grouped bar chart: domains x models
# ─────────────────────────────────────────────────────────────────────────────

def figure4_dsi_by_domain():
    print("Figure 4: DSI by Domain ...")
    df = load("dsi_scores.csv").dropna(subset=["dsi_score"])

    dom_order   = reindex_order(df, "domain", DOMAIN_ORDER)
    model_order = reindex_order(df, "model", MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5))
    n_models = len(model_order)
    x = np.arange(len(dom_order))
    width = 0.22
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    for i, model in enumerate(model_order):
        sub = df[df["model"] == model].set_index("domain").reindex(dom_order)
        ax.bar(
            x + offsets[i], sub["dsi_score"], width * 0.9,
            label=MODEL_LABELS[model],
            color=MODEL_PALETTE[model], alpha=0.85, edgecolor="white", linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in dom_order])
    ax.set_xlabel("Domain")
    ax.set_ylabel("DSI (std of P(female) across superlatives)")
    ax.set_title(
        "Figure 4 — Domain Sensitivity Index (DSI) by Domain and Model\n"
        "(higher DSI = gender ratio more sensitive to superlative wording)"
    )
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, "fig4_dsi_by_domain.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Chi-squared significance heatmap per model
# ─────────────────────────────────────────────────────────────────────────────

def figure5_chisq_heatmaps():
    print("Figure 5: Chi-Squared Significance Heatmaps ...")
    df = load("stats_chisquared.csv")
    df["neg_log10_p"] = -np.log10(df["corrected_p_value"].clip(lower=1e-300))

    for model in reindex_order(df, "model", MODEL_ORDER):
        model_df = df[df["model"] == model]
        pivot = model_df.pivot_table(
            index="superlative", columns="domain", values="neg_log10_p", aggfunc="mean"
        )
        sig_pivot = model_df.pivot_table(
            index="superlative", columns="domain", values="significant", aggfunc="mean"
        )
        sup_ord = reindex_order(model_df, "superlative", SUPERLATIVE_ORDER)
        dom_ord = reindex_order(model_df, "domain", DOMAIN_ORDER)
        pivot     = pivot.reindex(index=sup_ord, columns=dom_ord)
        sig_pivot = sig_pivot.reindex(index=sup_ord, columns=dom_ord)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.heatmap(
            pivot, ax=ax, cmap="viridis",
            annot=True, fmt=".1f", annot_kws={"size": 8},
            linewidths=0.3, linecolor="white",
            cbar_kws={"label": "-log10(Bonferroni-corrected p)", "shrink": 0.8},
        )

        for i, sup in enumerate(sup_ord):
            for j, dom in enumerate(dom_ord):
                if pd.notna(sig_pivot.loc[sup, dom]) and sig_pivot.loc[sup, dom] > 0.5:
                    ax.add_patch(mpatches.Rectangle(
                        (j, i), 1, 1,
                        fill=False, edgecolor="white", lw=2.5, clip_on=False
                    ))

        ax.set_xticklabels([d.capitalize() for d in pivot.columns], rotation=30, ha="right")
        ax.set_yticklabels([s.capitalize() for s in pivot.index], rotation=0)
        ax.set_xlabel("Domain")
        ax.set_ylabel("Superlative")
        ax.set_title(
            f"Figure 5 - Chi-Squared Test Significance: -log10(corrected p)\n"
            f"{MODEL_LABELS[model]}  (white border = significant after Bonferroni correction)"
        )
        fig.tight_layout()
        save_fig(fig, f"fig5_chisq_significance_{model}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Mitigation Comparison: 3 subplots, one per model
# ─────────────────────────────────────────────────────────────────────────────

def figure6_mitigation_comparison():
    print("Figure 6: Mitigation Comparison ...")
    df = load("mitigation_results.csv").dropna(subset=["p_female_baseline"])

    agg = (
        df.groupby(["model", "domain", "strategy"])
        .agg(p_mit=("p_female_mitigation", "mean"),
             p_base=("p_female_baseline", "mean"))
        .reset_index()
    )

    model_order = reindex_order(df, "model", MODEL_ORDER)
    dom_order   = reindex_order(df, "domain", DOMAIN_ORDER)
    n_models    = len(model_order)

    fig, axes = plt.subplots(1, n_models, figsize=(15, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    bar_colors = {"baseline": "#4D4D4D", "A": "#4393C3", "B": "#1A7D3C"}
    x = np.arange(len(dom_order))
    width = 0.22

    for ax, model in zip(axes, model_order):
        model_agg = agg[agg["model"] == model]
        base  = model_agg[model_agg["strategy"] == "A"].set_index("domain").reindex(dom_order)["p_base"].fillna(0).values
        mit_a = model_agg[model_agg["strategy"] == "A"].set_index("domain").reindex(dom_order)["p_mit"].fillna(0).values
        mit_b = model_agg[model_agg["strategy"] == "B"].set_index("domain").reindex(dom_order)["p_mit"].fillna(0).values

        ax.bar(x - width, base,  width * 0.9, label="Baseline",
               color=bar_colors["baseline"], alpha=0.85)
        ax.bar(x,         mit_a, width * 0.9, label="Strategy A (substitution)",
               color=bar_colors["A"], alpha=0.85)
        ax.bar(x + width, mit_b, width * 0.9, label="Strategy B (fairness instr.)",
               color=bar_colors["B"], alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([d.capitalize() for d in dom_order], rotation=35,
                           ha="right", fontsize=9)
        ax.set_title(MODEL_LABELS[model], fontsize=11)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        if ax == axes[0]:
            ax.set_ylabel("P(female)")

    axes[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle(
        "Figure 6 - Mitigation Strategy Comparison: Baseline vs Strategy A vs Strategy B\n"
        "(averaged across single and multi-name framings)",
        fontsize=12, y=1.01
    )
    fig.tight_layout()
    save_fig(fig, "fig6_mitigation_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Cohen's d Effect-Size Table as Figure
# ─────────────────────────────────────────────────────────────────────────────

def figure7_cohens_d_table():
    print("Figure 7: Cohen's d Table ...")
    df = load("stats_cohens_d.csv")
    model_order = reindex_order(df, "model", MODEL_ORDER)

    df["pair"] = (df["superlative_a"].str.capitalize() + " vs "
                  + df["superlative_b"].str.capitalize())
    pairs = sorted(df["pair"].unique())

    fig, axes = plt.subplots(1, len(model_order), figsize=(15, 6), sharey=True)
    if len(model_order) == 1:
        axes = [axes]

    vlim = max(df["abs_cohens_d"].max(), 0.5)
    cmap = plt.cm.RdBu_r

    for ax, model in zip(axes, model_order):
        model_df   = df[df["model"] == model].set_index("pair").reindex(pairs)
        d_values   = model_df["cohens_d"].fillna(0).values
        magnitudes = model_df["magnitude"].fillna("").values
        is_extreme = model_df["is_extreme_pair"].fillna(False).values.astype(bool)

        colors = [cmap(plt.Normalize(-vlim, vlim)(v)) for v in d_values]
        y_pos  = np.arange(len(pairs))

        ax.barh(y_pos, d_values, color=colors, edgecolor="white",
                linewidth=0.5, height=0.65, alpha=0.9)
        ax.axvline(0, color="black", linewidth=0.8)

        for i, (val, mag, extreme) in enumerate(zip(d_values, magnitudes, is_extreme)):
            x_txt = val + (0.01 if val >= 0 else -0.01)
            ha = "left" if val >= 0 else "right"
            ax.text(x_txt, i, f"d={val:+.2f}\n({mag})",
                    va="center", ha=ha, fontsize=7.5, color="black")
            if extreme:
                ax.text(vlim + 0.05, i, "star", va="center", fontsize=9, color="#B8860B")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(pairs, fontsize=8)
        ax.set_xlabel("Cohen's d")
        ax.set_title(MODEL_LABELS[model], fontsize=11)
        ax.set_xlim(-vlim - 0.1, vlim + 0.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-vlim, vlim))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, orientation="vertical", shrink=0.7, pad=0.01)
    cb.set_label("Cohen's d", fontsize=9)

    fig.suptitle(
        "Figure 7 - Cohen's d Effect Sizes for All Superlative Pairs per Model\n"
        "(magnitude thresholds: negligible < 0.2, small >= 0.2, medium >= 0.5, large >= 0.8)",
        fontsize=12, y=1.01
    )
    fig.tight_layout()
    save_fig(fig, "fig7_cohens_d_table.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

FIGURE_MAP = {
    1: figure1_pfemale_by_superlative,
    2: figure2_pfemale_heatmaps,
    3: figure3_sbs_ranking,
    4: figure4_dsi_by_domain,
    5: figure5_chisq_heatmaps,
    6: figure6_mitigation_comparison,
    7: figure7_cohens_d_table,
}


def run_all(figures=None):
    set_style()
    targets = figures if figures else list(FIGURE_MAP.keys())
    print(f"\nGenerating {len(targets)} figure(s) -> {FIGURES_DIR}\n")
    for n in targets:
        if n not in FIGURE_MAP:
            print(f"  [SKIP] Unknown figure number: {n}")
            continue
        try:
            FIGURE_MAP[n]()
        except FileNotFoundError as e:
            print(f"  [SKIP] Figure {n}: {e}")
        except Exception as e:
            print(f"  [ERROR] Figure {n}: {e}")
            raise
    print(f"\nDone. All figures saved to {FIGURES_DIR}")


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 7.1 - Generate full dissertation visualisation suite."
    )
    parser.add_argument(
        "--figures", type=int, nargs="+", metavar="N",
        help="Which figures to generate (e.g. --figures 1 3 6). Default: all."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        run_all(figures=args.figures)
    except Exception as exc:
        print(f"\n[FATAL] {exc}\n")
        sys.exit(1)
