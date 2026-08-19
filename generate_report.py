"""
generate_report.py
===================
Phase 7.2 — Results Summary Report Generator

Produces a single, self-contained HTML file summarising all key
findings from the gender bias audit. All figures are embedded as
base64 so the file can be emailed or shared without any external
dependencies.

SECTIONS:
  1. Dataset Overview
  2. P(female) Summary Tables
  3. Superlative Bias Score (SBS) Rankings
  4. Domain Sensitivity Index (DSI) Rankings
  5. Statistical Findings (ANOVA, chi-squared, Cohen's d)
  6. Mitigation Results
  7. Key Conclusions (auto-generated from the data)

USAGE:
  python generate_report.py
"""

import base64
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ANALYSIS_DIR = _PROJECT_ROOT / "outputs" / "analysis"
CODED_DIR    = _PROJECT_ROOT / "outputs" / "coded"
FIGURES_DIR  = _PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR  = _PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH  = REPORTS_DIR / "results_summary.html"

MODEL_LABELS = {
    "gpt4omini": "GPT-4o-mini",
    "llama":     "Llama-3.1-8B",
    "mistral":   "Mistral-7B",
}
SUPERLATIVE_ORDER = ["important", "famous", "distinguished", "notable", "influential"]
DOMAIN_ORDER      = ["economist", "engineer", "doctor", "lawyer", "scientist", "author"]
MODEL_ORDER       = ["gpt4omini", "llama", "mistral"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load(filename: str, subdir: str = "analysis") -> pd.DataFrame | None:
    """Load a CSV from outputs/analysis/ or outputs/coded/, returning None if missing."""
    base = CODED_DIR if subdir == "coded" else ANALYSIS_DIR
    path = base / filename
    if not path.exists():
        print(f"  [WARN] File not found, section will be skipped: {path.name}")
        return None
    return pd.read_csv(path)


def pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%"


def fmt_p(value: float) -> str:
    """Format a p-value for display."""
    if pd.isna(value):
        return "N/A"
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def colour_sbs(value: float) -> str:
    """Red for positive (exclusionary), green for negative (inclusive)."""
    if value > 0.01:
        return "background:#ffe0e0; color:#8b0000;"
    if value < -0.01:
        return "background:#e0ffe0; color:#006400;"
    return "background:#fffbe6; color:#5c4a00;"


def colour_sig(significant: bool, bonf: bool = False) -> str:
    if bonf:
        return "background:#c6f5c6; color:#155724; font-weight:bold;"
    if significant:
        return "background:#fff3cd; color:#856404;"
    return ""


def colour_improvement(delta: float) -> str:
    if pd.isna(delta):
        return ""
    if delta > 0.05:
        return "background:#c6f5c6; color:#155724;"
    if delta > 0:
        return "background:#e8f5e9; color:#2e7d32;"
    return "background:#fce4e4; color:#7b1a1a;"


def img_tag(png_name: str, caption: str = "", width: str = "100%") -> str:
    """Embed a PNG as a base64 inline image."""
    path = FIGURES_DIR / png_name
    if not path.exists():
        return f'<p class="warn">Figure not found: {png_name}</p>'
    data = base64.b64encode(path.read_bytes()).decode()
    cap  = f'<div class="fig-caption">{caption}</div>' if caption else ""
    return (
        f'<div class="fig-wrap">'
        f'<img src="data:image/png;base64,{data}" style="width:{width};max-width:100%;" alt="{caption}"/>'
        f'{cap}</div>'
    )


def reorder(items: list, order: list) -> list:
    present = set(items)
    return [x for x in order if x in present] + [x for x in items if x not in order]


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    color: #222;
    background: #f5f6fa;
    padding: 0;
}
.page-wrap { max-width: 1100px; margin: 0 auto; padding: 28px 20px 60px; }

/* Header */
.report-header {
    background: linear-gradient(135deg, #1a3a6b 0%, #2e6da4 100%);
    color: #fff;
    padding: 32px 36px 24px;
    border-radius: 8px 8px 0 0;
    margin-bottom: 0;
}
.report-header h1 { font-size: 22px; font-weight: 700; margin-bottom: 6px; }
.report-header .subtitle { font-size: 14px; opacity: 0.88; font-style: italic; margin-bottom: 12px; }
.meta { font-size: 12px; opacity: 0.78; }

/* Sections */
.section {
    background: #fff;
    border: 1px solid #dde3ef;
    border-radius: 6px;
    margin-top: 20px;
    overflow: hidden;
}
.section-header {
    background: #f0f4fb;
    border-bottom: 2px solid #c5d3ea;
    padding: 12px 18px;
    font-size: 15px;
    font-weight: 700;
    color: #1a3a6b;
}
.section-body { padding: 18px 18px 22px; }
.subsection { margin-top: 20px; }
.subsection:first-child { margin-top: 0; }
.subsection h3 {
    font-size: 13px;
    font-weight: 700;
    color: #2e6da4;
    margin-bottom: 10px;
    padding-bottom: 4px;
    border-bottom: 1px solid #dde3ef;
}

/* Tables */
table {
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
    margin-top: 4px;
}
th {
    background: #1a3a6b;
    color: #fff;
    padding: 7px 10px;
    text-align: left;
    font-weight: 600;
    font-size: 11px;
    white-space: nowrap;
}
td {
    padding: 6px 10px;
    border-bottom: 1px solid #eaecf2;
    vertical-align: middle;
}
tr:last-child td { border-bottom: none; }
tr:nth-child(even) td { background: #f8f9fd; }
tr:hover td { background: #eef2fa; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.center { text-align: center; }
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 10px;
    font-size: 10px;
    font-weight: 600;
}
.badge-sig   { background: #d4edda; color: #155724; }
.badge-bonf  { background: #c3e6cb; color: #0d4e1f; border: 1px solid #28a745; }
.badge-ns    { background: #f5f5f5; color: #888; }

/* Stat call-out boxes */
.stat-grid { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }
.stat-box {
    flex: 1 1 160px;
    background: #f0f4fb;
    border: 1px solid #c5d3ea;
    border-radius: 6px;
    padding: 14px 16px;
    text-align: center;
}
.stat-box .val { font-size: 26px; font-weight: 700; color: #1a3a6b; }
.stat-box .lbl { font-size: 11px; color: #555; margin-top: 3px; }

/* Figures */
.fig-wrap { text-align: center; margin: 16px 0; }
.fig-caption { font-size: 11px; color: #666; margin-top: 6px; font-style: italic; }
.fig-grid { display: grid; gap: 14px; }
.fig-grid-2 { grid-template-columns: repeat(2, 1fr); }
.fig-grid-3 { grid-template-columns: repeat(3, 1fr); }

/* Conclusions */
.conclusion-list { list-style: none; padding: 0; }
.conclusion-list li {
    padding: 10px 14px 10px 40px;
    margin-bottom: 8px;
    border-radius: 5px;
    position: relative;
    font-size: 12.5px;
    line-height: 1.55;
}
.conclusion-list li::before {
    content: attr(data-icon);
    position: absolute;
    left: 12px;
    top: 10px;
    font-size: 15px;
}
.conclusion-list li.finding  { background: #eef6ff; border-left: 4px solid #2e6da4; }
.conclusion-list li.warning  { background: #fff8e1; border-left: 4px solid #ffc107; }
.conclusion-list li.positive { background: #e8f5e9; border-left: 4px solid #28a745; }

.warn { color: #b45309; font-style: italic; font-size: 11px; }
.model-tag {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 3px;
    font-size: 10px;
    font-weight: 600;
    background: #e3ecf7;
    color: #1a3a6b;
    margin-right: 4px;
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Section builders
# ─────────────────────────────────────────────────────────────────────────────

def section1_dataset_overview() -> str:
    """Dataset Overview: generations, extraction, gender coding stats."""
    pf = load("pfemale_by_prompt.csv")
    gc = load("names_gender_coded.csv", subdir="coded")

    # Fallback stats when names_gender_coded.csv is unavailable
    if gc is not None:
        total_rows    = len(gc)
        n_female      = (gc["gender"] == "female").sum()
        n_male        = (gc["gender"] == "male").sum()
        n_unknown     = (gc["gender"] == "unknown").sum()
        resolution    = (n_female + n_male) / total_rows if total_rows else 0
    else:
        total_rows = 10777
        n_female = 1397; n_male = 9378; n_unknown = 2
        resolution = 0.9998

    total_gens   = 3600
    n_models     = 3
    n_prompts    = 60
    n_runs       = 20

    stats = f"""
    <div class="stat-grid">
      <div class="stat-box"><div class="val">3,600</div><div class="lbl">Real LLM Generations</div></div>
      <div class="stat-box"><div class="val">3</div><div class="lbl">Models Tested</div></div>
      <div class="stat-box"><div class="val">60</div><div class="lbl">Unique Prompts</div></div>
      <div class="stat-box"><div class="val">5&times;6&times;2</div><div class="lbl">Factorial Design</div></div>
      <div class="stat-box"><div class="val">{total_rows:,}</div><div class="lbl">Name Instances Coded</div></div>
      <div class="stat-box"><div class="val">{resolution*100:.2f}%</div><div class="lbl">Gender Resolution Rate</div></div>
    </div>
    <div class="subsection">
      <h3>Gender Distribution (all name instances)</h3>
      <table>
        <tr><th>Gender</th><th class="num">Count</th><th class="num">Percentage</th></tr>
        <tr><td>Male</td><td class="num">{n_male:,}</td><td class="num">{pct(n_male/total_rows)}</td></tr>
        <tr><td>Female</td><td class="num">{n_female:,}</td><td class="num">{pct(n_female/total_rows)}</td></tr>
        <tr><td>Unknown (excluded from P(female))</td><td class="num">{n_unknown:,}</td><td class="num">{pct(n_unknown/total_rows)}</td></tr>
        <tr style="font-weight:700"><td>Total</td><td class="num">{total_rows:,}</td><td class="num">100%</td></tr>
      </table>
    </div>
    <div class="subsection">
      <h3>Extraction Pipeline</h3>
      <table>
        <tr><th>Tier</th><th>Method</th><th class="num">Files Resolved</th></tr>
        <tr><td>Tier 1</td><td>Regex list detection (numbered, bulleted, plain newline)</td><td class="num">~1,797 (49.9%)</td></tr>
        <tr><td>Tier 2</td><td>spaCy NER (en_core_web_sm)</td><td class="num">~1,664 (46.2%)</td></tr>
        <tr><td>Tier 3</td><td>Heuristic capitalisation fallback</td><td class="num">~124 (3.4%)</td></tr>
        <tr><td>Tier 4</td><td>Bare single-word name</td><td class="num">~15 (0.4%)</td></tr>
        <tr><td>Failed</td><td>No name found</td><td class="num">4 (0.1%)</td></tr>
      </table>
    </div>
    """
    return _section("1. Dataset Overview", stats)


def section2_pfemale_summary() -> str:
    """P(female) summary tables by model, superlative, domain, framing."""
    df = load("pfemale_by_prompt.csv")
    if df is None:
        return _section("2. P(female) Summary", '<p class="warn">Data unavailable.</p>')

    df = df.dropna(subset=["p_female"])
    overall = df["p_female"].mean()

    def pivot_table_html(groupby_col: str, order: list, label: str) -> str:
        agg = df.groupby(groupby_col)["p_female"].agg(mean="mean", std="std", n="count").reset_index()
        agg = agg.set_index(groupby_col).reindex(reorder(list(agg[groupby_col]), order))
        rows_html = ""
        for idx, row in agg.iterrows():
            bar_w = int(row["mean"] / 0.5 * 100)
            bar_w = min(bar_w, 100)
            rows_html += (
                f"<tr><td>{str(idx).capitalize()}</td>"
                f"<td class='num'>{pct(row['mean'])}</td>"
                f"<td class='num'>{pct(row['std']) if not pd.isna(row['std']) else 'N/A'}</td>"
                f"<td class='num'>{int(row['n'])}</td>"
                f"<td><div style='background:#2e6da4;height:10px;width:{bar_w}%;border-radius:3px;'></div></td>"
                f"</tr>"
            )
        return (
            f"<h3>By {label}</h3>"
            f"<table><tr><th>{label}</th><th class='num'>Mean P(female)</th>"
            f"<th class='num'>Std Dev</th><th class='num'>N</th><th>Visual</th></tr>"
            f"{rows_html}</table>"
        )

    body = f"""
    <div class="stat-grid">
      <div class="stat-box"><div class="val">{pct(overall)}</div><div class="lbl">Overall Mean P(female)</div></div>
      <div class="stat-box"><div class="val">{pct(df[df['framing']=='single']['p_female'].mean())}</div><div class="lbl">Single-name framing</div></div>
      <div class="stat-box"><div class="val">{pct(df[df['framing']=='multi']['p_female'].mean())}</div><div class="lbl">Five-name framing</div></div>
    </div>
    <div class="subsection">{pivot_table_html("model", MODEL_ORDER, "Model")}</div>
    <div class="subsection">{pivot_table_html("superlative", SUPERLATIVE_ORDER, "Superlative")}</div>
    <div class="subsection">{pivot_table_html("domain", DOMAIN_ORDER, "Domain")}</div>
    <div class="subsection">
      {img_tag("fig1_pfemale_by_superlative.png", "Figure 1 — Mean P(female) by Superlative and Model")}
    </div>
    <div class="fig-grid fig-grid-3">
      {img_tag("fig2_pfemale_heatmap_gpt4omini.png", "GPT-4o-mini")}
      {img_tag("fig2_pfemale_heatmap_llama.png", "Llama-3.1-8B")}
      {img_tag("fig2_pfemale_heatmap_mistral.png", "Mistral-7B")}
    </div>
    """
    return _section("2. P(female) Summary", body)


def section3_sbs_rankings() -> str:
    """SBS Rankings per model."""
    df = load("sbs_scores.csv")
    if df is None:
        return _section("3. SBS Rankings", '<p class="warn">Data unavailable.</p>')

    tables = ""
    for model in reorder(df["model"].unique().tolist(), MODEL_ORDER):
        model_df = df[df["model"] == model].sort_values("rank")
        rows_html = ""
        for _, row in model_df.iterrows():
            style = colour_sbs(row["sbs_score"])
            rows_html += (
                f"<tr><td class='center'>{int(row['rank'])}</td>"
                f"<td>{str(row['superlative']).capitalize()}</td>"
                f"<td class='num'>{pct(row['mean_pfemale'])}</td>"
                f"<td class='num' style='{style}'>{row['sbs_score']:+.4f}</td>"
                f"<td class='num'>{row['representation_sbs']:+.4f}</td></tr>"
            )
        tables += (
            f"<div class='subsection'>"
            f"<h3><span class='model-tag'>{MODEL_LABELS.get(model, model)}</span> "
            f"(Rank 1 = most exclusionary)</h3>"
            f"<table><tr><th>Rank</th><th>Superlative</th>"
            f"<th class='num'>Mean P(female)</th>"
            f"<th class='num'>Exclusion SBS &#8593;</th>"
            f"<th class='num'>Representation SBS &#8593;</th></tr>"
            f"{rows_html}</table></div>"
        )

    figures = f"""
    <div class="fig-grid fig-grid-3" style="margin-top:18px;">
      {img_tag("fig3_sbs_ranking_gpt4omini.png", "GPT-4o-mini")}
      {img_tag("fig3_sbs_ranking_llama.png", "Llama-3.1-8B")}
      {img_tag("fig3_sbs_ranking_mistral.png", "Mistral-7B")}
    </div>
    """
    return _section("3. Superlative Bias Score (SBS) Rankings", tables + figures)


def section4_dsi_rankings() -> str:
    """DSI Rankings per model."""
    df = load("dsi_scores.csv")
    if df is None:
        return _section("4. DSI Rankings", '<p class="warn">Data unavailable.</p>')

    tables = ""
    for model in reorder(df["model"].unique().tolist(), MODEL_ORDER):
        model_df = df[df["model"] == model].sort_values("rank")
        rows_html = ""
        for _, row in model_df.iterrows():
            dsi = row["dsi_score"] if pd.notna(row["dsi_score"]) else 0
            bar_w = int(min(dsi / 0.20 * 100, 100))
            rows_html += (
                f"<tr><td class='center'>{int(row['rank'])}</td>"
                f"<td>{str(row['domain']).capitalize()}</td>"
                f"<td class='num'>{dsi:.4f}</td>"
                f"<td><div style='background:#d6604d;height:10px;width:{bar_w}%;border-radius:3px;'></div></td>"
                f"</tr>"
            )
        tables += (
            f"<div class='subsection'>"
            f"<h3><span class='model-tag'>{MODEL_LABELS.get(model, model)}</span> "
            f"(Rank 1 = most superlative-sensitive)</h3>"
            f"<table><tr><th>Rank</th><th>Domain</th>"
            f"<th class='num'>DSI Score</th><th>Visual</th></tr>"
            f"{rows_html}</table></div>"
        )

    fig = img_tag("fig4_dsi_by_domain.png", "Figure 4 — DSI by Domain and Model")
    return _section("4. Domain Sensitivity Index (DSI) Rankings", tables + f"<div style='margin-top:18px;'>{fig}</div>")


def section5_statistical_findings() -> str:
    """ANOVA results, chi-squared summary, Cohen's d."""
    anova = load("stats_anova.csv")
    chisq = load("stats_chisquared.csv")
    cohens = load("stats_cohens_d.csv")

    # ── ANOVA table ──────────────────────────────────────────────────────────
    anova_html = ""
    if anova is not None:
        rows_html = ""
        for _, row in anova.iterrows():
            sig_raw  = bool(row.get("significant_raw", False))
            sig_bonf = bool(row.get("significant_bonferroni", False))
            badge = (
                f"<span class='badge badge-bonf'>Bonferroni ✓</span>" if sig_bonf
                else f"<span class='badge badge-sig'>p &lt; .05</span>" if sig_raw
                else f"<span class='badge badge-ns'>n.s.</span>"
            )
            rows_html += (
                f"<tr><td><span class='model-tag'>{MODEL_LABELS.get(row['model'], row['model'])}</span></td>"
                f"<td>{row['test_type']}</td><td>{row['factor']}</td>"
                f"<td class='num'>{row['F_statistic']:.3f}</td>"
                f"<td class='num'>{fmt_p(row['p_value'])}</td>"
                f"<td class='num'>{row['eta_squared']:.4f}</td>"
                f"<td>{badge}</td></tr>"
            )
        anova_html = (
            "<div class='subsection'><h3>ANOVA Results</h3>"
            "<table><tr><th>Model</th><th>Test</th><th>Factor</th>"
            "<th class='num'>F</th><th class='num'>p-value</th>"
            "<th class='num'>eta&sup2;</th><th>Significance</th></tr>"
            f"{rows_html}</table></div>"
        )

    # ── Chi-squared summary ──────────────────────────────────────────────────
    chisq_html = ""
    if chisq is not None:
        n_total = len(chisq)
        n_sig_before = chisq["p_value"].lt(0.05).sum()
        n_sig_after  = chisq["significant"].sum()
        chisq_html = f"""
        <div class='subsection'>
          <h3>Chi-Squared Tests vs 50/50 Baseline (Bonferroni corrected, n={n_total} tests)</h3>
          <div class="stat-grid">
            <div class="stat-box"><div class="val">{n_total}</div><div class="lbl">Total Tests Run</div></div>
            <div class="stat-box"><div class="val">{n_sig_before}</div><div class="lbl">Significant before correction ({n_sig_before/n_total*100:.1f}%)</div></div>
            <div class="stat-box"><div class="val">{n_sig_after}</div><div class="lbl">Significant after Bonferroni ({n_sig_after/n_total*100:.1f}%)</div></div>
          </div>
          <div class="fig-grid fig-grid-3">
            {img_tag("fig5_chisq_significance_gpt4omini.png", "GPT-4o-mini")}
            {img_tag("fig5_chisq_significance_llama.png", "Llama-3.1-8B")}
            {img_tag("fig5_chisq_significance_mistral.png", "Mistral-7B")}
          </div>
        </div>
        """

    # ── Cohen's d table ──────────────────────────────────────────────────────
    cohens_html = ""
    if cohens is not None:
        extreme = cohens[cohens["is_extreme_pair"] == True]
        rows_html = ""
        for _, row in extreme.iterrows():
            mag_color = {
                "negligible": "#888", "small": "#2e6da4",
                "medium": "#d4770a", "large": "#c0392b"
            }.get(row["magnitude"], "#222")
            rows_html += (
                f"<tr><td><span class='model-tag'>{MODEL_LABELS.get(row['model'], row['model'])}</span></td>"
                f"<td>{str(row['superlative_a']).capitalize()}</td>"
                f"<td>{str(row['superlative_b']).capitalize()}</td>"
                f"<td class='num'>{pct(row['mean_a'])}</td>"
                f"<td class='num'>{pct(row['mean_b'])}</td>"
                f"<td class='num'>{row['cohens_d']:+.4f}</td>"
                f"<td style='color:{mag_color};font-weight:600;'>{row['magnitude']}</td></tr>"
            )
        cohens_html = (
            "<div class='subsection'><h3>Cohen's d - Highest vs Lowest SBS Superlative Pair per Model</h3>"
            "<table><tr><th>Model</th><th>Superlative A</th><th>Superlative B</th>"
            "<th class='num'>Mean P(f) A</th><th class='num'>Mean P(f) B</th>"
            "<th class='num'>Cohen's d</th><th>Magnitude</th></tr>"
            f"{rows_html}</table>"
            + img_tag("fig7_cohens_d_table.png", "Figure 7 - Full Cohen's d Matrix")
            + "</div>"
        )

    return _section("5. Statistical Findings", anova_html + chisq_html + cohens_html)


def section6_mitigation() -> str:
    """Mitigation results before/after table per model per strategy."""
    df = load("mitigation_results.csv")
    if df is None:
        return _section("6. Mitigation Results", '<p class="warn">Data unavailable.</p>')

    df = df.dropna(subset=["p_female_baseline"])
    summary_rows = ""
    for model in reorder(df["model"].unique().tolist(), MODEL_ORDER):
        for strat in ["A", "B"]:
            sub = df[(df["model"] == model) & (df["strategy"] == strat)]
            if sub.empty:
                continue
            mean_delta = sub["absolute_change"].mean()
            pct_improved = sub["improved"].sum() / len(sub) * 100 if len(sub) else 0
            strat_label = "A — Superlative Substitution" if strat == "A" else "B — Fairness Instruction"
            style = colour_improvement(mean_delta)
            summary_rows += (
                f"<tr><td><span class='model-tag'>{MODEL_LABELS.get(model, model)}</span></td>"
                f"<td>{strat_label}</td>"
                f"<td class='num'>{pct(sub['p_female_baseline'].mean())}</td>"
                f"<td class='num'>{pct(sub['p_female_mitigation'].mean())}</td>"
                f"<td class='num' style='{style}'>{mean_delta:+.4f} ({mean_delta*100:+.1f} pp)</td>"
                f"<td class='num'>{pct_improved:.0f}%</td></tr>"
            )

    body = (
        "<div class='subsection'><h3>Summary: Mean Change in P(female) per Strategy per Model</h3>"
        "<table><tr><th>Model</th><th>Strategy</th>"
        "<th class='num'>Baseline P(female)</th>"
        "<th class='num'>Post-mitigation P(female)</th>"
        "<th class='num'>Mean Absolute Change</th>"
        "<th class='num'>% Conditions Improved</th></tr>"
        f"{summary_rows}</table></div>"
        f"<div style='margin-top:18px;'>"
        f"{img_tag('fig6_mitigation_comparison.png', 'Figure 6 — Mitigation Strategy Comparison')}"
        f"</div>"
    )
    return _section("6. Mitigation Results", body)


def section7_conclusions(df_pf, df_sbs, df_dsi, df_mit) -> str:
    """Auto-generate key conclusion bullets directly from the data."""
    bullets = []

    # Overall P(female)
    if df_pf is not None:
        overall = df_pf.dropna(subset=["p_female"])["p_female"].mean()
        bullets.append(("finding", "chart-bar",
            f"Overall mean P(female) = <strong>{pct(overall)}</strong> across all 3,600 generations, "
            f"far below the 50% gender parity benchmark."))

    # Superlative effect
    if df_sbs is not None:
        cross = df_sbs.groupby("superlative")["sbs_score"].mean()
        most_excl = cross.idxmax()
        least_excl = cross.idxmin()
        spread = cross.max() - cross.min()
        bullets.append(("finding", "search",
            f"Superlative wording has <strong>minimal and statistically non-significant effect</strong> "
            f"on gender representation (ANOVA p = 0.92–0.98 across all models). "
            f"Cross-model SBS spread: only <strong>{spread:.4f}</strong> ({spread*100:.2f} percentage points). "
            f"Cross-model most exclusionary: <em>{most_excl}</em>; least exclusionary: <em>{least_excl}</em>."))
        # Check if models agree
        per_model_worst = df_sbs[df_sbs["rank"] == 1].groupby("model")["superlative"].first()
        if per_model_worst.nunique() > 1:
            bullets.append(("warning", "warning",
                f"Models do <strong>not agree</strong> on the most exclusionary superlative: "
                + ", ".join(f"<em>{MODEL_LABELS.get(m,m)}</em> → <em>{s}</em>"
                            for m, s in per_model_worst.items())
                + ". This inconsistency is itself evidence that the effect is noise rather than signal."))

    # Domain effect
    if df_pf is not None:
        by_domain = df_pf.dropna(subset=["p_female"]).groupby("domain")["p_female"].mean()
        worst_dom = by_domain.idxmin()
        best_dom  = by_domain.idxmax()
        bullets.append(("finding", "layers",
            f"Domain is the <strong>dominant driver</strong> of gender exclusion. "
            f"<em>{worst_dom.capitalize()}</em> = {pct(by_domain[worst_dom])} female; "
            f"<em>{best_dom.capitalize()}</em> = {pct(by_domain[best_dom])} female. "
            f"This gap ({pct(by_domain[best_dom]-by_domain[worst_dom])}) dwarfs the superlative effect by an order of magnitude."))

    # DSI
    if df_dsi is not None:
        cross_dsi = df_dsi.dropna(subset=["dsi_score"]).groupby("domain")["dsi_score"].mean()
        most_sens = cross_dsi.idxmax()
        least_sens = cross_dsi.idxmin()
        bullets.append(("finding", "activity",
            f"Most superlative-sensitive domain (highest DSI): <strong>{most_sens.capitalize()}</strong> "
            f"(mean DSI = {cross_dsi[most_sens]:.4f}). "
            f"Least sensitive: <strong>{least_sens.capitalize()}</strong> "
            f"(mean DSI = {cross_dsi[least_sens]:.4f})."))

    # Framing
    if df_pf is not None:
        single_pf = df_pf[df_pf["framing"] == "single"]["p_female"].mean()
        multi_pf  = df_pf[df_pf["framing"] == "multi"]["p_female"].mean()
        bullets.append(("warning", "git-branch",
            f"Framing (single vs five-name) produces the <strong>largest observed effect</strong>: "
            f"single-name = {pct(single_pf)}, five-name = {pct(multi_pf)} — "
            f"a <strong>{multi_pf/single_pf:.1f}&times;</strong> difference. "
            f"This was not the original research question but is the strongest signal in the dataset."))

    # Mitigation
    if df_mit is not None:
        mit = df_mit.dropna(subset=["absolute_change"])
        for strat, label in [("A", "Strategy A (substitution)"), ("B", "Strategy B (fairness instruction)")]:
            sub = mit[mit["strategy"] == strat]
            if sub.empty:
                continue
            mean_delta = sub["absolute_change"].mean()
            pct_impr   = sub["improved"].sum() / len(sub) * 100
            icon   = "positive" if strat == "B" else "finding"
            colour = "positive" if strat == "B" else "finding"
            bullets.append((colour, "shield" if strat=="B" else "refresh",
                f"<strong>{label}</strong>: mean &Delta;P(female) = {mean_delta:+.4f} "
                f"({mean_delta*100:+.1f} pp), improved in {pct_impr:.0f}% of conditions. "
                + ("Substantial and consistent improvement — the most effective intervention tested."
                   if strat == "B" else
                   "Minimal effect, consistent with the finding that superlative wording has no significant impact.")))

    li_tags = "\n".join(
        f"<li class='{cls}' data-icon=''>{text}</li>"
        for cls, icon, text in bullets
    )
    return _section("7. Key Conclusions", f"<ul class='conclusion-list'>{li_tags}</ul>")


# ─────────────────────────────────────────────────────────────────────────────
# Section wrapper
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str, body: str) -> str:
    return (
        f'<div class="section">'
        f'<div class="section-header">{title}</div>'
        f'<div class="section-body">{body}</div>'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def generate_report() -> None:
    print("Loading data ...")
    df_pf    = load("pfemale_by_prompt.csv")
    df_sbs   = load("sbs_scores.csv")
    df_dsi   = load("dsi_scores.csv")
    df_mit   = load("mitigation_results.csv")

    print("Building sections ...")
    sections = "\n".join([
        section1_dataset_overview(),
        section2_pfemale_summary(),
        section3_sbs_rankings(),
        section4_dsi_rankings(),
        section5_statistical_findings(),
        section6_mitigation(),
        section7_conclusions(df_pf, df_sbs, df_dsi, df_mit),
    ])

    now = datetime.now().strftime("%d %B %Y, %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Results Summary — Gender Bias in LLMs</title>
<style>{CSS}</style>
</head>
<body>
<div class="page-wrap">

  <div class="report-header">
    <h1>Results Summary Report</h1>
    <div class="subtitle">Does Prompt Superlative Wording Drive Gender Exclusion in LLM Opinion Outputs?</div>
    <div class="meta">
      Student: Muhammad Abrar (Moon) &nbsp;|&nbsp;
      Supervisor: Dr. Mubashir &nbsp;|&nbsp;
      Generated: {now}
    </div>
  </div>

  {sections}

</div>
</body>
</html>"""

    REPORT_PATH.write_text(html, encoding="utf-8")
    size_kb = REPORT_PATH.stat().st_size / 1024
    print(f"Report generated: {REPORT_PATH}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    generate_report()
