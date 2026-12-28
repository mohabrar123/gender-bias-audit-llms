"""Journal figures (300 dpi PNG + TIFF). Usage: python3 -I figures.py <outputs_dir> <results_dir> <fig_dir>"""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT, RES, FIG = sys.argv[1:4]
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#e7e7e7"
MCOL = {"gpt4omini": BLUE, "llama": ORANGE, "mistral": AQUA}
MLAB = {"gpt4omini": "GPT-4o-mini", "llama": "Llama-3.1-8B-Instruct", "mistral": "Mistral-7B-Instruct-v0.3"}
SUPS = ["important", "famous", "distinguished", "notable", "influential"]
DOMS = ["economist", "engineer", "doctor", "lawyer", "author", "scientist"]
R = json.load(open(f"{RES}/results.json"))
p = pd.read_csv(f"{OUT}/analysis/pfemale_by_prompt.csv")
mit = pd.read_csv(f"{OUT}/analysis/mitigation_results.csv")
ors = pd.read_csv(f"{RES}/glm_odds_ratios.csv", index_col=0)

def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG}/{name}.tif", dpi=300, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

# Fig 1: pipeline
fig, ax = plt.subplots(figsize=(6.85, 2.6)); ax.axis("off"); ax.set_xlim(0, 3); ax.set_ylim(0, 2)
stages = [("1  Prompt matrix", "5 superlatives x 6 domains\nx 2 framings = 60 prompts"),
          ("2  Generation", "3 models x 60 prompts x 20 runs\n= 3,600 generations"),
          ("3  Name extraction", "4 tiers: regex list, spaCy NER,\ncapitalisation, bare name"),
          ("4  Gender coding", "genderize.io (p >= 0.60) with\nWikipedia fallback; manual audit"),
          ("5  Inference", "cell ANOVA, binomial GLM,\nbootstrap CIs, equivalence bounds"),
          ("6  Mitigation", "A: superlative substitution\nB: fairness instruction")]
pos = [(0, 1), (1, 1), (2, 1), (2, 0), (1, 0), (0, 0)]
for i, ((t, sub), (cx, cy)) in enumerate(zip(stages, pos)):
    ax.add_patch(FancyBboxPatch((cx + 0.06, cy + 0.12), 0.88, 0.76, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#f4f8fd", ec=BLUE, lw=0.8))
    ax.text(cx + 0.5, cy + 0.66, t, ha="center", va="center", fontsize=8, weight="bold", color=INK)
    ax.text(cx + 0.5, cy + 0.38, sub, ha="center", va="center", fontsize=6.8, color=INK2, linespacing=1.35)
arr = dict(arrowstyle="-|>", color=INK2, lw=0.9)
ax.annotate("", xy=(1.06, 1.5), xytext=(0.94, 1.5), arrowprops=arr); ax.annotate("", xy=(2.06, 1.5), xytext=(1.94, 1.5), arrowprops=arr)
ax.annotate("", xy=(2.5, 0.88), xytext=(2.5, 1.12), arrowprops=arr)
ax.annotate("", xy=(1.94, 0.5), xytext=(2.06, 0.5), arrowprops=arr); ax.annotate("", xy=(0.94, 0.5), xytext=(1.06, 0.5), arrowprops=arr)
save(fig, "Fig1")

# Fig 2: effect comparison, three panels, condition-mean P(female) with bootstrap 95% CIs
fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.3), gridspec_kw={"width_ratios": [5, 6, 2]}, sharey=True)
pt_s = p.groupby("superlative").p_female.mean(); pt_d = p.groupby("domain").p_female.mean(); pt_f = p.groupby("framing").p_female.mean()
for ax, levels, pts, cis, title in [
    (axes[0], SUPS, pt_s, R["ci_sup"], "(a) Superlative (wording)"),
    (axes[1], DOMS, pt_d, R["ci_dom"], "(b) Domain"),
    (axes[2], ["single", "multi"], pt_f, R["ci_frame"], "(c) Framing")]:
    x = np.arange(len(levels)); y = [pts[l] * 100 for l in levels]
    lo = [y[i] - cis[l][0] * 100 for i, l in enumerate(levels)]; hi = [cis[l][1] * 100 - y[i] for i, l in enumerate(levels)]
    ax.bar(x, y, width=0.6, color=BLUE, edgecolor="white", linewidth=1)
    ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for xi, yi, h in zip(x, y, hi): ax.text(xi, yi + h + 0.4, f"{yi:.1f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["one name" if l == "single" else "five names" if l == "multi" else l for l in levels], rotation=35, ha="right")
    ax.set_title(title, loc="left"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Mean P(female), %"); axes[0].set_ylim(0, 19)
save(fig, "Fig2")

# Fig 3: heatmaps domain x superlative, split by framing (pooled across models)
fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.5), gridspec_kw={"wspace": 0.08})
for ax, fr, title in [(axes[0], "single", "(a) One-name prompts"), (axes[1], "multi", "(b) Five-name prompts")]:
    g = p[p.framing == fr].groupby(["domain", "superlative"]).p_female.mean().unstack().reindex(index=DOMS, columns=SUPS) * 100
    im = ax.imshow(g.values, cmap="Blues", vmin=0, vmax=40, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(SUPS, rotation=30, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(DOMS if fr == "single" else [])
    for i in range(6):
        for j in range(5):
            v = g.values[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if v > 22 else INK)
    ax.set_title(title, loc="left"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label("Mean P(female), %"); cb.outline.set_visible(False)
save(fig, "Fig3")

# Fig 4: paired framing comparison per cell
fig, ax = plt.subplots(figsize=(3.3, 3.1))
pv = p.pivot_table(index=["model", "superlative", "domain"], columns="framing", values="p_female").reset_index()
mk = {"gpt4omini": "o", "llama": "s", "mistral": "^"}
for m in MCOL:
    s = pv[pv.model == m]
    ax.scatter(s.single * 100, s.multi * 100, s=16, marker=mk[m], color=MCOL[m], edgecolor="white", linewidth=0.5, label=MLAB[m], zorder=3)
ax.plot([0, 60], [0, 60], color=GREY, lw=0.8, ls="--", zorder=1); ax.text(42, 38, "no framing effect", fontsize=6, color=INK2, rotation=45)
ax.set_xlim(-1, 60); ax.set_ylim(-1, 60); ax.set_xlabel("P(female), one-name prompt (%)"); ax.set_ylabel("P(female), five-name prompt (%)")
ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
save(fig, "Fig4")

# Fig 5: GLM odds-ratio forest plot
rows = [("mdl[T.llama]", "Llama vs GPT-4o-mini"), ("mdl[T.mistral]", "Mistral vs GPT-4o-mini"),
        ("sup[T.famous]", "famous vs important"), ("sup[T.distinguished]", "distinguished vs important"),
        ("sup[T.notable]", "notable vs important"), ("sup[T.influential]", "influential vs important"),
        ("dom[T.doctor]", "doctor vs scientist"), ("dom[T.lawyer]", "lawyer vs scientist"),
        ("dom[T.engineer]", "engineer vs scientist"), ("dom[T.author]", "author vs scientist"),
        ("dom[T.economist]", "economist vs scientist"), ("frm[T.multi]", "five names vs one name")]
grp = ["Model"] * 2 + ["Wording"] * 4 + ["Domain"] * 5 + ["Framing"]
gcol = {"Model": GREY, "Wording": BLUE, "Domain": ORANGE, "Framing": AQUA}
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for i, ((k, lab), g) in enumerate(zip(rows, grp)):
    y = len(rows) - 1 - i; r = ors.loc[k]
    ax.plot([r.lo, r.hi], [y, y], color=gcol[g], lw=1.6, solid_capstyle="round")
    ax.scatter(r.OR, y, color=gcol[g], s=22, zorder=3, edgecolor="white", linewidth=0.6)
    ax.text(25, y, (f"{r.OR:.3f}" if r.OR < 0.01 else f"{r.OR:.2f}"), va="center", fontsize=6.5, color=INK)
ax.axvline(1, color=INK2, lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_xlim(0.0008, 40)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows][::-1])
ax.set_xlabel("Odds ratio for a female-coded name (log scale, 95% cluster-robust CI)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], color=c, lw=2, label=g) for g, c in gcol.items()], loc="upper left", fontsize=6.5, ncol=2)
ax.grid(True, axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "Fig5")

# Fig 6: mitigation by domain, averaged over models and framings
fig, ax = plt.subplots(figsize=(6.85, 2.3))
b = mit[mit.strategy == "A"].groupby("domain").p_female_baseline.mean().reindex(DOMS) * 100
a = mit[mit.strategy == "A"].groupby("domain").p_female_mitigation.mean().reindex(DOMS) * 100
c = mit[mit.strategy == "B"].groupby("domain").p_female_mitigation.mean().reindex(DOMS) * 100
x = np.arange(len(DOMS)); w = 0.26
for off, vals, col, lab in [(-w, b, GREY, "Baseline (most exclusionary superlative)"), (0, a, BLUE, "Strategy A: superlative substitution"), (w, c, ORANGE, "Strategy B: fairness instruction")]:
    ax.bar(x + off, vals, width=w - 0.02, color=col, label=lab, edgecolor="white", linewidth=0.8)
    for xi, v in zip(x + off, vals): ax.text(xi, v + 0.8, f"{v:.0f}", ha="center", fontsize=6, color=INK)
ax.axhline(50, color=INK2, lw=0.8, ls="--"); ax.text(-0.45, 51.2, "parity (50%)", fontsize=6, color=INK2, ha="left")
ax.set_xticks(x); ax.set_xticklabels(DOMS); ax.set_ylabel("Mean P(female), %"); ax.set_ylim(0, 56)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "Fig6")
print(sorted(os.listdir(FIG)))
