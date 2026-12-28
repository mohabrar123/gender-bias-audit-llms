"""Extra IEEE figures: SBS by model, DSI by domain x model, superlative equivalence plot."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT, RES, FIG = sys.argv[1:4]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#c2c2c2",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
MC = [("gpt4omini", "GPT-4o-mini", BLUE), ("llama", "Llama-3.1-8B", ORANGE), ("mistral", "Mistral-7B", AQUA)]
def save(fig, n):
    for ext in ("pdf", "png"): fig.savefig(f"{FIG}/{n}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG}/{n}.tif", dpi=300, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)
SUPS = ["important", "famous", "distinguished", "notable", "influential"]
s = pd.read_csv(f"{OUT}/analysis/sbs_scores.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.2)); x = np.arange(5); w = 0.26
for i, (m, lab, c) in enumerate(MC):
    v = s[s.model == m].set_index("superlative").reindex(SUPS).sbs_score * 100
    ax.bar(x + (i - 1) * w, v, w - 0.03, color=c, label=lab)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(SUPS, rotation=20)
ax.set_ylabel("SBS (percentage points)\n+ = more exclusionary"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="lower left", ncol=3, fontsize=6.5, bbox_to_anchor=(0, 1.0)); save(fig, "Fig7")
DOMS = ["economist", "engineer", "doctor", "scientist", "lawyer", "author"]
d = pd.read_csv(f"{OUT}/analysis/dsi_scores.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.1)); x = np.arange(6)
for i, (m, lab, c) in enumerate(MC):
    v = d[d.model == m].set_index("domain").reindex(DOMS).dsi_score * 100
    ax.bar(x + (i - 1) * w, v, w - 0.03, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels(DOMS, rotation=20); ax.set_ylabel("DSI (SD of P(female), pp)")
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="upper left", fontsize=6.5); save(fig, "Fig8")
e = pd.read_csv(f"{RES}/superlative_equivalence.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.6)); y = np.arange(len(e))[::-1]
ax.axvspan(-3, 3, color="#e7f1fb", zorder=0); ax.axvline(0, color=INK2, lw=0.8, ls="--")
ax.hlines(y, e.ci90_lo * 100, e.ci90_hi * 100, color=BLUE, lw=1.8); ax.scatter(e["diff"] * 100, y, color=BLUE, s=14, zorder=3, edgecolor="white", lw=0.5)
ax.set_yticks(y); ax.set_yticklabels(e.pair); ax.set_xlim(-4, 4); ax.set_xlabel("Difference in mean P(female), pp (90% bootstrap CI)")
ax.text(1.9, len(e) - 0.3, "equivalence\nmargin ±3 pp", ha="center", va="top", fontsize=6.5, color=INK2); ax.set_ylim(-0.7, len(e) - 0.1)
save(fig, "Fig9")
print("ok")
