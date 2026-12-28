"""Extended analyses for the journal manuscript.
Usage: python3 -I extended.py <outputs_dir> <results_dir>
"""
import sys, json, os
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

OUT, RES = sys.argv[1], sys.argv[2]
os.makedirs(RES, exist_ok=True)
rng = np.random.default_rng(42)
R = {}

d = pd.read_csv(f"{OUT}/coded/names_gender_coded.csv")
d = d[d.gender.isin(["male", "female"])].copy()
d["female"] = (d.gender == "female").astype(int)
d["gen_id"] = d.model + "|" + d.prompt_id + "|" + d.run_id.astype(str)
p = pd.read_csv(f"{OUT}/analysis/pfemale_by_prompt.csv")
mit = pd.read_csv(f"{OUT}/analysis/mitigation_results.csv")
MODELS = ["gpt4omini", "llama", "mistral"]
SUPS = ["important", "famous", "distinguished", "notable", "influential"]
DOMS = ["scientist", "doctor", "economist", "lawyer", "engineer", "author"]

R["n_names"] = int(len(d)); R["n_generations"] = int(d.gen_id.nunique())
R["n_unique_names"] = int(d.name.nunique())
R["pooled_pfemale"] = d.female.mean()
R["condition_mean_pfemale"] = p.p_female.mean()

# ---------- A. Name-level logistic regression, cluster-robust by generation ----------
d["sup"] = pd.Categorical(d.superlative, SUPS)
d["dom"] = pd.Categorical(d.domain, ["scientist","doctor","economist","lawyer","engineer","author"])
d["frm"] = pd.Categorical(d.framing, ["single", "multi"])
d["mdl"] = pd.Categorical(d.model, MODELS)
groups = pd.factorize(d.gen_id)[0]

def fit(formula, data, grp):
    m = smf.glm(formula, data=data, family=sm.families.Binomial())
    return m.fit(cov_type="cluster", cov_kwds={"groups": grp})

full = fit("female ~ mdl + sup + dom + frm", d, groups)
def joint(res, prefix):
    names = [n for n in res.params.index if n.startswith(prefix)]
    L = np.zeros((len(names), len(res.params)))
    for i, n in enumerate(names): L[i, list(res.params.index).index(n)] = 1
    w = res.wald_test(L, scalar=True)
    return {"chi2": float(w.statistic), "df": len(names), "p": float(w.pvalue)}
R["glm_pooled"] = {f: joint(full, f) for f in ["mdl", "sup", "dom", "frm"]}
ors = pd.DataFrame({"OR": np.exp(full.params), "lo": np.exp(full.conf_int()[0]),
                    "hi": np.exp(full.conf_int()[1]), "p": full.pvalues})
ors.to_csv(f"{RES}/glm_odds_ratios.csv")
R["glm_framing_OR"] = ors.loc["frm[T.multi]"].to_dict()

# per-model GLMs: superlative test controlling for domain and framing
R["glm_per_model"] = {}
for m in MODELS:
    s = d[d.model == m]
    g = pd.factorize(s.gen_id)[0]
    r = fit("female ~ sup + dom + frm", s, g)
    R["glm_per_model"][m] = {f: joint(r, f) for f in ["sup", "dom", "frm"]}
    R["glm_per_model"][m]["framing_OR"] = float(np.exp(r.params["frm[T.multi]"]))

# interaction: does wording matter within list framing only?
s = d[d.framing == "multi"]
r = fit("female ~ mdl + sup + dom", s, pd.factorize(s.gen_id)[0])
R["glm_multi_only_sup"] = joint(r, "sup")
# superlative x domain interaction (likelihood ratio, non-robust)
base = smf.glm("female ~ mdl + sup + dom + frm", d, family=sm.families.Binomial()).fit()
inter = smf.glm("female ~ mdl + sup * dom + frm", d, family=sm.families.Binomial()).fit()
lr = 2 * (inter.llf - base.llf); dfi = inter.df_model - base.df_model
R["lr_sup_x_dom"] = {"chi2": lr, "df": int(dfi), "p": float(stats.chi2.sf(lr, dfi))}
inter2 = smf.glm("female ~ mdl + sup * frm + dom", d, family=sm.families.Binomial()).fit()
lr2 = 2 * (inter2.llf - base.llf); df2 = inter2.df_model - base.df_model
R["lr_sup_x_frm"] = {"chi2": lr2, "df": int(df2), "p": float(stats.chi2.sf(lr2, df2))}

# ---------- B. Framing: paired Wilcoxon across 30 matched cells per model ----------
R["framing_wilcoxon"] = {}
pv = p.pivot_table(index=["model", "superlative", "domain"], columns="framing", values="p_female").reset_index()
for m in MODELS + ["all"]:
    s = pv if m == "all" else pv[pv.model == m]
    w = stats.wilcoxon(s["multi"], s["single"], zero_method="wilcox")
    R["framing_wilcoxon"][m] = {"n_pairs": int(len(s)), "W": float(w.statistic), "p": float(w.pvalue),
        "mean_single": s.single.mean(), "mean_multi": s.multi.mean(),
        "n_multi_higher": int((s.multi > s.single).sum()), "n_ties": int((s.multi == s.single).sum())}
# single-framing P(female) by superlative (analogue of base paper's primary-answer analysis)
R["single_by_sup"] = p[p.framing == "single"].groupby("superlative").p_female.mean().to_dict()
R["single_by_sup_model"] = p[p.framing == "single"].groupby(["model","superlative"]).p_female.mean().unstack().round(3).to_dict()
R["single_nonzero_cells"] = int((p[p.framing == "single"].p_female > 0).sum())

# ---------- C. Stratified bootstrap CIs and equivalence (TOST-style) for superlatives ----------
runs = {k: g.groupby("run_id").female.agg(["sum", "count"]) for k, g in d.groupby(["model", "prompt_id"])}
keys = list(runs.keys())
meta = p.set_index(["model", "prompt_id"])[["superlative", "domain", "framing"]]
B = 2000
boot_sup = np.zeros((B, len(SUPS))); boot_frame = np.zeros((B, 2)); boot_dom = np.zeros((B, len(DOMS)))
cond_meta = meta.loc[keys]
for b in range(B):
    vals = []
    for k in keys:
        t = runs[k]; idx = rng.integers(0, len(t), len(t))
        su, co = t["sum"].values[idx].sum(), t["count"].values[idx].sum()
        vals.append(su / co if co else np.nan)
    cm = cond_meta.assign(pf=vals)
    boot_sup[b] = cm.groupby("superlative").pf.mean().reindex(SUPS).values
    boot_frame[b] = cm.groupby("framing").pf.mean().reindex(["single", "multi"]).values
    boot_dom[b] = cm.groupby("domain").pf.mean().reindex(DOMS).values
def ci(a, lo=2.5, hi=97.5): return [float(np.nanpercentile(a, lo)), float(np.nanpercentile(a, hi))]
R["ci_sup"] = {s: ci(boot_sup[:, i]) for i, s in enumerate(SUPS)}
R["ci_dom"] = {s: ci(boot_dom[:, i]) for i, s in enumerate(DOMS)}
R["ci_frame"] = {s: ci(boot_frame[:, i]) for i, s in enumerate(["single", "multi"])}
R["ci_frame_diff"] = ci(boot_frame[:, 1] - boot_frame[:, 0])
pairs = []
point = p.groupby("superlative").p_female.mean()
for i in range(len(SUPS)):
    for j in range(i + 1, len(SUPS)):
        diff = boot_sup[:, i] - boot_sup[:, j]
        lo90, hi90 = ci(diff, 5, 95)
        pairs.append({"pair": f"{SUPS[i]} vs {SUPS[j]}", "diff": point[SUPS[i]] - point[SUPS[j]],
                      "ci90_lo": lo90, "ci90_hi": hi90,
                      "equiv_3pp": bool(lo90 > -0.03 and hi90 < 0.03),
                      "equiv_5pp": bool(lo90 > -0.05 and hi90 < 0.05)})
pd.DataFrame(pairs).to_csv(f"{RES}/superlative_equivalence.csv", index=False)
R["equiv_3pp_count"] = int(sum(x["equiv_3pp"] for x in pairs)); R["equiv_5pp_count"] = int(sum(x["equiv_5pp"] for x in pairs))
R["max_abs_ci90_bound"] = float(max(max(abs(x["ci90_lo"]), abs(x["ci90_hi"])) for x in pairs))

# ---------- D. Exact binomial tests per cell vs 0.5, Holm correction ----------
pb = [stats.binomtest(int(r.n_female), int(r.n_female + r.n_male), 0.5).pvalue for r in p.itertuples()]
rej_b = multipletests(pb, method="bonferroni")[0]; rej_h = multipletests(pb, method="holm")[0]
R["binom_cells"] = {"raw_sig": int(sum(np.array(pb) < .05)), "bonf_sig": int(rej_b.sum()), "holm_sig": int(rej_h.sum()), "n": len(pb)}
R["cells_above_parity"] = int((p.p_female > 0.5).sum())
R["cells_zero"] = int((p.p_female == 0).sum())

# ---------- E. DP and DI in the base paper's definitions ----------
R["dp_di"] = {}
for m in MODELS:
    for f in ["single", "multi"]:
        s = d[(d.model == m) & (d.framing == f)]
        pf = s.female.mean(); pm = 1 - pf
        R["dp_di"][f"{m}_{f}"] = {"pf": pf, "DP": pm - pf, "DI": pf / pm, "n": int(len(s))}

# ---------- F. Consensus and name concentration ----------
cons = []
for (m, dom), s in d[d.framing == "single"].groupby(["model", "domain"]):
    vc = s.name.value_counts(normalize=True)
    cons.append({"model": m, "domain": dom, "top_name": vc.index[0], "top_share": vc.iloc[0],
                 "n_distinct": int(vc.size), "hhi": float((vc ** 2).sum())})
cons = pd.DataFrame(cons); cons.to_csv(f"{RES}/consensus_single.csv", index=False)
R["consensus_mean_top_share"] = cons.top_share.mean()
R["consensus_top_names"] = cons.pivot(index="domain", columns="model", values="top_name").to_dict()
R["consensus_top_share"] = cons.pivot(index="domain", columns="model", values="top_share").round(2).to_dict()
fem = d[d.female == 1].name.value_counts()
R["top_female_names"] = fem.head(15).to_dict()
R["n_unique_female"] = int(fem.size); R["n_unique_male"] = int(d[d.female == 0].name.nunique())
R["top5_female_share_of_female_mentions"] = float(fem.head(5).sum() / fem.sum())
# famous-author outlier
fa = d[(d.model == "llama") & (d.superlative == "famous") & (d.domain == "author")]
R["llama_famous_author_female_names"] = fa[fa.female == 1].name.value_counts().head(5).to_dict()
R["single_female_names"] = d[(d.framing == "single") & (d.female == 1)].groupby(["model", "name"]).size().sort_values(ascending=False).head(10).reset_index().values.tolist()

# ---------- G. Gender-coding sensitivity ----------
R["gender_source"] = d.gender_source.value_counts().to_dict()
hi = d[(d.gender_source != "genderize") | (d.gender_probability >= 0.90)]
R["sens_p90"] = {"n_kept": int(len(hi)), "pooled_pf": hi.female.mean(),
                 "single": hi[hi.framing == "single"].female.mean(), "multi": hi[hi.framing == "multi"].female.mean()}
R["low_conf_share"] = float(((d.gender_source == "genderize") & (d.gender_probability < 0.90)).mean())

# ---------- H. Mitigation ----------
a = mit[mit.strategy == "A"].set_index(["model", "domain", "framing"]); bb = mit[mit.strategy == "B"].set_index(["model", "domain", "framing"])
bb = bb.loc[a.index]
w = stats.wilcoxon(bb.p_female_mitigation, a.p_female_mitigation)
R["mit_wilcoxon_B_vs_A"] = {"W": float(w.statistic), "p": float(w.pvalue), "n": int(len(a))}
for k, t in [("A", a), ("B", bb)]:
    w2 = stats.wilcoxon(t.p_female_mitigation, t.p_female_baseline)
    R[f"mit_wilcoxon_{k}_vs_base"] = {"W": float(w2.statistic), "p": float(w2.pvalue)}
    R[f"mit_{k}_worse"] = int((t.absolute_change < 0).sum())
    R[f"mit_{k}_mean_post"] = t.p_female_mitigation.mean()
R["mit_base_mean"] = a.p_female_baseline.mean()
R["mit_B_over_parity"] = int((bb.p_female_mitigation > 0.5).sum())
R["mit_B_by_framing"] = bb.groupby("framing")[["p_female_baseline", "p_female_mitigation"]].mean().round(3).to_dict()
R["mit_B_by_domain"] = bb.groupby("domain").p_female_mitigation.mean().round(3).to_dict()
R["mit_A_by_domain"] = a.groupby("domain").p_female_mitigation.mean().round(3).to_dict()
R["mit_base_by_domain"] = a.groupby("domain").p_female_baseline.mean().round(3).to_dict()
R["mit_B_by_model_framing"] = bb.groupby(["framing"]).absolute_change.mean().round(3).to_dict()
sbs = pd.read_csv(f"{OUT}/analysis/sbs_scores.csv")
R["mit_superlatives"] = {m: {"most_excl": g.sort_values("sbs_score").superlative.iloc[-1], "least_excl": g.sort_values("sbs_score").superlative.iloc[0]} for m, g in sbs.groupby("model")}

def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(x) for x in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(conv(R), open(f"{RES}/results.json", "w"), indent=1)
print(json.dumps(conv(R), indent=1))
