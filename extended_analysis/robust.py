"""Robustness: corrected gender coding, ANOVA with framing, superlative effects in pp."""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm

OUT, RES = sys.argv[1], sys.argv[2]
d0 = pd.read_csv(f"{OUT}/coded/names_gender_coded.csv")
R = {}
TO_MALE = {"Hilary Koprowski", "Evelyn Waugh", "Shannon Claude"}
TO_FEMALE = {"Harper Lee", "Gro Harlem Brundtland"}
NON_PERSON = {"Perry Mason", "Supreme Court"}
d1 = d0.copy()
d1.loc[d1.name.isin(TO_MALE), "gender"] = "male"
d1.loc[d1.name.isin(TO_FEMALE), "gender"] = "female"
d1 = d1[~d1.name.isin(NON_PERSON)]
R["corrections"] = {"to_male": int(d0.name.isin(TO_MALE).sum()), "to_female": int(d0.name.isin(TO_FEMALE).sum()),
                    "removed": int(d0.name.isin(NON_PERSON).sum())}

def summarise(d, tag):
    d = d[d.gender.isin(["male", "female"])].copy()
    d["female"] = (d.gender == "female").astype(int)
    c = d.groupby(["model", "prompt_id", "superlative", "domain", "framing"]).female.agg(["mean", "size"]).reset_index().rename(columns={"mean": "pf"})
    out = {"n": int(len(d)), "n_female": int(d.female.sum()), "pooled": d.female.mean(), "cond_mean": c.pf.mean(),
           "framing": c.groupby("framing").pf.mean().to_dict(), "domain": c.groupby("domain").pf.mean().to_dict(),
           "superlative": c.groupby("superlative").pf.mean().to_dict(), "model": c.groupby("model").pf.mean().to_dict()}
    # cell-level ANOVAs per model: original spec and with framing
    out["anova"] = {}
    for m, s in c.groupby("model"):
        a1 = stats.f_oneway(*[g.pf for _, g in s.groupby("superlative")])
        fit = smf.ols("pf ~ C(superlative) + C(domain) + C(framing)", s).fit()
        t = anova_lm(fit, typ=2)
        ss = t.sum_sq; tot = ss.sum()
        out["anova"][m] = {"oneway_sup_p": float(a1.pvalue),
            "threeway": {k: {"F": float(t.loc[k, "F"]), "p": float(t.loc[k, "PR(>F)"]), "partial_eta2": float(ss[k] / (ss[k] + ss["Residual"]))}
                         for k in ["C(superlative)", "C(domain)", "C(framing)"]},
            "df_resid": int(fit.df_resid)}
    # name-level GLM, cluster robust
    d["gid"] = pd.factorize(d.model + d.prompt_id + d.run_id.astype(str))[0]
    r = smf.glm("female ~ C(model) + C(superlative, Treatment('important')) + C(domain) + C(framing)", d,
                family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.gid})
    names = [n for n in r.params.index if "superlative" in n]
    L = np.zeros((len(names), len(r.params)))
    for i, n in enumerate(names): L[i, list(r.params.index).index(n)] = 1
    w = r.wald_test(L, scalar=True)
    out["glm_sup"] = {"chi2": float(w.statistic), "p": float(w.pvalue)}
    out["glm_frm_OR"] = float(np.exp(r.params["C(framing)[T.single]"]) ** -1)
    # average marginal effects for superlatives (pp vs 'important')
    me = {}
    for s_ in ["famous", "distinguished", "notable", "influential", "important"]:
        dd = d.copy(); dd["superlative"] = s_
        me[s_] = float(r.predict(dd).mean())
    out["glm_pred_by_sup"] = me
    out["glm_pred_range_pp"] = (max(me.values()) - min(me.values())) * 100
    dd = d.copy()
    pr = {}
    for f_ in ["single", "multi"]:
        dd["framing"] = f_; pr[f_] = float(r.predict(dd).mean())
    out["glm_pred_by_framing"] = pr
    dpr = {}
    for dm in sorted(d.domain.unique()):
        dd = d.copy(); dd["domain"] = dm; dpr[dm] = float(r.predict(dd).mean())
    out["glm_pred_by_domain"] = dpr
    # name-level female share by superlative within multi framing, per model (pp)
    out["multi_sup_model"] = d[d.framing == "multi"].groupby(["model", "superlative"]).female.mean().unstack().round(3).to_dict()
    return out

R["original"] = summarise(d0, "orig")
R["corrected"] = summarise(d1, "corr")
json.dump(R, open(f"{RES}/robust.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
