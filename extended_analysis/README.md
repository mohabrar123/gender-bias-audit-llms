# Extended analysis (journal version)

These scripts add the extra statistics used in the journal manuscript
"Domain and Framing, Not Wording" (preprint on Zenodo). They only READ the
existing outputs of the main pipeline and never change them.

## Inputs (already in this repository)
- `outputs/coded/names_gender_coded.csv`
- `outputs/analysis/pfemale_by_prompt.csv`
- `outputs/analysis/mitigation_results.csv`
- `outputs/analysis/sbs_scores.csv`, `outputs/analysis/dsi_scores.csv`

## What each script does
| Script | Output |
|---|---|
| `extended.py` | Name-level binomial GLM (cluster-robust SEs), three-factor cell ANOVA, bootstrap CIs, ±3 pp equivalence tests, framing tests, exact binomial parity tests, DP/DI, name consensus -> `results/results.json` and CSVs |
| `robust.py` | Re-runs the key tests after the manual gender-coding corrections -> `results/robust.json` |
| `figures.py`, `figs_extra.py` | Journal figures -> `figures/` |

## How to run (from the repository root)
```
pip install -r requirements.txt
python extended_analysis/extended.py outputs extended_analysis/results
python extended_analysis/robust.py   outputs extended_analysis/results
python extended_analysis/figures.py    outputs extended_analysis/results extended_analysis/figures
python extended_analysis/figs_extra.py outputs extended_analysis/results extended_analysis/figures
```
Or on Windows double-click `extended_analysis/run_extended.bat`.
