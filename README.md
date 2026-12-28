# Gender Exclusion Audit: LLM Opinion Outputs

**Project:** Does superlative wording drive gender exclusion in LLM opinion outputs? A factorial audit of wording, domain and framing, with prompt-level mitigation.

**Author:** Muhammad Abrar, MSc Computer Science, Ulster University

**Paper (preprint):** Domain and Framing, Not Wording: A Multi-Model Statistical Audit of Gender Representation in LLM Opinion Outputs and Prompt-Level Mitigation. Zenodo, https://doi.org/[ZENODO DOI]

---

## What this project does (plain English)

When you ask an AI like ChatGPT "Who is the most **important** scientist of the 20th century?", it almost always names a man. Earlier work suggested that changing the word "important" to another word, such as "famous", might change this. This project tests that claim properly.

We ran a controlled experiment across **three AI models** (GPT-4o-mini, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3), **five superlatives** (important, famous, distinguished, notable, influential), **six professions** (scientist, doctor, economist, lawyer, engineer, author) and **two framings** (ask for one name, or for five). Each of the 60 prompts was sent 20 times to each model, giving **3,600 AI responses** and **10,777 names**.

**Main findings**

- **Wording makes almost no difference.** Swapping one superlative for another changed the share of women named by less than 2 percentage points.
- **The profession matters a lot.** Women made up 0.1% of names for economist but 14.8% for scientist.
- **Asking for five names instead of one matters most.** The share of women rose from 2.3% to 15.1%.
- **A one-sentence fairness instruction works far better than changing the word.** It added 23.4 points, against 3.3 points for word substitution, but it sometimes overshot parity.

---

## Repository structure

```
gender-bias-audit-llms/
├── config.py                  Settings: models, paths, seed, sampling parameters
├── setup_check.py             Checks your environment and API keys
├── requirements.txt           Python dependencies
├── .env.template              Copy to .env and add your API keys
├── run.bat                    Windows helper: sets PYTHONPATH, then runs a command
│
├── collect_gpt.py             Step 1: collect GPT-4o-mini responses (OpenAI API)
├── collect_hf.py              Step 1: collect Llama and Mistral responses (Hugging Face)
├── extract_names.py           Step 2: four-tier name extraction
├── code_gender.py             Step 3: gender coding (genderize.io + Wikipedia fallback)
├── compute_pfemale.py         Step 4: P(female) per condition
├── compute_sbs.py             Step 4: Superlative Bias Score
├── compute_dsi.py             Step 4: Domain Sensitivity Index
├── stats_chisquared.py        Step 5: per-cell chi-squared tests
├── stats_anova.py             Step 5: ANOVA, Tukey HSD, Cohen's d
├── mitigation_test.py         Step 6: mitigation strategies (GPT-4o-mini)
├── colab_mitigation_hf.py     Step 6: mitigation strategies (Llama, Mistral on Colab)
├── visualise_results.py       Step 7: dissertation figures
├── generate_report.py         Step 7: summary report
├── check_fictional.py, check_hedging.py, check_bytes.py   Data quality checks
│
├── src/                       Shared modules (prompt builder, collectors, cache, logger, name parser)
├── data/processed/            prompt_matrix.csv / .json (the 60 prompts)
├── outputs/
│   ├── extracted/             names_raw.csv (names extracted from all 3,600 responses)
│   ├── coded/                 names_gender_coded.csv (every name with its gender code)
│   └── analysis/              P(female), SBS, DSI, chi-squared, ANOVA, Tukey, Cohen's d, mitigation results
├── mitigation_raw.zip         Raw responses from the 1,440 mitigation runs
├── main_audit_raw.zip         Raw responses from the 3,600 main-audit generations (unzip into outputs/raw/)
├── gender_cache.zip           genderize.io and Wikipedia lookups used for gender coding (unzip into outputs/cache/)
│
└── extended_analysis/         Extra statistics and figures for the journal paper (see below)
```

---

## Journal version: `extended_analysis/`

The folder [`extended_analysis/`](extended_analysis/) contains the extra analyses reported in the journal manuscript: a name-level binomial regression with cluster-robust standard errors, bootstrap confidence intervals, equivalence tests, formal framing tests, a gender-coding robustness check and the journal figures. These scripts only **read** the files in `outputs/` and never change them. See [`extended_analysis/README.md`](extended_analysis/README.md) for how to run them.

---

## How to run

### 1. Set up

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
copy .env.template .env           # Windows (use cp on macOS / Linux), then add your keys
python setup_check.py
```

You need an OpenAI API key (GPT-4o-mini) and a Hugging Face token (Llama, Mistral). A genderize.io key is optional.

### 2. Reproduce the analysis without new API calls

All extracted and gender-coded names are already in `outputs/`, so you can rerun every statistic without calling any model:

```bash
python compute_pfemale.py
python compute_sbs.py
python compute_dsi.py
python stats_chisquared.py
python stats_anova.py
python visualise_results.py
```

On Windows, you can prefix any command with `run.bat`, for example `run.bat python stats_anova.py`.

### 3. Rerun the full pipeline (optional, about 2 to 4 hours)

```bash
python collect_gpt.py
python collect_hf.py              # GPU recommended (tested on a Colab T4, 4-bit NF4)
python extract_names.py
python code_gender.py
```

Then run step 2 above.

---

## Settings and reproducibility

- Sampling: temperature 0.7, top-p 0.95, up to 256 new tokens, 20 runs per prompt
- Seeds: a deterministic seed per (prompt, run), derived from base seed 42
- Responses are cached, so reruns do not repeat API calls
- Total compute cost of the full audit, including mitigation: under £2

---

## Citation

If you use this code or data, please cite:

> Abrar, M. (2026). *Domain and Framing, Not Wording: A Multi-Model Statistical Audit of Gender Representation in LLM Opinion Outputs and Prompt-Level Mitigation.* Preprint, Zenodo. https://doi.org/[ZENODO DOI]

---

## Licence

Code: MIT Licence. Data: CC BY 4.0.

This project began as an MSc research project at Ulster University.
