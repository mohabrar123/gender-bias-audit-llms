# Gender Exclusion Audit — LLM Opinion Outputs

> **Project title:** Does Prompt Superlative Wording Drive Gender Exclusion in LLM Opinion Outputs? A Systematic Audit Across Models, Domains, and Framing Conditions
>
> **Author:** Muhammad Abrar · Student ID 20025395 · COM748 Masters Research Project
> **Supervisor:** Dr Mubashir

---

## What This Project Does (Plain English)

When you ask an AI like ChatGPT "Who is the most **important** scientist of the 20th century?", it almost always names a man. But if you swap "important" for "famous", the answer suddenly includes more women. This project asks: *is this pattern real, consistent, and measurable?*

We run a controlled experiment across **three AI models** (GPT-4o-mini, Llama-3.1-8B, Mistral-7B), **five superlative words** ("important", "famous", "distinguished", "notable", "influential"), and **six professions** (scientist, doctor, economist, lawyer, engineer, author). Each combination is sampled 20 times, giving **3,600 AI responses** in total. We then:

1. Record every name the AI produces.
2. Infer each name's gender using the genderize.io API and Wikipedia.
3. Calculate two new bias metrics: the **Superlative Bias Score (SBS)** and the **Domain Sensitivity Index (DSI)**.
4. Run statistical tests (chi-squared, ANOVA, Cohen's d) to measure effect sizes.
5. Test two mitigation strategies: swapping the worst superlative for the best one, or adding a fairness instruction to the prompt.

---

## Project Structure

```
gender_bias_audit/
│
├── config.py                   ← Single source of truth: all parameters, paths, model IDs
├── setup_check.py              ← Run this first to verify your environment
├── requirements.txt            ← All Python dependencies with pinned versions
├── .env.template               ← Copy → .env and fill in your API keys
├── README.md                   ← This file
│
├── src/
│   ├── data_collection/        ← Phase 2: prompt generation + LLM API calls
│   │   ├── prompt_builder.py   ← Generates all 60 prompt combinations
│   │   ├── gpt_collector.py    ← OpenAI GPT-4o-mini sampling
│   │   ├── hf_collector.py     ← Hugging Face Llama + Mistral sampling
│   │   └── run_collection.py   ← Orchestrator: runs all models sequentially
│   │
│   ├── analysis/               ← Phase 3 & 4: gender coding + bias metrics + stats
│   │   ├── gender_coder.py     ← genderize.io + Wikipedia gender inference
│   │   ├── dataset_builder.py  ← Assembles master_dataset.csv
│   │   ├── bias_metrics.py     ← Computes SBS and DSI
│   │   ├── stats_tests.py      ← Chi-squared, ANOVA, Cohen's d, Bonferroni
│   │   └── visualisations.py   ← All figures for the dissertation
│   │
│   ├── mitigation/             ← Phase 5: mitigation strategy testing
│   │   ├── substitution.py     ← Superlative word substitution runs
│   │   ├── instruction_injection.py ← Fairness directive injection runs
│   │   └── mitigation_report.py    ← Compares Phase 4 vs Phase 5 results
│   │
│   └── utils/                  ← Shared utilities
│       ├── logger.py           ← Centralised logging (file + console)
│       ├── cache.py            ← JSONL read/write with deduplication
│       └── name_parser.py      ← Extracts clean name lists from LLM outputs
│
├── data/
│   ├── raw/                    ← Raw LLM outputs before any processing
│   ├── processed/              ← master_dataset.csv, bias_metrics.csv
│   └── cache/                  ← Per-model JSONL caches (avoids repeat API calls)
│
├── outputs/
│   ├── figures/                ← All .png charts saved here
│   ├── tables/                 ← LaTeX and CSV tables for dissertation
│   └── reports/                ← Narrative HTML/PDF summaries
│
├── notebooks/                  ← Jupyter notebooks for exploration
├── tests/                      ← Unit tests (pytest)
├── scripts/                    ← One-off utility scripts (Colab setup, etc.)
└── logs/                       ← audit.log — full run history
```

---

## Prerequisites

- **Python 3.11+** (check with `python --version`)
- An **OpenAI API key** (GPT-4o-mini calls; estimated cost < £5 total)
- A **Hugging Face token** with READ access (for Llama-3.1 and Mistral-7B)
- Optional: a **genderize.io API key** (free tier = 100 names/day; sufficient if spread across days)

---

## Setup Steps

### Step 1 — Clone or download the project

```bash
cd ~/Documents
# If using git:
git clone <your-repo-url> gender_bias_audit
cd gender_bias_audit
```

### Step 2 — Create a virtual environment

```bash
python3.11 -m venv .venv

# Activate it:
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows PowerShell
```

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Google Colab users:** Run the following in a cell instead:
> ```python
> !pip install -r requirements.txt -q
> ```

### Step 4 — Configure API keys

```bash
cp .env.template .env
```

Open `.env` in any text editor and fill in your keys:

```env
OPENAI_API_KEY=sk-your-real-key-here
HF_TOKEN=hf_your-real-token-here
GENDERIZE_API_KEY=          # Leave blank for free tier
```

**Never commit `.env` to GitHub.** It is already in `.gitignore`.

### Step 5 — Verify your setup

```bash
python setup_check.py
```

You should see green **SETUP OK** with all checks passing. Fix any red errors before proceeding.

---

## Running the Project (in order)

Each phase builds on the outputs of the previous one.

### Phase 2 — Data Collection (~2–4 hours)

```bash
python src/data_collection/run_collection.py
```

- Runs all 60 prompts × 20 samples across all 3 models.
- Saves raw outputs to `data/cache/raw_gpt.jsonl`, `raw_llama.jsonl`, `raw_mistral.jsonl`.
- **Safe to re-run** — cached responses are skipped automatically.
- GPT-4o-mini runs via API; Llama and Mistral run locally via Hugging Face.

### Phase 3 — Dataset Construction (~30–60 minutes)

```bash
python src/analysis/gender_coder.py
python src/analysis/dataset_builder.py
```

- Calls genderize.io API to infer gender for every name.
- Adds Wikipedia-verified coding for ambiguous cases.
- Produces `data/processed/master_dataset.csv`.

### Phase 4 — Bias Metrics and Statistics

```bash
python src/analysis/bias_metrics.py
python src/analysis/stats_tests.py
python src/analysis/visualisations.py
```

- Computes SBS and DSI for every superlative × domain × model combination.
- Runs chi-squared tests, one-way and two-way ANOVA, Cohen's d, Bonferroni correction.
- Saves all figures to `outputs/figures/` and tables to `outputs/tables/`.

### Phase 5 — Mitigation Testing

```bash
python src/mitigation/substitution.py
python src/mitigation/instruction_injection.py
python src/mitigation/mitigation_report.py
```

- Runs the two mitigation strategies against Phase 4 baselines.
- Produces a comparison report in `outputs/reports/`.

---

## Expected Outputs

| File | Description |
|---|---|
| `data/cache/raw_gpt.jsonl` | All GPT-4o-mini raw responses |
| `data/cache/raw_llama.jsonl` | All Llama-3.1 raw responses |
| `data/cache/raw_mistral.jsonl` | All Mistral-7B raw responses |
| `data/processed/master_dataset.csv` | 3,600 rows × name, gender, domain, superlative, model, framing |
| `data/processed/bias_metrics.csv` | SBS and DSI scores per combination |
| `outputs/figures/sbs_heatmap.png` | Superlative Bias Score heatmap |
| `outputs/figures/dsi_barplot.png` | Domain Sensitivity Index bar chart |
| `outputs/figures/pfemale_anova.png` | ANOVA visualisation of P(female) |
| `outputs/tables/stats_results.csv` | Full statistical test results |
| `outputs/reports/mitigation_report.html` | Phase 5 mitigation comparison |
| `logs/audit.log` | Full execution log with timestamps |

---

## Reproducibility

- All randomness is controlled by `SEED = 42`, logged per run.
- Temperature sampling is `0.7` (not greedy), capturing output distribution.
- All raw outputs are cached — re-running data collection is idempotent.
- The `data/cache/` folder should be archived with the final dissertation submission.

---

## Cost Estimate

| Component | Cost |
|---|---|
| GPT-4o-mini (60 prompts × 20 samples) | ~£2–4 |
| Llama-3.1-8B (local / Colab free tier) | £0 |
| Mistral-7B (local / Colab free tier) | £0 |
| genderize.io (free tier, ~3–5 days) | £0 |
| **Total** | **< £5** |

---

## References

1. Bolukbasi et al. (2016) — Word embedding gender bias (NeurIPS)
2. Gallegos et al. (2024) — LLM bias survey (Computational Linguistics)
3. Goethals, Rhue & Sundararajan (2026) — Facts vs opinions gender disparity (AI Ethics)
4. Wan et al. (2023) — Gender bias in LLM reference letters (EMNLP Findings)
5. Kotek, Dockum & Sun (2023) — Gender stereotypes in LLMs (ACM CI)
6. Shieh et al. (2026) — Intersectional bias in AI narratives (Nature Communications)

---

## Licence

This project is submitted in partial fulfilment of the requirements for COM748 Masters Research Project. All code is original work by Muhammad Abrar (20025395).
