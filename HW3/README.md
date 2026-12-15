# Homework 3 – Survival Analysis & CLV (Telco churn)

Parametric AFT survival models (Exponential, Weibull, Log-Normal, Log-Logistic, Generalized Gamma) on `data/telco.csv`,
model comparison, feature selection, customer lifetime value (CLV), segment analysis and an annual retention budget.

## Contents
| File | Purpose |
|---|---|
| `analysis.ipynb` | Executed notebook: code + results + report |
| `analysis.py` | Same pipeline as a plain script (`# %%` cells) |
| `report.md` | Short written report (findings, segments, budget, recommendations) |
| `build_notebook.py` | Builds `analysis.ipynb` from `analysis.py` + `report.md` |
| `data/telco.csv` | Input data |
| `figures/`, `outputs/` | Generated plots and CSV tables (model comparison, final coefficients, CLV per customer, segment tables, budget) |

## Run
```bash
pip install -r requirements.txt
python analysis.py              # regenerates figures/ and outputs/
python build_notebook.py        # optional: rebuild and execute the notebook
```

## Key results
Final model: **Log-Normal AFT** (lowest AIC/BIC) with address, age, custcat, ed, internet, log(income), marital, voice.
CLV assumptions (no revenue in data): monthly margin 30/50/70/100 by plan, 10 % annual discount, 36-month horizon – editable in `analysis.py`.
