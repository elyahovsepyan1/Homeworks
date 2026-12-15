# Homework 3 – Survival Analysis & CLV

**Topic:** Telco Customer Churn Prediction and Customer Lifetime Value (CLV)

This project applies parametric Accelerated Failure Time (AFT) survival models to telecommunications customer data to analyze customer churn, estimate customer lifetime value (CLV), identify valuable customer segments, and determine an annual retention budget.

## Contents

| File | Description |
|---|---|
| `analysis.ipynb` | Executed Jupyter Notebook containing the analysis, results, visualizations, and report |
| `analysis.py` | Python implementation of the analysis pipeline |
| `report.md` | Summary of findings, customer segments, retention budget, and recommendations |
| `requirements.txt` | Required Python packages |
| `data/telco.csv` | Input telecommunications dataset |

## Methodology

The analysis includes five parametric AFT models:

- Exponential
- Weibull
- Log-Normal
- Log-Logistic
- Generalized Gamma

The models are compared using information criteria and predictive performance. The final model is selected, significant features are retained, and customer lifetime value is calculated across different segments.

## Key Results

The Log-Normal AFT model was selected based on its lowest AIC and BIC. The final model retains address, age, customer category, education, internet, log(income), marital status, and voice service as significant predictors.

CLV estimates use assumed monthly margins of 30, 50, 70, and 100 across the four customer plans, a 10% annual discount rate, and a 36-month horizon.

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Python analysis:

```bash
python analysis.py
```

Alternatively, open and run `analysis.ipynb` in Jupyter Notebook or Google Colab.

**Note:** The dataset is located in the `data/` directory relative to the project folder.