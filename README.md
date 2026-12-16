# Customer Churn & Revenue Leakage Analysis

[![tests](https://github.com/Subham-Kumar08/churn-revenue-leakage-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Subham-Kumar08/churn-revenue-leakage-rag/actions/workflows/tests.yml)

**[Open the live app](https://churn-revenue-leakage-rag-qht26maqgbwd2dhdqxaeiy.streamlit.app/)** · Data: IBM Telco Customer Churn, 7,043 real customers

## The business problem

A telecom company loses customers every month, and each lost customer takes their monthly bill with them. The retention team has a limited budget, so it needs to know three things:

1. How much revenue is leaking, and from which customer groups?
2. Which current customers are most likely to leave next?
3. Which retention offer fits each of those customers, and is the campaign worth the cost?

## Key findings

- **$139.1K of monthly revenue is lost** to churn (about $1.67M a year), from 1,869 customers who left (26.5% churn rate).
- **Month-to-month contracts cause 86.9% of the loss.** They churn at 42.7%, compared with 11.3% for one-year and 2.8% for two-year contracts.
- **The first 6 months are the danger zone:** new customers churn at 52.9% and account for $49.9K of lost monthly revenue.
- **702 current customers are high risk**, together paying **$53.6K a month**. Almost all of them (99.7%) are on month-to-month contracts, so a contract-upgrade offer is the first campaign to test.

## Churn prediction model

80/20 stratified split. All cleaning and encoding happen inside a scikit-learn Pipeline, so nothing from the test set leaks into training.

| Model | ROC-AUC | PR-AUC | Recall | Churners caught in top 20% of risk scores |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 0.842 | 0.633 | 77.8% | 50.0% |
| **XGBoost (regularized)** | **0.847** | **0.666** | **80.2%** | **51.9%** |

In plain words: if the team calls only the 20% of customers with the highest risk scores, it reaches about half of everyone who would have left.

Exact decimals can move slightly between XGBoost versions. These were produced with XGBoost 3.4 and scikit-learn 1.10.

## What the app does

- **Revenue leakage:** SQL cohort queries in DuckDB (CTEs and window functions) by contract type, tenure and services.
- **Watchlist:** current customers ranked by expected monthly revenue at risk (bill × churn probability), with CSV download. Customers who already left are excluded, because they can't be saved.
- **Retention playbooks:** matches each customer's risk drivers (for example "no tech support", "early tenure") to the best retention offers, with an optional Gemini-written action plan.
- **ROI simulator:** choose how many high-risk customers to contact, the expected save rate and the discount, and see the net yearly impact.
- **Your own data:** upload any churn CSV or Excel file, map the columns, and the app builds the same analysis and trains both models on it. Uploads stay private to your own browser session.

## Run it locally

```bash
git clone https://github.com/Subham-Kumar08/churn-revenue-leakage-rag.git
cd churn-revenue-leakage-rag
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py        # open the app (trains the models on first run)
pytest -v                   # run the 6 tests
python -m src.churn_model   # retrain and print the model metrics
```

The cleaned database (`data/churn.duckdb`) is included. To rebuild it from the raw IBM file, run `python src/data_pipeline.py`.

## Project structure

```text
app.py                  Streamlit app
src/data_pipeline.py    Cleaning, feature engineering and SQL cohort queries
src/churn_model.py      Model training, scoring and risk drivers
src/retention_rag.py    Retention playbook matching
tests/                  End-to-end tests, including checks that the numbers above match the code
```

## Limitations and next steps

- The dataset is a single snapshot, so the model can't be tested on "future" months. A time-based split would be a stronger test.
- The expected lift of each retention offer is an assumption, not measured. A real campaign would need an A/B test.

## Tech stack

Python, Pandas, DuckDB, SQL, scikit-learn, XGBoost, Google Gemini API, Streamlit, Plotly, Pytest
