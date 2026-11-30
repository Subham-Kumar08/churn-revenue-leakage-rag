# Customer Churn & Revenue Leakage Analytics + RAG Retention Playbook

An end-to-end **Data Analytics + Machine Learning + RAG** decision system built on the real **IBM Telco Customer Churn dataset (7,043 customers)**—with support for **uploading any custom `.csv` or `.xlsx` churn dataset**—to quantify monthly revenue leakage, train leak-free churn models, simulate retention ROI, and generate personalized retention playbooks.

## Features
- **Pre-Loaded Real Dataset:** 7,043 real IBM Telco customers cleaned into DuckDB (`11` blank `TotalCharges` records handled).
- **Bring Your Own Data (CSV / Excel):** Upload any custom churn CSV/XLSX, map columns in the sidebar, and dynamically build DuckDB SQL cohorts + train Logistic Regression vs. XGBoost on your schema.
- **Interactive Analytics & Export:** Filter by risk tier & segment, download the top-50 high-risk watchlist CSV, and model net savings in the **Retention ROI Simulator**.
- **AI + RAG Retention Copilot:** Matches customer risk drivers to targeted retention playbooks via TF-IDF + Cosine Similarity and Gemini 2.5 Flash.

## Key Business Insights (IBM Telco Dataset)
- **Total Monthly Revenue Leakage:** **`$139,130.85/month`** (`~$1.67M/year`) across `1,869` churned customers (`26.54%` churn rate).
- **Contract Concentration:** `Month-to-month` contracts (`42.71%` churn) drive **`86.86%`** (`$120,847.10/mo`) of all monthly revenue leakage.
- **Early-Tenure Danger Zone:** Customers in `0–6 months` churn at **`52.94%`** (`$49,896.10/mo` lost).

## Model Performance (80/20 Stratified Split, Leak-Free Sklearn Pipeline)
| Model | ROC-AUC | PR-AUC | Recall | Top-20% Risk Recall |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.8416` | `0.6326` | `77.81%` | `50.00%` |
| **XGBoost (Regularized)** | **`0.8468`** | **`0.6648`** | **`79.41%`** | **`51.34%`** |

## Quick Start
```powershell
cd churn-rag-analytics
.\.venv\Scripts\python.exe src\data_pipeline.py
.\.venv\Scripts\python.exe -m src.churn_model
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\streamlit.exe run app.py
```
