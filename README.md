# Customer Churn & Revenue Leakage Analytics + RAG Retention Playbook

An end-to-end **Data Analytics + Machine Learning + RAG** decision system built on the real **IBM Telco Customer Churn dataset (7,043 customers)** to quantify monthly revenue leakage, predict high-risk accounts without data leakage, and generate personalized retention playbooks.

## Problem It Solves
Subscription businesses often track overall churn rate in static dashboards without knowing **where revenue is leaking**, **which top-risk customers to prioritize**, or **what retention offer matches each customer's risk drivers**. This project connects DuckDB SQL cohort analytics, XGBoost churn scoring, and a RAG retention playbook engine into one workflow.

## Key Business Insights (Observed from DuckDB SQL)
- **Total Monthly Revenue Leakage:** **`$139,130.85/month`** (`~$1.67M/year`) across `1,869` churned customers (`26.54%` churn rate out of `7,043` total customers).
- **Contract Concentration:** `Month-to-month` contracts have a **`42.71%`** churn rate and drive **`86.86%`** (`$120,847.10/mo`) of all monthly revenue leakage (vs `2.83%` for 2-year contracts).
- **Early-Tenure Danger Zone:** Customers in their first `0–6 months` churn at **`52.94%`**, representing `$49,896.10/mo` in lost MRR.

## Model Performance (80/20 Stratified Split, Leak-Free Sklearn Pipeline)
| Model | ROC-AUC | PR-AUC | Recall | Top-20% Risk Recall |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.8416` | `0.6326` | `77.81%` | `50.00%` |
| **XGBoost (Regularized)** | **`0.8468`** | **`0.6648`** | **`79.41%`** | **`51.34%`** |

Targeting just the **top 20% highest-risk customers** scored by XGBoost captures **`51.34%`** of all churners.

## Tech Stack
- **Data Cleaning & SQL Analytics:** Python, Pandas, DuckDB (CTEs, window functions, cohort analysis)
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `LogisticRegression`), XGBoost (`XGBClassifier`)
- **AI & RAG:** TF-IDF + Cosine Similarity Playbook Retriever, Google Gemini 2.5 Flash (`google-genai`) + offline fallback
- **Dashboard & Testing:** Streamlit, Plotly, Pytest (3/3 integration tests passing)

## Quick Start
```powershell
cd churn-rag-analytics
.\.venv\Scripts\python.exe src\data_pipeline.py
.\.venv\Scripts\python.exe -m src.churn_model
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\streamlit.exe run app.py
```
To enable live Gemini 2.5 Flash playbook synthesis, copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` (or paste it in the Streamlit sidebar).
