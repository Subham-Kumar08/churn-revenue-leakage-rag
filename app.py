"""Streamlit Dashboard: Customer Churn & Revenue Leakage Analytics + RAG Retention Playbook."""

from __future__ import annotations

import os
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.churn_model import (
    METRICS_PATH,
    MODEL_PATH,
    explain_customer_drivers,
    score_customers,
    train_and_evaluate,
)
from src.data_pipeline import DB_PATH, build_churn_warehouse, run_cohort_sql_queries
from src.retention_rag import RetentionRAG

load_dotenv()

st.set_page_config(page_title="Churn & Revenue Leakage Analytics + RAG", page_icon="📉", layout="wide")

if not DB_PATH.exists():
    with st.spinner("Cleaning IBM Telco dataset and building DuckDB warehouse..."):
        build_churn_warehouse(db_path=DB_PATH)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    with st.spinner("Training Logistic Regression & XGBoost churn models..."):
        train_and_evaluate(db_path=DB_PATH, model_path=MODEL_PATH, metrics_path=METRICS_PATH)

import json

metrics = json.loads(METRICS_PATH.read_text())

st.title("📉 Customer Churn & Revenue Leakage Analytics + RAG Playbook")
st.caption("Real IBM Telco Customer Churn dataset (7,043 customers) • DuckDB SQL Cohorts • XGBoost + RAG Retention Copilot.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API Key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Leave blank to use the built-in offline retention playbook generator.",
    )
    st.divider()
    st.subheader("Model Snapshot")
    st.write(f"**Best Model:** {metrics['best_model']}")
    st.write(f"**XGBoost ROC-AUC:** {metrics['xgboost']['roc_auc']:.4f}")
    st.write(f"**Top-20% Risk Recall:** {metrics['xgboost']['top20_pct_recall']*100:.1f}%")

scored_df = score_customers(DB_PATH, MODEL_PATH)
cohorts = run_cohort_sql_queries(DB_PATH)

tab1, tab2, tab3 = st.tabs(["1. Revenue Leakage & SQL Cohorts", "2. ML Model & Risk Watchlist", "3. AI + RAG Retention Copilot"])

with tab1:
    total_cust = len(scored_df)
    churn_rate = scored_df["churn_flag"].mean() * 100
    mrr_lost = scored_df.loc[scored_df["churn_flag"] == 1, "MonthlyCharges"].sum()
    annual_leakage = mrr_lost * 12

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_cust:,}")
    c2.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    c3.metric("Monthly Revenue Lost", f"${mrr_lost:,.0f}")
    c4.metric("Annualized Leakage", f"${annual_leakage:,.0f}")

    col_a, col_b = st.columns(2)
    with col_a:
        fig_contract = px.bar(
            cohorts["by_contract"],
            x="contract_type",
            y="mrr_lost",
            text="pct_of_total_leakage",
            title="Monthly Revenue Leakage ($) by Contract Type",
            labels={"mrr_lost": "Monthly Revenue Lost ($)", "contract_type": "Contract"},
        )
        fig_contract.update_traces(texttemplate="%{text}% of leakage", textposition="outside")
        st.plotly_chart(fig_contract, use_container_width=True)
    with col_b:
        fig_tenure = px.bar(
            cohorts["by_tenure"],
            x="tenure_cohort",
            y="churn_rate_pct",
            title="Churn Rate (%) by Tenure Cohort",
            labels={"churn_rate_pct": "Churn Rate (%)", "tenure_cohort": "Tenure Cohort"},
        )
        st.plotly_chart(fig_tenure, use_container_width=True)

    st.subheader("SQL Cohort Breakdown: Internet Service × Tech Support")
    st.dataframe(cohorts["by_internet_support"], use_container_width=True)

with tab2:
    st.subheader("Held-Out Test Set Model Comparison (80/20 Stratified Split)")
    comp_df = pd.DataFrame(
        [
            {"Model": "Logistic Regression (Baseline)", **metrics["logistic_regression"]},
            {"Model": "XGBoost (Regularized)", **metrics["xgboost"]},
        ]
    )
    st.dataframe(comp_df, use_container_width=True)

    feat_df = pd.DataFrame(metrics["top_features"]).head(10)
    fig_feat = px.bar(
        feat_df.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top 10 Global Churn Drivers (XGBoost Feature Importance)",
    )
    st.plotly_chart(fig_feat, use_container_width=True)

    st.subheader("Top 25 High-Risk Customers (Ranked by Expected Monthly Revenue at Risk)")
    watchlist_cols = [
        "customerID",
        "Contract",
        "tenure",
        "InternetService",
        "TechSupport",
        "PaymentMethod",
        "MonthlyCharges",
        "churn_probability",
        "expected_mrr_at_risk",
        "risk_tier",
    ]
    st.dataframe(scored_df[watchlist_cols].head(25), use_container_width=True)

with tab3:
    st.subheader("Personalized RAG Retention Playbook Generator")
    high_risk = scored_df[scored_df["risk_tier"] == "High"].head(50)
    selected_id = st.selectbox("Select a High-Risk Customer:", high_risk["customerID"].tolist())

    cust_row = high_risk[high_risk["customerID"] == selected_id].iloc[0]
    drivers = explain_customer_drivers(cust_row)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn Probability", f"{cust_row['churn_probability']*100:.1f}%")
    m2.metric("Monthly Bill", f"${cust_row['MonthlyCharges']:.2f}")
    m3.metric("Expected MRR at Risk", f"${cust_row['expected_mrr_at_risk']:.2f}")
    m4.metric("Tenure", f"{int(cust_row['tenure'])} months")

    st.write("**Detected Risk Drivers:**")
    for d in drivers:
        st.write(f"- {d}")

    rag = RetentionRAG(api_key=api_key.strip() or None)
    output = rag.generate_action_plan(cust_row, drivers, top_k=3)

    st.subheader(f"Recommended Retention Action Plan ({'Gemini 2.5 Flash' if output['mode'] == 'gemini' else 'Offline Fallback'})")
    st.info(output["action_plan"])

    with st.expander("View Retrieved RAG Playbooks & Cosine Similarity Scores"):
        for pb in output["playbooks"]:
            st.write(f"**{pb['title']}** *(similarity: {pb['score']})*")
            st.write(f"- Strategy: {pb['strategy']}")
            st.write(f"- Impact: {pb['expected_lift']}")
