"""Automated tests for Project 2: IBM Telco + Custom Upload ETL, DuckDB cohorts, ML model, and RAG."""

import io
import pandas as pd
import pytest

from src.churn_model import explain_customer_drivers, score_customers, train_and_evaluate
from src.data_pipeline import (
    DB_PATH,
    build_churn_warehouse,
    build_custom_churn_warehouse,
    parse_uploaded_churn_file,
    run_cohort_sql_queries,
)
from src.retention_rag import RetentionRAG


@pytest.fixture(scope="session", autouse=True)
def setup_project():
    audit = build_churn_warehouse(db_path=DB_PATH)
    assert audit["total_customers"] == 7043
    assert audit["blank_total_charges_imputed"] == 11


def test_sql_cohorts_sum_to_100_percent():
    cohorts = run_cohort_sql_queries(DB_PATH)
    pct_sum = cohorts["by_contract"]["pct_of_total_leakage"].sum()
    assert 99.9 <= pct_sum <= 100.1
    assert len(cohorts["by_tenure"]) == 5


def test_ml_model_achieves_strong_roc_auc():
    res = train_and_evaluate(db_path=DB_PATH)
    assert res["xgboost"]["roc_auc"] >= 0.80
    assert res["logistic_regression"]["roc_auc"] >= 0.80
    assert res["xgboost"]["top20_pct_recall"] >= 0.45


def test_scoring_and_rag_playbook_retrieval():
    scored = score_customers(DB_PATH)
    top_cust = scored.iloc[0]
    drivers = explain_customer_drivers(top_cust)
    assert len(drivers) >= 1

    rag = RetentionRAG()
    plan = rag.generate_action_plan(top_cust, drivers, top_k=3)
    assert len(plan["playbooks"]) == 3
    assert plan["playbooks"][0]["score"] > 0
    assert len(plan["action_plan"]) > 20


def test_custom_uploaded_churn_xlsx_end_to_end(tmp_path):
    rows = []
    for i in range(60):
        churned = "Yes" if (i % 3 == 0) else "No"
        rows.append(
            {
                "user_id": f"U{i:03d}",
                "plan_tier": "Monthly" if churned == "Yes" else "Annual",
                "months_active": 2 if churned == "Yes" else 24,
                "mrr_usd": 95.0 if churned == "Yes" else 45.0,
                "support_tickets": 4 if churned == "Yes" else 0,
                "is_churned": churned,
            }
        )
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, index=False, engine="openpyxl")

    parsed = parse_uploaded_churn_file(buf.getvalue(), "saas_churn.xlsx")
    custom_db = tmp_path / "custom.duckdb"
    custom_mdl = tmp_path / "custom.joblib"

    audit = build_custom_churn_warehouse(
        parsed,
        id_col="user_id",
        target_col="is_churned",
        mrr_col="mrr_usd",
        segment_col="plan_tier",
        tenure_col="months_active",
        db_path=custom_db,
    )
    assert audit["total_customers"] == 60
    assert audit["churned_customers"] == 20

    metrics = train_and_evaluate(db_path=custom_db, model_path=custom_mdl, metrics_path=None)
    assert metrics["xgboost"]["roc_auc"] >= 0.80

    scored = score_customers(db_path=custom_db, model_path=custom_mdl)
    drivers = explain_customer_drivers(scored.iloc[0], metrics["top_features"])
    plan = RetentionRAG().generate_action_plan(scored.iloc[0], drivers)
    assert len(plan["playbooks"]) == 3
