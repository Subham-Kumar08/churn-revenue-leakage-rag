"""Automated tests for Project 2: IBM Telco + Custom Upload ETL, DuckDB cohorts, ML model, and RAG."""

import io

import duckdb
import pandas as pd
import pytest

from src.churn_model import active_customers, explain_customer_drivers, score_customers, train_and_evaluate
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
    # Use the committed warehouse when it exists, so tests run offline and in CI;
    # rebuild from the IBM download only when it is missing.
    if not DB_PATH.exists():
        build_churn_warehouse(db_path=DB_PATH)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    total, blank_charges = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN TotalCharges = 0 THEN 1 ELSE 0 END) FROM telco_customers"
    ).fetchone()
    con.close()
    assert total == 7043
    assert blank_charges == 11  # the 11 blank TotalCharges values imputed as 0


def test_leakage_numbers_match_readme():
    cohorts = run_cohort_sql_queries(DB_PATH)
    by_contract = cohorts["by_contract"].set_index("contract_type")
    assert round(by_contract["mrr_lost"].sum(), 2) == 139130.85
    assert by_contract.loc["Month-to-month", "pct_of_total_leakage"] == 86.86
    assert by_contract.loc["Month-to-month", "churn_rate_pct"] == 42.71


def test_watchlist_excludes_customers_who_already_left(tmp_path):
    scored = score_customers(DB_PATH, model_path=tmp_path / "m.joblib")
    watchlist = active_customers(scored).head(50)
    assert len(watchlist) == 50
    assert (watchlist["churn_flag"] == 0).all()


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
