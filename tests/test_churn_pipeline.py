"""Automated tests for Project 2: ETL cleaning, DuckDB cohorts, ML model ROC-AUC, and RAG retrieval."""

import pytest

from src.churn_model import explain_customer_drivers, score_customers, train_and_evaluate
from src.data_pipeline import DB_PATH, build_churn_warehouse, run_cohort_sql_queries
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
