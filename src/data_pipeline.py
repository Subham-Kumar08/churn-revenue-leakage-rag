"""ETL & SQL Cohort Analytics Pipeline for IBM Telco Customer Churn (7,043 real customers)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = ROOT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
DB_PATH = ROOT_DIR / "data" / "churn.duckdb"
IBM_CHURN_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def download_telco_csv(raw_path: Path = RAW_CSV_PATH) -> Path:
    """Download IBM Telco Customer Churn CSV if missing."""
    if raw_path.exists():
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(IBM_CHURN_URL, raw_path)
    return raw_path


def build_churn_warehouse(
    raw_path: Path = RAW_CSV_PATH,
    db_path: Path = DB_PATH,
) -> dict[str, int | float]:
    """Clean IBM Telco Churn data, engineer analytical features, and load into DuckDB."""
    download_telco_csv(raw_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    df = pd.read_csv(raw_path)
    raw_rows = len(df)

    # Clean whitespace & drop exact duplicate customerIDs if any
    df["customerID"] = df["customerID"].astype(str).str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["customerID"]).copy()
    duplicates_removed = before_dedup - len(df)

    # Famous real-world quirk: TotalCharges has blank strings (" ") for tenure=0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_total_charges = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df["churn_flag"] = (df["Churn"].str.strip() == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    # Feature engineering for analytics & ML
    df["tenure_cohort"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 100],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
    ).astype(str)

    df["addon_count"] = sum((df[col] == "Yes").astype(int) for col in ADDON_COLS)
    df["charge_per_service"] = (df["MonthlyCharges"] / (df["addon_count"] + 1)).round(2)
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)

    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE telco_customers AS SELECT * FROM df")

    kpis = con.execute(
        """
        SELECT
            COUNT(*) AS total_customers,
            SUM(churn_flag) AS churned_customers,
            ROUND(100.0 * AVG(churn_flag), 2) AS churn_rate_pct,
            ROUND(SUM(MonthlyCharges), 2) AS total_mrr,
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS churned_mrr_leakage
        FROM telco_customers
        """
    ).fetchone()
    con.close()

    return {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "blank_total_charges_imputed": blank_total_charges,
        "total_customers": int(kpis[0]),
        "churned_customers": int(kpis[1]),
        "churn_rate_pct": float(kpis[2]),
        "total_mrr": float(kpis[3]),
        "churned_mrr_leakage": float(kpis[4]),
    }


def run_cohort_sql_queries(db_path: Path = DB_PATH) -> dict[str, pd.DataFrame]:
    """Run analytical SQL queries (using CTEs & window functions) for cohort & leakage analysis."""
    con = duckdb.connect(str(db_path), read_only=True)

    by_contract = con.execute(
        """
        SELECT
            Contract AS contract_type,
            COUNT(*) AS customers,
            SUM(churn_flag) AS churned,
            ROUND(100.0 * AVG(churn_flag), 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost,
            ROUND(100.0 * SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END)
                / NULLIF(SUM(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END)) OVER (), 0), 2) AS pct_of_total_leakage
        FROM telco_customers
        GROUP BY 1
        ORDER BY mrr_lost DESC
        """
    ).fetchdf()

    by_tenure = con.execute(
        """
        SELECT
            tenure_cohort,
            COUNT(*) AS customers,
            SUM(churn_flag) AS churned,
            ROUND(100.0 * AVG(churn_flag), 2) AS churn_rate_pct,
            ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge,
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost
        FROM telco_customers
        GROUP BY 1
        ORDER BY CASE tenure_cohort
            WHEN '0-6m' THEN 1
            WHEN '6-12m' THEN 2
            WHEN '1-2y' THEN 3
            WHEN '2-4y' THEN 4
            ELSE 5 END
        """
    ).fetchdf()

    by_internet_support = con.execute(
        """
        SELECT
            InternetService AS internet_service,
            TechSupport AS tech_support,
            COUNT(*) AS customers,
            ROUND(100.0 * AVG(churn_flag), 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost
        FROM telco_customers
        GROUP BY 1, 2
        ORDER BY churn_rate_pct DESC
        """
    ).fetchdf()

    con.close()
    return {
        "by_contract": by_contract,
        "by_tenure": by_tenure,
        "by_internet_support": by_internet_support,
    }


if __name__ == "__main__":
    audit = build_churn_warehouse()
    print(f"Built DuckDB warehouse at {DB_PATH}")
    print(audit)
