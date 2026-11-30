"""ETL & SQL Cohort Analytics Pipeline for IBM Telco Churn and Custom Uploaded Churn Datasets."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple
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


def parse_uploaded_churn_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel file cleanly with encoding fallback."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin1")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Please upload a .csv or .xlsx file.")

    df = df.dropna(how="all").copy()
    if df.empty:
        raise ValueError("Uploaded file contains 0 rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _to_binary_churn(series: pd.Series) -> pd.Series:
    """Convert common churn label formats (Yes/No, 1/0, True/False, Churned) into 0/1."""
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").fillna(0)
        return (vals > 0).astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    pos_tokens = {"yes", "y", "1", "true", "churn", "churned", "exited", "left", "cancelled", "canceled"}
    if normalized.isin(pos_tokens).any():
        return normalized.isin(pos_tokens).astype(int)

    # Fallback: treat minority class in a 2-class column as positive (1)
    counts = normalized.value_counts()
    if len(counts) == 2:
        minority = counts.index[-1]
        return (normalized == minority).astype(int)
    raise ValueError("Could not infer binary churn values from target column. Use 1/0 or Yes/No.")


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

    df["customerID"] = df["customerID"].astype(str).str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["customerID"]).copy()
    duplicates_removed = before_dedup - len(df)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_total_charges = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df["churn_flag"] = (df["Churn"].str.strip() == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["segment_group"] = df["Contract"].astype(str)

    df["tenure_cohort"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 1000],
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
            COUNT(*), SUM(churn_flag), ROUND(100.0 * AVG(churn_flag), 2),
            ROUND(SUM(MonthlyCharges), 2),
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2)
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


def build_custom_churn_warehouse(
    df: pd.DataFrame,
    id_col: str,
    target_col: str,
    mrr_col: str,
    segment_col: Optional[str],
    tenure_col: Optional[str],
    db_path: Path,
) -> dict[str, int | float]:
    """Normalize any user-uploaded churn DataFrame into DuckDB for SQL cohorts + dynamic ML."""
    work = df.copy()
    work["customerID"] = work[id_col].astype(str).str.strip()
    work = work.drop_duplicates(subset=["customerID"]).copy()

    work["churn_flag"] = _to_binary_churn(work[target_col])
    if work["churn_flag"].nunique() < 2:
        raise ValueError("Target column must contain both churned and retained examples.")

    work["MonthlyCharges"] = pd.to_numeric(work[mrr_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    work["segment_group"] = (
        work[segment_col].fillna("Unknown").astype(str) if segment_col and segment_col in work.columns else "All Customers"
    )

    if tenure_col and tenure_col in work.columns:
        work["tenure"] = pd.to_numeric(work[tenure_col], errors="coerce").fillna(0.0)
        work["tenure_cohort"] = pd.cut(
            work["tenure"],
            bins=[-1, 6, 12, 24, 48, 100000],
            labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
        ).astype(str)
    else:
        work["tenure"] = 0.0
        work["tenure_cohort"] = "Unknown"

    # Drop raw target_col so it is never accidentally leaked as an ML feature
    drop_cols = [c for c in {target_col, id_col} if c in work.columns and c not in {"customerID", "MonthlyCharges", "tenure"}]
    if drop_cols:
        work = work.drop(columns=drop_cols)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE telco_customers AS SELECT * FROM work")
    kpis = con.execute(
        """
        SELECT
            COUNT(*), SUM(churn_flag), ROUND(100.0 * AVG(churn_flag), 2),
            ROUND(SUM(MonthlyCharges), 2),
            ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2)
        FROM telco_customers
        """
    ).fetchone()
    con.close()

    return {
        "raw_rows": len(df),
        "total_customers": int(kpis[0]),
        "churned_customers": int(kpis[1]),
        "churn_rate_pct": float(kpis[2]),
        "total_mrr": float(kpis[3]),
        "churned_mrr_leakage": float(kpis[4]),
    }


def run_cohort_sql_queries(db_path: Path = DB_PATH) -> dict[str, pd.DataFrame]:
    """Run analytical SQL queries (CTEs & window functions) for segment & tenure leakage."""
    con = duckdb.connect(str(db_path), read_only=True)
    cols = {r[0] for r in con.execute("DESCRIBE telco_customers").fetchall()}
    seg_col = "segment_group" if "segment_group" in cols else "Contract"

    by_contract = con.execute(
        f"""
        SELECT
            {seg_col} AS contract_type,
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
            WHEN '4y+' THEN 5
            ELSE 6 END
        """
    ).fetchdf()

    result: Dict[str, pd.DataFrame] = {"by_contract": by_contract, "by_tenure": by_tenure}
    if {"InternetService", "TechSupport"}.issubset(cols):
        result["by_internet_support"] = con.execute(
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
    return result


if __name__ == "__main__":
    audit = build_churn_warehouse()
    print(f"Built DuckDB warehouse at {DB_PATH}")
    print(audit)
