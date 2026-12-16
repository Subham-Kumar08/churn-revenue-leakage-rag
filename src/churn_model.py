"""Leak-Free Dynamic Churn Prediction Pipeline (Logistic Regression vs XGBoost) & Revenue-at-Risk Scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data_pipeline import DB_PATH, build_churn_warehouse


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

EXCLUDED_COLS = {"customerID", "Churn", "churn_flag", "segment_group", "tenure_cohort"}


def load_telco_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    if not db_path.exists():
        build_churn_warehouse(db_path=db_path)
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("SELECT * FROM telco_customers").fetchdf()
    con.close()
    return df


def infer_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Dynamically infer numeric and low-cardinality categorical features without leaking IDs or targets."""
    num_cols: List[str] = []
    cat_cols: List[str] = []
    for col in df.columns:
        if col in EXCLUDED_COLS:
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique(dropna=True) > 1:
                num_cols.append(col)
        else:
            # Skip high-cardinality free-text/ID columns
            if 1 < df[col].nunique(dropna=True) <= 30:
                cat_cols.append(col)
    return num_cols, cat_cols


def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def _evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    cutoff_idx = int(np.ceil(0.20 * len(y_prob)))
    top20_indices = np.argsort(y_prob)[::-1][:cutoff_idx]
    top20_recall = float(y_true[top20_indices].sum() / max(y_true.sum(), 1))

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "top20_pct_recall": round(top20_recall, 4),
    }


def train_and_evaluate(
    db_path: Path = DB_PATH,
    model_path: Path | None = MODEL_PATH,
    metrics_path: Path | None = METRICS_PATH,
) -> Dict[str, Any]:
    """Train Logistic Regression & XGBoost on any DuckDB churn table using leak-free pipelines."""
    df = load_telco_df(db_path)
    num_cols, cat_cols = infer_feature_columns(df)
    if not num_cols and not cat_cols:
        raise ValueError("No valid predictive features found in dataset.")

    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    y = df["churn_flag"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    lr_pipe = Pipeline(
        steps=[
            ("prep", _build_preprocessor(num_cols, cat_cols)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    lr_metrics = _evaluate_binary(y_test, lr_probs)

    xgb_pipe = Pipeline(
        steps=[
            ("prep", _build_preprocessor(num_cols, cat_cols)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    xgb_pipe.fit(X_train, y_train)
    xgb_probs = xgb_pipe.predict_proba(X_test)[:, 1]
    xgb_metrics = _evaluate_binary(y_test, xgb_probs)

    prep = xgb_pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()
    importances = xgb_pipe.named_steps["clf"].feature_importances_
    top_features = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
        .to_dict(orient="records")
    )
    for row in top_features:
        row["feature"] = row["feature"].replace("num__", "").replace("cat__", "")
        row["importance"] = round(float(row["importance"]), 4)

    if xgb_metrics["roc_auc"] >= lr_metrics["roc_auc"]:
        best_model_name = "XGBoost"
        best_pipe = xgb_pipe
        best_probs_test = xgb_probs
    else:
        best_model_name = "LogisticRegression"
        best_pipe = lr_pipe
        best_probs_test = lr_probs

    test_df = df.iloc[X_test.index].copy()
    test_df["pred_prob"] = best_probs_test
    high_risk_test = test_df[test_df["pred_prob"] >= 0.65]
    test_mrr_at_risk = round(float(high_risk_test["MonthlyCharges"].sum()), 2)

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": best_pipe, "num_cols": num_cols, "cat_cols": cat_cols}, model_path)

    results = {
        "best_model": best_model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "churn_base_rate_pct": round(float(100.0 * y.mean()), 2),
        "logistic_regression": lr_metrics,
        "xgboost": xgb_metrics,
        "top_features": top_features,
        "test_high_risk_customers": int(len(high_risk_test)),
        "test_high_risk_mrr": test_mrr_at_risk,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(results, indent=2))
    return results


def score_customers(db_path: Path = DB_PATH, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    """Score all customers and rank by expected monthly revenue at risk."""
    if not model_path.exists():
        train_and_evaluate(db_path=db_path, model_path=model_path)

    artifact = joblib.load(model_path)
    # Handle backward-compatible raw Pipeline or new dict artifact
    if isinstance(artifact, dict):
        pipe = artifact["pipeline"]
        num_cols = artifact["num_cols"]
        cat_cols = artifact["cat_cols"]
    else:
        pipe = artifact
        df_tmp = load_telco_df(db_path)
        num_cols, cat_cols = infer_feature_columns(df_tmp)

    df = load_telco_df(db_path)
    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    probs = pipe.predict_proba(X)[:, 1]

    scored = df.copy()
    scored["churn_probability"] = np.round(probs, 4)
    scored["expected_mrr_at_risk"] = np.round(scored["MonthlyCharges"] * scored["churn_probability"], 2)
    scored["risk_tier"] = pd.cut(
        scored["churn_probability"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return scored.sort_values("expected_mrr_at_risk", ascending=False)


def active_customers(scored: pd.DataFrame) -> pd.DataFrame:
    """Customers who have not churned yet: the only ones a retention campaign can still save."""
    return scored[scored["churn_flag"] == 0]


def explain_customer_drivers(row: pd.Series, top_features: List[dict] | None = None) -> List[str]:
    """Extract human-readable risk drivers for IBM Telco or any custom uploaded dataset."""
    drivers = []
    if row.get("Contract") == "Month-to-month":
        drivers.append("Month-to-month contract (no lock-in)")
    if "tenure" in row and pd.notna(row["tenure"]) and float(row["tenure"]) > 0:
        if float(row["tenure"]) <= 6:
            drivers.append(f"Early tenure ({int(row['tenure'])} months — onboarding danger zone)")
        elif float(row["tenure"]) <= 12:
            drivers.append(f"First-year customer ({int(row['tenure'])} months)")
    if row.get("InternetService") == "Fiber optic":
        drivers.append("Fiber optic subscriber (high price sensitivity)")
    if row.get("TechSupport") == "No":
        drivers.append("No Tech Support plan")
    if row.get("OnlineSecurity") == "No":
        drivers.append("No Online Security add-on")
    if row.get("PaymentMethod") == "Electronic check":
        drivers.append("Electronic check payment (manual billing friction)")
    if row.get("MonthlyCharges", 0) >= 75:
        drivers.append(f"High monthly charge (${float(row['MonthlyCharges']):.2f}/mo)")
    if "addon_count" in row and int(row["addon_count"]) <= 1:
        drivers.append(f"Low product stickiness ({int(row['addon_count'])} add-on)")

    # Generic fallback for custom uploaded schemas
    if not drivers and top_features:
        for feat in top_features[:4]:
            fname = feat["feature"]
            col = fname.split("_")[0] if fname not in row.index else fname
            if col in row.index:
                drivers.append(f"Key model driver `{col}` = {row[col]}")
    return drivers or [f"Segment: {row.get('segment_group', 'Standard')} | MRR: ${float(row.get('MonthlyCharges', 0)):.2f}"]


if __name__ == "__main__":
    res = train_and_evaluate()
    print(json.dumps(res, indent=2))
