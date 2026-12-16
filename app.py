"""Streamlit Dashboard: Customer Churn & Revenue Leakage Analytics + RAG Retention Playbook."""

from __future__ import annotations

from datetime import datetime
import json
import os
import tempfile
import uuid
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.churn_model import (
    METRICS_PATH,
    MODEL_PATH,
    active_customers,
    explain_customer_drivers,
    score_customers,
    train_and_evaluate,
)
from src.data_pipeline import (
    DB_PATH,
    build_churn_warehouse,
    build_custom_churn_warehouse,
    parse_uploaded_churn_file,
    run_cohort_sql_queries,
)
from src.retention_rag import RetentionRAG

load_dotenv()

st.set_page_config(
    page_title="Churn & Revenue Leakage Copilot",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean UI styling
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DB_PATH.exists():
    with st.spinner("Loading IBM Telco Customer Churn warehouse..."):
        build_churn_warehouse(db_path=DB_PATH)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    with st.spinner("Training Logistic Regression & XGBoost churn models..."):
        train_and_evaluate(db_path=DB_PATH, model_path=MODEL_PATH, metrics_path=METRICS_PATH)


def _guess_column(columns: list[str], keywords: tuple[str, ...], fallback_idx: int = 0) -> str:
    for c in columns:
        if any(k in c.lower() for k in keywords):
            return c
    return columns[min(fallback_idx, len(columns) - 1)]


with st.sidebar:
    st.header("1. Data Source")
    data_mode = st.radio(
        "Choose dataset:",
        ["IBM Telco Churn (7,043 real customers)", "Upload Your Own CSV / Excel"],
    )

    active_db_path = DB_PATH
    active_model_path = MODEL_PATH
    active_metrics = json.loads(METRICS_PATH.read_text())
    dataset_label = "IBM Telco Customer Churn (7,043 records)"

    churn_hist_dir = Path(tempfile.gettempdir()) / "churn_rag_uploads"

    # Upload history lives in this visitor's own session, so visitors never see each other's files.
    def _load_churn_history() -> list[dict]:
        items = st.session_state.get("churn_upload_history", [])
        return [h for h in items if Path(h["db_path"]).exists() and Path(h["mdl_path"]).exists()]

    def _save_churn_history(items: list[dict]) -> None:
        st.session_state["churn_upload_history"] = items[:15]

    if data_mode == "Upload Your Own CSV / Excel":
        uploaded = st.file_uploader("Upload a churn .csv or .xlsx file", type=["csv", "xlsx"])
        sample_csv = (
            "customer_id,plan_tier,tenure_months,monthly_spend,support_tickets,churn\n"
            "C001,Monthly,2,89.5,4,Yes\nC002,Annual,36,49.0,0,No\n"
            "C003,Monthly,4,95.0,3,Yes\nC004,Two-Year,48,55.0,1,No\n"
            "C005,Monthly,1,79.0,5,Yes\nC006,Annual,24,42.0,0,No\n"
            "C007,Monthly,5,99.0,3,Yes\nC008,Annual,18,52.0,1,No\n"
            "C009,Monthly,3,84.0,2,Yes\nC010,Two-Year,60,60.0,0,No\n"
        )
        st.download_button(
            "Download Sample Churn CSV",
            data=sample_csv.encode("utf-8"),
            file_name="sample_churn_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if uploaded is not None:
            try:
                raw_df = parse_uploaded_churn_file(uploaded.getvalue(), uploaded.name)
                cols = list(raw_df.columns)
                st.caption("Map your columns (auto-detected):")
                id_col = st.selectbox("Customer ID column", cols, index=cols.index(_guess_column(cols, ("id", "cust", "user"), 0)))
                target_col = st.selectbox("Churn Target column (Yes/No or 1/0)", cols, index=cols.index(_guess_column(cols, ("churn", "exit", "cancel", "left"), len(cols) - 1)))
                mrr_col = st.selectbox("Monthly Revenue / Spend column", cols, index=cols.index(_guess_column(cols, ("month", "mrr", "rev", "spend", "charge", "amount", "balance"), 0)))
                seg_options = ["(None)"] + cols
                guessed_seg = _guess_column(cols, ("contract", "plan", "segment", "tier", "geo", "country"), 0)
                seg_choice = st.selectbox("Segment / Plan column (optional)", seg_options, index=seg_options.index(guessed_seg))
                ten_options = ["(None)"] + cols
                guessed_ten = next((c for c in cols if any(k in c.lower() for k in ("tenure", "month", "age"))), "(None)")
                ten_choice = st.selectbox("Tenure column (optional)", ten_options, index=ten_options.index(guessed_ten))

                upload_sig = f"{uploaded.name}:{uploaded.size}:{id_col}:{target_col}:{mrr_col}:{seg_choice}:{ten_choice}"
                if st.button("Load & Train Churn Model", type="primary", use_container_width=True) or st.session_state.get("churn_upload_sig") == upload_sig:
                    if st.session_state.get("churn_upload_sig") != upload_sig:
                        with st.spinner("Cleaning data, building DuckDB cohorts & training XGBoost..."):
                            sess_dir = churn_hist_dir / uuid.uuid4().hex
                            custom_db = sess_dir / "custom_churn.duckdb"
                            custom_mdl = sess_dir / "custom_model.joblib"
                            custom_met = sess_dir / "custom_metrics.json"
                            build_custom_churn_warehouse(
                                raw_df,
                                id_col=id_col,
                                target_col=target_col,
                                mrr_col=mrr_col,
                                segment_col=None if seg_choice == "(None)" else seg_choice,
                                tenure_col=None if ten_choice == "(None)" else ten_choice,
                                db_path=custom_db,
                            )
                            res = train_and_evaluate(db_path=custom_db, model_path=custom_mdl, metrics_path=custom_met)
                            st.session_state["churn_upload_sig"] = upload_sig
                            st.session_state["churn_upload_db"] = str(custom_db)
                            st.session_state["churn_upload_mdl"] = str(custom_mdl)
                            st.session_state["churn_upload_metrics"] = res
                            st.session_state["churn_upload_name"] = uploaded.name
                            st.session_state["churn_upload_rows"] = len(raw_df)

                            hist = [h for h in _load_churn_history() if h["filename"] != uploaded.name]
                            hist.insert(
                                0,
                                {
                                    "filename": uploaded.name,
                                    "rows": len(raw_df),
                                    "roc_auc": res["xgboost"]["roc_auc"],
                                    "db_path": str(custom_db),
                                    "mdl_path": str(custom_mdl),
                                    "metrics": res,
                                    "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                },
                            )
                            _save_churn_history(hist)
            except Exception as exc:
                st.error(f"Could not process file: {exc}")

        if st.session_state.get("churn_upload_db") and Path(st.session_state["churn_upload_db"]).exists():
            active_db_path = Path(st.session_state["churn_upload_db"])
            active_model_path = Path(st.session_state["churn_upload_mdl"])
            active_metrics = st.session_state["churn_upload_metrics"]
            dataset_label = f"Custom File: {st.session_state['churn_upload_name']} ({st.session_state['churn_upload_rows']:,} rows)"
            st.success(f"Loaded `{st.session_state['churn_upload_name']}` (ROC-AUC: {active_metrics['xgboost']['roc_auc']:.3f})")

        churn_hist = _load_churn_history()
        with st.expander(f"📜 Upload History ({len(churn_hist)})", expanded=len(churn_hist) > 0):
            if not churn_hist:
                st.caption("No uploaded churn files yet.")
            else:
                for idx, item in enumerate(churn_hist):
                    h1, h2 = st.columns([3, 1])
                    h1.caption(f"**{item['filename']}**\n{item['rows']:,} rows • AUC {item['roc_auc']:.3f} • {item['uploaded_at']}")
                    if h2.button("Open", key=f"churn_hist_{idx}"):
                        st.session_state["churn_upload_sig"] = f"hist:{item['db_path']}"
                        st.session_state["churn_upload_db"] = item["db_path"]
                        st.session_state["churn_upload_mdl"] = item["mdl_path"]
                        st.session_state["churn_upload_metrics"] = item["metrics"]
                        st.session_state["churn_upload_name"] = item["filename"]
                        st.session_state["churn_upload_rows"] = item["rows"]
                        st.rerun()
                if st.button("Clear History", key="clear_churn_hist"):
                    _save_churn_history([])
                    st.rerun()

    st.divider()
    st.header("2. AI & Model Snapshot")
    api_key = st.text_input(
        "Gemini API Key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Optional: enables live Gemini 2.5 Flash retention plans.",
    )
    st.write(f"• **Best Model:** {active_metrics['best_model']}")
    st.write(f"• **XGBoost ROC-AUC:** `{active_metrics['xgboost']['roc_auc']:.4f}`")
    st.write(f"• **Top-20% Risk Recall:** `{active_metrics['xgboost']['top20_pct_recall']*100:.1f}%`")

if data_mode == "Upload Your Own CSV / Excel" and active_db_path == DB_PATH:
    st.title("📉 Customer Churn & Revenue Leakage Copilot")
    st.info("Upload your `.csv` or `.xlsx` file in the left sidebar, confirm the column mapping, and click **Load & Train Churn Model**.")
    st.stop()

scored_df = score_customers(active_db_path, active_model_path)
cohorts = run_cohort_sql_queries(active_db_path)

st.title("📉 Customer Churn & Revenue Leakage Copilot")
st.caption(f"Active Dataset: **{dataset_label}** • DuckDB SQL Cohorts • Leak-Free XGBoost • RAG Retention Playbook")

# Portfolio Filter Bar (makes exploration intuitive for stakeholders)
with st.expander("Filter Portfolio View (Risk Tier & Segment)", expanded=False):
    f1, f2 = st.columns(2)
    selected_tiers = f1.multiselect("Risk Tiers", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    all_segments = sorted(scored_df["segment_group"].astype(str).unique().tolist())
    selected_segments = f2.multiselect("Segments", all_segments, default=all_segments)

filtered_df = scored_df[
    scored_df["risk_tier"].isin(selected_tiers) & scored_df["segment_group"].astype(str).isin(selected_segments)
]
if filtered_df.empty:
    st.warning("No customers match your current filter selection. Showing full dataset instead.")
    filtered_df = scored_df

# Customers who already churned cannot be saved, so every "who should we contact" view
# (watchlist, playbooks, ROI simulator) uses active customers only.
active_df = active_customers(filtered_df)

# Top Executive KPI Row
total_cust = len(filtered_df)
churn_rate = filtered_df["churn_flag"].mean() * 100
mrr_lost = filtered_df.loc[filtered_df["churn_flag"] == 1, "MonthlyCharges"].sum()
high_risk_cnt = int((active_df["risk_tier"] == "High").sum())
high_risk_mrr = active_df.loc[active_df["risk_tier"] == "High", "MonthlyCharges"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers in View", f"{total_cust:,}")
k2.metric("Observed Churn Rate", f"{churn_rate:.2f}%")
k3.metric("Monthly Revenue Lost", f"${mrr_lost:,.0f}", f"${mrr_lost*12:,.0f}/yr annualized", delta_color="inverse")
k4.metric("High-Risk Active Accounts", f"{high_risk_cnt:,}", f"${high_risk_mrr:,.0f}/mo at risk", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Revenue Leakage & Cohorts",
        "🤖 ML Model & Watchlist",
        "🧠 AI + RAG Retention Copilot",
        "💡 Retention ROI Simulator",
    ]
)

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        fig_contract = px.bar(
            cohorts["by_contract"],
            x="contract_type",
            y="mrr_lost",
            text="pct_of_total_leakage",
            color="churn_rate_pct",
            color_continuous_scale="Reds",
            title="Monthly Revenue Leakage ($) by Segment / Contract",
            labels={"mrr_lost": "Monthly Revenue Lost ($)", "contract_type": "Segment", "churn_rate_pct": "Churn %"},
        )
        fig_contract.update_traces(texttemplate="%{text}% of leakage", textposition="outside")
        st.plotly_chart(fig_contract, use_container_width=True)

    with col_b:
        tier_summary = (
            filtered_df.groupby("risk_tier", as_index=False)
            .agg(customers=("customerID", "count"), mrr=("MonthlyCharges", "sum"))
        )
        fig_donut = px.pie(
            tier_summary,
            names="risk_tier",
            values="mrr",
            hole=0.55,
            color="risk_tier",
            color_discrete_map={"High": "#EF553B", "Medium": "#FFA15A", "Low": "#00CC96"},
            title="Portfolio Monthly Revenue ($) by Predicted Risk Tier",
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        fig_tenure = px.bar(
            cohorts["by_tenure"],
            x="tenure_cohort",
            y="churn_rate_pct",
            text="churn_rate_pct",
            title="Churn Rate (%) by Tenure Cohort",
            labels={"churn_rate_pct": "Churn Rate (%)", "tenure_cohort": "Tenure Cohort"},
        )
        fig_tenure.update_traces(texttemplate="%{text}%", textposition="outside")
        st.plotly_chart(fig_tenure, use_container_width=True)

    with col_d:
        st.subheader("SQL Segment Breakdown")
        st.dataframe(cohorts["by_contract"], use_container_width=True)
        if "by_internet_support" in cohorts:
            st.subheader("Internet Service × Tech Support Risk Matrix")
            st.dataframe(cohorts["by_internet_support"], use_container_width=True)

with tab2:
    st.subheader("Held-Out Test Set Comparison (80/20 Stratified Split, Leak-Free Pipeline)")
    comp_df = pd.DataFrame(
        [
            {"Model": "Logistic Regression (Baseline)", **active_metrics["logistic_regression"]},
            {"Model": "XGBoost (Regularized)", **active_metrics["xgboost"]},
        ]
    )
    st.dataframe(comp_df, use_container_width=True)

    left_m, right_m = st.columns(2)
    with left_m:
        melted = comp_df.melt(id_vars="Model", value_vars=["roc_auc", "pr_auc", "recall", "top20_pct_recall"], var_name="Metric", value_name="Score")
        fig_comp = px.bar(melted, x="Metric", y="Score", color="Model", barmode="group", title="Model Evaluation Metrics")
        st.plotly_chart(fig_comp, use_container_width=True)
    with right_m:
        feat_df = pd.DataFrame(active_metrics["top_features"]).head(10)
        fig_feat = px.bar(
            feat_df.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 10 Global Churn Drivers (XGBoost)",
        )
        st.plotly_chart(fig_feat, use_container_width=True)

    st.subheader("Prioritized High-Risk Customer Watchlist (Active Customers Only)")
    default_cols = [c for c in ["customerID", "segment_group", "tenure", "MonthlyCharges", "churn_probability", "expected_mrr_at_risk", "risk_tier"] if c in filtered_df.columns]
    watchlist = active_df.head(50)
    st.dataframe(watchlist[default_cols], use_container_width=True)

    csv_export = watchlist[default_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Top 50 Watchlist (CSV)",
        data=csv_export,
        file_name="high_risk_churn_watchlist.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Personalized RAG Retention Playbook Generator")
    high_risk_pool = active_df[active_df["risk_tier"] == "High"].head(50)
    if high_risk_pool.empty:
        high_risk_pool = active_df.head(50)

    selected_id = st.selectbox("Select a High-Risk Customer:", high_risk_pool["customerID"].tolist())
    cust_row = high_risk_pool[high_risk_pool["customerID"] == selected_id].iloc[0]
    drivers = explain_customer_drivers(cust_row, active_metrics.get("top_features"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn Probability", f"{cust_row['churn_probability']*100:.1f}%")
    m2.metric("Monthly Bill", f"${cust_row['MonthlyCharges']:.2f}")
    m3.metric("Expected MRR at Risk", f"${cust_row['expected_mrr_at_risk']:.2f}")
    m4.metric("Segment", str(cust_row.get("segment_group", "N/A")))

    st.markdown("**Detected Risk Drivers:** " + " • ".join(f"`{d}`" for d in drivers))

    rag = RetentionRAG(api_key=api_key.strip() or None)
    output = rag.generate_action_plan(cust_row, drivers, top_k=3)

    st.subheader(f"Recommended Retention Action Plan ({'Gemini 2.5 Flash' if output['mode'] == 'gemini' else 'Offline Fallback'})")
    st.info(output["action_plan"])

    st.subheader("Retrieved RAG Playbooks & Similarity Scores")
    for pb in output["playbooks"]:
        st.markdown(f"**{pb['title']}** — similarity `{pb['score']}`")
        st.progress(min(max(float(pb["score"]), 0.05), 1.0))
        st.caption(f"{pb['strategy']} | Impact: {pb['expected_lift']}")

with tab4:
    st.subheader("Retention Campaign ROI Simulator")
    st.caption("Model the financial impact of deploying retention offers to your highest-risk segment.")
    s1, s2, s3 = st.columns(3)
    target_pct = s1.slider("% of High-Risk Accounts Contacted", min_value=10, max_value=100, value=50, step=5)
    save_rate = s2.slider("Expected Offer Save Rate (%)", min_value=5, max_value=50, value=20, step=5)
    discount_pct = s3.slider("Retention Offer Discount (% of MRR)", min_value=5, max_value=30, value=15, step=5)

    at_risk_pool = active_df[active_df["risk_tier"] == "High"]
    n_targeted = int(len(at_risk_pool) * (target_pct / 100.0))
    targeted_mrr = float(at_risk_pool.head(max(n_targeted, 1))["MonthlyCharges"].sum()) if n_targeted > 0 else 0.0

    gross_annual_saved = targeted_mrr * (save_rate / 100.0) * 12.0
    annual_discount_cost = targeted_mrr * (save_rate / 100.0) * (discount_pct / 100.0) * 12.0
    net_annual_saved = gross_annual_saved - annual_discount_cost
    roi_x = (net_annual_saved / max(annual_discount_cost, 1.0)) if annual_discount_cost > 0 else 0.0

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Accounts Targeted", f"{n_targeted:,}")
    r2.metric("Gross Annual MRR Saved", f"${gross_annual_saved:,.0f}")
    r3.metric("Annual Incentive Cost", f"${annual_discount_cost:,.0f}")
    r4.metric("Net Annual Impact", f"${net_annual_saved:,.0f}", f"{roi_x:.1f}x ROI")
