"""RAG Retention Playbook Engine: Retrieves targeted retention strategies and synthesizes action plans."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PlaybookDoc:
    playbook_id: str
    title: str
    target_segment: str
    strategy: str
    expected_lift: str


PLAYBOOKS: List[PlaybookDoc] = [
    PlaybookDoc(
        playbook_id="pb_contract_migration",
        title="Month-to-Month to Annual Contract Migration Offer",
        target_segment="Month-to-month contract customers with tenure > 3 months",
        strategy=(
            "Offer a 15% discount or 1 free month when upgrading from Month-to-month to a 1-year contract, "
            "framed as price-lock protection against upcoming rate adjustments."
        ),
        expected_lift="Reduces 12-month churn by ~35–45% in month-to-month cohorts.",
    ),
    PlaybookDoc(
        playbook_id="pb_early_onboarding",
        title="0–6 Month Early-Tenure Concierge Onboarding",
        target_segment="New customers in their first 6 months (early tenure danger zone)",
        strategy=(
            "Trigger a proactive Day-14 and Day-45 check-in call/SMS, verify setup/first-value milestones, "
            "and waive onboarding or service visit fees to build early trust."
        ),
        expected_lift="Cuts early-life 90-day churn by ~25%.",
    ),
    PlaybookDoc(
        playbook_id="pb_fiber_defense",
        title="High-ARPU Value & Competitor Defense Bundle",
        target_segment="High-bill subscribers (MonthlyCharges >= $75) or Fiber optic tier",
        strategy=(
            "Address price sensitivity by bundling free speed/priority stability monitoring or a loyalty credit "
            "($10/mo for 6 months) rather than waiting for a cancellation call."
        ),
        expected_lift="Retains high-ARPU accounts with >3x ROI on discount cost.",
    ),
    PlaybookDoc(
        playbook_id="pb_tech_security_bundle",
        title="Zero-Cost Tech Support & Security Add-On Trial",
        target_segment="Subscribers without TechSupport or OnlineSecurity add-ons",
        strategy=(
            "Provide a complimentary 60-day trial of Tech Support + Online Security. Customers with 2+ active "
            "value-added services show significantly higher switching costs."
        ),
        expected_lift="Increases product stickiness and lowers support-related churn.",
    ),
    PlaybookDoc(
        playbook_id="pb_autopay_incentive",
        title="Manual Billing to Auto-Pay Migration Incentive",
        target_segment="Electronic check or manual-billing payers",
        strategy=(
            "Eliminate manual payment friction and involuntary churn by offering a one-time $15 bill credit "
            "for switching from manual payment to Credit Card or Bank Auto-Pay."
        ),
        expected_lift="Reduces payment-failure and bill-shock churn by ~20%.",
    ),
    PlaybookDoc(
        playbook_id="pb_bill_shock_audit",
        title="High-Bill Right-Sizing & Loyalty Credit",
        target_segment="High MonthlyCharges customers with low add-on utilization",
        strategy=(
            "Run an automated bill audit to remove unused add-ons or apply a targeted 10% loyalty "
            "credit for 6 months before the customer shops competitors."
        ),
        expected_lift="Preserves net LTV while lowering monthly bill complaints.",
    ),
]


class RetentionRAG:
    """Retrieves top-k retention playbooks for a customer's churn drivers using TF-IDF + Cosine Similarity."""

    def __init__(self, playbooks: List[PlaybookDoc] | None = None, api_key: Optional[str] = None) -> None:
        self.playbooks = playbooks or PLAYBOOKS
        self.corpus = [f"{p.title} {p.target_segment} {p.strategy}" for p in self.playbooks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.client = None
        if self.api_key:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)

    def retrieve_playbooks(self, query: str, top_k: int = 3) -> List[tuple[PlaybookDoc, float]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.doc_matrix).flatten()
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self.playbooks[i], float(round(scores[i], 4))) for i in ranked]

    def generate_action_plan(self, customer_row: pd.Series, drivers: List[str], top_k: int = 3) -> dict:
        query_parts = [
            f"Segment {customer_row.get('segment_group', '')}",
            f"Contract {customer_row.get('Contract', '')}",
            f"tenure {customer_row.get('tenure', 0)} months",
            f"InternetService {customer_row.get('InternetService', '')}",
            f"TechSupport {customer_row.get('TechSupport', '')}",
            f"OnlineSecurity {customer_row.get('OnlineSecurity', '')}",
            f"PaymentMethod {customer_row.get('PaymentMethod', '')}",
            f"MonthlyCharges {customer_row.get('MonthlyCharges', 0)}",
            " ".join(drivers),
        ]
        hits = self.retrieve_playbooks(" ".join(query_parts), top_k=top_k)

        retrieved_meta = [
            {
                "id": pb.playbook_id,
                "title": pb.title,
                "score": score,
                "strategy": pb.strategy,
                "expected_lift": pb.expected_lift,
            }
            for pb, score in hits
        ]

        cust_id = customer_row.get("customerID", "Customer")
        prob = float(customer_row.get("churn_probability", 0.0))
        mrr = float(customer_row.get("MonthlyCharges", 0.0))
        tenure = int(float(customer_row.get("tenure", 0) or 0))

        if self.client is not None:
            pb_context = "\n".join(
                f"- {m['title']} (sim={m['score']}): {m['strategy']} ({m['expected_lift']})"
                for m in retrieved_meta
            )
            prompt = (
                "You are a Customer Retention Strategist.\n"
                f"Customer ID: {cust_id}\n"
                f"Churn Probability: {prob*100:.1f}% | Monthly Revenue: ${mrr:.2f} | Tenure: {tenure} months\n"
                f"Key Risk Drivers: {', '.join(drivers)}\n\n"
                f"Retrieved Retention Playbooks:\n{pb_context}\n\n"
                "Write a concise, actionable 3-bullet retention plan tailored to this customer."
            )
            try:
                resp = self.client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                if resp.text:
                    return {
                        "mode": "gemini",
                        "playbooks": retrieved_meta,
                        "action_plan": resp.text.strip(),
                    }
            except Exception:
                pass

        bullets = [
            f"{idx}. **{m['title']}**: {m['strategy']} *(Expected impact: {m['expected_lift']})*"
            for idx, m in enumerate(retrieved_meta, 1)
        ]
        plan = (
            f"**Retention Plan for `{cust_id}` "
            f"(Churn Risk: {prob*100:.1f}% | MRR: ${mrr:.2f}/mo)**\n\n"
            + "\n".join(bullets)
        )
        return {
            "mode": "offline_fallback",
            "playbooks": retrieved_meta,
            "action_plan": plan,
        }
