

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tata Play Retention Copilot",
    page_icon="ðŸ“º",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


# --------------------------------------------------
# 2. LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_csv(filename):
    path = OUTPUTS / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_data
def load_briefs():
    path = OUTPUTS / "retention_briefs.jsonl"

    if not path.exists():
        return []

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


@st.cache_resource
def load_churn_model():
    path = OUTPUTS / "churn_model.joblib"

    if path.exists():
        return joblib.load(path)

    return None


churn_data = load_csv("churn_features.csv")
priority = load_csv("retention_priority.csv")
segments = load_csv("segments.csv")
profiles = load_csv("segment_profiles.csv")
tickets = load_csv("ticket_classification.csv")
rag = load_csv("rag_eval.csv")
briefs = load_briefs()
model = load_churn_model()


# --------------------------------------------------
# 3. GENERATE CHURN RISK FOR ALL CUSTOMERS
# --------------------------------------------------

risk_data = pd.DataFrame()

if model is not None and not churn_data.empty:

    if hasattr(model, "feature_names_in_"):

        feature_names = list(model.feature_names_in_)

        if all(col in churn_data.columns for col in feature_names):

            probabilities = model.predict_proba(
                churn_data[feature_names]
            )[:, 1]

            risk_data = churn_data[
                ["subscriber_id"]
            ].copy()

            risk_data["churn_probability"] = probabilities

            risk_data["risk_band"] = risk_data[
                "churn_probability"
            ].apply(
                lambda x: "High" if x >= 0.40
                else "Medium" if x >= 0.20
                else "Low"
            )


# --------------------------------------------------
# 4. DASHBOARD HEADER
# --------------------------------------------------

st.title("ðŸ“º Tata Play Retention & Support Copilot")

st.write(
    "An AI-powered analytics dashboard to identify "
    "churn-risk customers, analyze customer segments, "
    "estimate revenue at risk and support customer retention."
)

st.divider()


# --------------------------------------------------
# 5. BUSINESS OVERVIEW
# --------------------------------------------------

st.header("ðŸ“Š Business Overview")

total_customers = len(churn_data)
total_priority = len(priority)

total_revenue_risk = (
    priority["revenue_at_risk_inr"].sum()
    if "revenue_at_risk_inr" in priority.columns
    else 0
)

high_risk = (
    (risk_data["risk_band"] == "High").sum()
    if not risk_data.empty else 0
)

medium_risk = (
    (risk_data["risk_band"] == "Medium").sum()
    if not risk_data.empty else 0
)

low_risk = (
    (risk_data["risk_band"] == "Low").sum()
    if not risk_data.empty else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Subscribers", f"{total_customers:,}")
col2.metric("High-Risk Customers", f"{high_risk:,}")
col3.metric("Priority Customers", f"{total_priority:,}")
col4.metric("Revenue at Risk", f"â‚¹{total_revenue_risk:,.2f}")

st.divider()


# --------------------------------------------------
# 6. CHURN RISK ANALYSIS
# --------------------------------------------------

st.header("âš ï¸ Customer Churn Risk Analysis")

if not risk_data.empty:

    risk_counts = (
        risk_data["risk_band"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Risk Distribution")

        st.bar_chart(risk_counts)

    with right:
        st.subheader("Risk Summary")

        st.dataframe(
            risk_counts.rename("Customers"),
            width='stretch'
        )

        st.write(
            "Risk thresholds: High â‰¥ 40%, "
            "Medium â‰¥ 20% and Low < 20%."
        )

else:
    st.warning("Churn model or churn data could not be loaded.")

st.divider()


# --------------------------------------------------
# 7. CUSTOMER SEGMENTATION
# --------------------------------------------------

st.header("ðŸ‘¥ Customer Segmentation")

if not profiles.empty:

    segment_names = {
        0: "Budget / Low Engagement",
        1: "Loyal Standard",
        2: "Premium / Highly Engaged",
        3: "At-Risk New"
    }

    display_profiles = profiles.copy()

    display_profiles["segment_name"] = (
        pd.to_numeric(display_profiles["segment_id"])
        .map(segment_names)
    )

    st.bar_chart(
        display_profiles.set_index("segment_name")[
            "subscribers"
        ]
    )

    st.subheader("Segment Profiles")

    st.dataframe(
        display_profiles,
        width='stretch',
        hide_index=True
    )

else:
    st.warning("Segment profiles are unavailable.")

st.divider()


# --------------------------------------------------
# 8. PRIORITY CUSTOMERS AND REVENUE AT RISK
# --------------------------------------------------

st.header("ðŸ’° Revenue at Risk")

if not priority.empty:

    st.write(
        "The following customers are selected for "
        "priority retention attention."
    )

    columns_to_show = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name"
    ]

    available_columns = [
        col for col in columns_to_show
        if col in priority.columns
    ]

    st.dataframe(
        priority[available_columns],
        width='stretch',
        hide_index=True
    )

    st.metric(
        "Total Revenue at Risk (Top Priority Customers)",
        f"â‚¹{total_revenue_risk:,.2f}"
    )

else:
    st.warning("Priority customer data is unavailable.")

st.divider()


# --------------------------------------------------
# 9. SUPPORT TICKET CLASSIFICATION
# --------------------------------------------------

st.header("ðŸŽ« Support Ticket Classification")

if not tickets.empty:

    st.write("Comparison of ticket classification strategies.")

    st.dataframe(
        tickets,
        width='stretch',
        hide_index=True
    )

    if "accuracy_percent" in tickets.columns:

        chart_data = tickets.set_index("strategy")[
            "accuracy_percent"
        ]

        st.subheader("Classification Accuracy")

        st.bar_chart(chart_data)

else:
    st.warning("Ticket classification results are unavailable.")

st.divider()


# --------------------------------------------------
# 10. POLICY RAG EVALUATION
# --------------------------------------------------

st.header("📚 Policy Assistant Evaluation")

if not rag.empty:

    answerable_mask = (
        rag["expected_file"].notna()
        & rag["expected_file"].astype(str).str.strip().ne("")
    )

    answerable = rag.loc[answerable_mask]
    unanswerable = rag.loc[~answerable_mask]

    total_questions = len(rag)
    total_answerable = len(answerable)
    total_unanswerable = len(unanswerable)

    top1_hits = (
        answerable["top1_hit"].astype(str).str.lower()
        .isin(["true", "1", "yes"]).sum()
    )

    grounded_hits = (
        answerable["grounded_fact_hit"].astype(str).str.lower()
        .isin(["true", "1", "yes"]).sum()
    )

    correct_fallbacks = (
        unanswerable["grounded_fallback"].astype(str).str.lower()
        .isin(["true", "1", "yes"]).sum()
    )

    top1_accuracy = (
        top1_hits / total_answerable * 100
        if total_answerable else 0
    )

    grounded_accuracy = (
        grounded_hits / total_answerable * 100
        if total_answerable else 0
    )

    fallback_accuracy = (
        correct_fallbacks / total_unanswerable * 100
        if total_unanswerable else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Evaluation Questions", total_questions)

    c2.metric(
        "Top-1 Source Accuracy",
        f"{top1_hits}/{total_answerable}",
        delta=f"{top1_accuracy:.2f}%"
    )

    c3.metric(
        "Grounded Fact Accuracy",
        f"{grounded_hits}/{total_answerable}",
        delta=f"{grounded_accuracy:.2f}%"
    )

    c4.metric(
        "Correct Fallbacks",
        f"{correct_fallbacks}/{total_unanswerable}",
        delta=f"{fallback_accuracy:.2f}%"
    )

    st.write("Policy evaluation results")

    st.dataframe(
        rag,
        width="stretch",
        hide_index=True
    )

else:
    st.warning("RAG evaluation results are unavailable.")

st.divider()

# 11. AI-GENERATED RETENTION BRIEFS
# --------------------------------------------------

st.header("ðŸ¤– AI Retention Recommendations")

if briefs:

    brief_df = pd.DataFrame(briefs)

    st.dataframe(
        brief_df,
        width='stretch',
        hide_index=True
    )

else:
    st.warning("Retention briefs are unavailable.")


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Tata Play Subscriber Retention & Support Copilot | "
    "Academic Capstone Project | "
    "Predictions and recommendations are model-generated."
)





