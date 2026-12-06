
import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DB_FILE = ROOT / "data" / "tataplay.db"
POLICY_DIR = ROOT / "data" / "policies"
PRIORITY_FILE = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_FILE = ROOT / "outputs" / "segments.csv"

CHURN_MODEL_FILE = ROOT / "outputs" / "churn_model.joblib"
SPEND_MODEL_FILE = ROOT / "outputs" / "spend_model.joblib"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
SIX_MONTH_START = pd.Timestamp("2025-10-01")

TOP_K = 3


# ==================================================
# 2. PYDANTIC OUTPUT SCHEMA
# ==================================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=5)
    policy_source: str


# ==================================================
# 3. LOAD PROJECT DATA
# ==================================================

def load_project_data():

    connection = sqlite3.connect(DB_FILE)

    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers", connection
    )

    recharges = pd.read_sql_query(
        "SELECT * FROM recharges", connection
    )

    connection.close()

    priority = pd.read_csv(PRIORITY_FILE)
    segments = pd.read_csv(SEGMENTS_FILE)

    churn_model = joblib.load(CHURN_MODEL_FILE)
    spend_model = joblib.load(SPEND_MODEL_FILE)

    return (
        subscribers,
        recharges,
        priority,
        segments,
        churn_model,
        spend_model
    )


# ==================================================
# 4. CREATE MODEL FEATURES
# ==================================================

def create_model_features(subscribers, recharges):

    data = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    six_month_recharges = recharges[
        (recharges["recharge_date"] >= SIX_MONTH_START) &
        (recharges["recharge_date"] <= SNAPSHOT_DATE)
    ].copy()

    success_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "success"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recharges[
            (recharges["status"] == "success") &
            (recharges["recharge_date"] <= SNAPSHOT_DATE)
        ]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    data = data.merge(
        success_counts, on="subscriber_id", how="left"
    )

    data = data.merge(
        failed_counts, on="subscriber_id", how="left"
    )

    data = data.merge(
        last_success.rename("last_success_date"),
        on="subscriber_id",
        how="left"
    )

    data["n_success_6m"] = data["n_success_6m"].fillna(0)
    data["n_failed_6m"] = data["n_failed_6m"].fillna(0)

    data["recency_days"] = (
        SNAPSHOT_DATE - data["last_success_date"]
    ).dt.days

    return data


# ==================================================
# 5. VERIFY CHURN AND SPEND PREDICTIONS
# ==================================================

def verify_predictions(
    priority,
    subscribers,
    recharges,
    churn_model,
    spend_model
):

    features = create_model_features(subscribers, recharges)

    churn_columns = list(churn_model.feature_names_in_)
    X_churn = features[churn_columns]

    features["recomputed_churn_probability"] = (
        churn_model.predict_proba(X_churn)[:, 1]
    )

    spend_columns = list(spend_model.feature_names_in_)
    X_spend = features[spend_columns]

    features["recomputed_next_recharge"] = (
        spend_model.predict(X_spend)
    )

    verified = priority.merge(
        features[
            [
                "subscriber_id",
                "recomputed_churn_probability",
                "recomputed_next_recharge"
            ]
        ],
        on="subscriber_id",
        how="left"
    )

    if verified["recomputed_churn_probability"].isna().any():
        raise ValueError("Missing churn predictions.")

    churn_difference = np.abs(
        verified["churn_probability"] -
        verified["recomputed_churn_probability"]
    ).max()

    spend_difference = np.abs(
        verified["predicted_next_recharge_inr"] -
        verified["recomputed_next_recharge"]
    ).max()

    print("\nPREDICTION VERIFICATION")
    print("-----------------------")
    print("Maximum churn probability difference:",
          round(float(churn_difference), 8))
    print("Maximum spend prediction difference:",
          round(float(spend_difference), 8))

    if churn_difference > 0.0001:
        raise ValueError("Churn predictions do not match.")

    if spend_difference > 0.01:
        raise ValueError("Spend predictions do not match.")

    print("Churn predictions verified successfully.")
    print("Spend predictions verified successfully.")

    return verified, features


# ==================================================
# 6. CREATE CHROMA POLICY DATABASE
# ==================================================

def create_policy_database():

    client = chromadb.Client()

    collection = client.create_collection(
        name="retention_copilot_policy",
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    for policy_file in policy_files:

        text = policy_file.read_text(encoding="utf-8")

        start = 0
        chunk_size = 400
        overlap = 60

        while start < len(text):

            chunk = text[start:start + chunk_size].strip()

            if chunk:
                documents.append(chunk)

                metadatas.append({
                    "source": policy_file.name
                })

                ids.append(
                    f"{policy_file.stem}_{len(documents)}"
                )

            start += chunk_size - overlap

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("\nPOLICY DATABASE")
    print("---------------")
    print("Policy documents:", len(policy_files))
    print("Total chunks:", len(documents))
    print("Chroma records:", collection.count())

    return client, collection


# ==================================================
# 7. RETRIEVE RETENTION POLICY
# ==================================================

def retrieve_retention_policy(collection):

    question = """
    Tata Play retention offers and customer retention rules:
    automatic payment setup, failed recharge grace period,
    loyalty discount of 15 percent on the next three recharges,
    free add-on pack for 2 months, and eligibility.
    """

    results = collection.query(
        query_texts=[question],
        n_results=min(TOP_K, collection.count())
    )

    retrieved = []

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):

        retrieved.append({
            "text": document,
            "source": metadata["source"]
        })

    return retrieved


# ==================================================
# 8. DETERMINE RETENTION ACTION
# ==================================================

def determine_action(
    risk_band,
    tenure,
    failed_recharge_count
):

    # Exact action wording expected by mock_llm.py

    if risk_band == "High" and failed_recharge_count >= 3:

        return (
            "Offer an auto-renew setup call and a "
            "7 day grace extension."
        )

    elif risk_band == "High" and tenure >= 12:

        return (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    elif risk_band == "High":

        return "Offer a free add-on pack for 2 months."

    else:

        return (
            "No retention offer applies; keep monitoring "
            "the account."
        )


def determine_risk_band(probability):

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# ==================================================
# 9. HANDLE LLM RESPONSE
# ==================================================

def response_to_text(response):

    if isinstance(response, str):
        return response.strip()

    if isinstance(response, dict):

        if "choices" in response:
            return response["choices"][0]["message"]["content"].strip()

        if "content" in response:
            return str(response["content"]).strip()

    return str(response).strip()


def extract_json(response):

    response = response_to_text(response)

    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response.strip(),
        flags=re.IGNORECASE
    )

    match = re.search(r"\{.*\}", response, flags=re.DOTALL)

    if not match:
        raise ValueError("LLM did not return a JSON object.")

    return json.loads(match.group(0))


# ==================================================
# 10. GENERATE AND VALIDATE RETENTION BRIEF
# ==================================================

def generate_retention_brief(
    subscriber_id,
    risk_probability,
    risk_band,
    tenure,
    failed_recharge_count,
    segment_name,
    revenue_at_risk,
    predicted_recharge,
    retrieved
):

    expected_action = determine_action(
        risk_band,
        tenure,
        failed_recharge_count
    )

    # Important: the mock expects policy sources in [filename] format.
    policy_context = "\n\n".join(
        [
            f"[{item['source']}]\n{item['text']}"
            for item in retrieved
        ]
    )

    system_prompt = """
RETENTION BRIEF

You are a Tata Play customer retention assistant.

Generate one personalized retention brief.

Use ONLY the supplied policy context for policy information.

Follow these rules:
1. High risk and 3 or more failed recharges:
   Offer an auto-renew setup call and a 7 day grace extension.
2. High risk and tenure of at least 12 months:
   Offer a loyalty discount of 15 percent on the next three recharges.
3. Other High risk subscribers:
   Offer a free add-on pack for 2 months.
4. Medium or Low risk:
   No retention offer applies; keep monitoring the account.

Return ONLY valid JSON with these four fields:
subscriber_id, risk_band, recommended_action, policy_source.

Do not include Markdown or additional explanations.
"""

    # IMPORTANT:
    # These four lowercase field names and their format are required
    # by the supplied mock_llm.py. Do not change their spelling.

    user_prompt = f"""subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {int(tenure)}
failed_recharges_6m: {int(failed_recharge_count)}
churn_probability: {risk_probability:.6f}
customer_segment: {segment_name}
revenue_at_risk_inr: {revenue_at_risk:.2f}
predicted_next_recharge_inr: {predicted_recharge:.2f}
POLICY CONTEXT:
{policy_context}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    valid_sources = {
        item["source"] for item in retrieved
    }

    last_error = None

    for attempt in range(2):

        try:

            response = call_llm(
                messages,
                temp=0,
                max_tokens=300
            )

            result = extract_json(response)

            brief = RetentionBrief(**result)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID mismatch.")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band mismatch.")

            if brief.recommended_action != expected_action:
                raise ValueError("Recommended action mismatch.")

            if brief.policy_source not in valid_sources:
                raise ValueError("Policy source was not retrieved.")

            return brief

        except (
            ValueError,
            TypeError,
            KeyError,
            ValidationError,
            json.JSONDecodeError
        ) as error:

            last_error = error

            messages.append({
                "role": "assistant",
                "content": response_to_text(
                    locals().get("response", "")
                )
            })

            messages.append({
                "role": "user",
                "content": (
                    f"VALIDATION ERROR: {error}. "
                    "Return corrected JSON with the exact required fields."
                )
            })

    # Deterministic fallback if the LLM response is invalid.

    print(
        f"Warning: deterministic fallback for {subscriber_id}: "
        f"{last_error}"
    )

    preferred_source = (
        "retention_offers_policy.txt"
        if "retention_offers_policy.txt" in valid_sources
        else sorted(valid_sources)[0]
    )

    return RetentionBrief(
        subscriber_id=subscriber_id,
        risk_band=risk_band,
        recommended_action=expected_action,
        policy_source=preferred_source
    )


# ==================================================
# 11. BUILD BRIEFS FOR PRIORITY SUBSCRIBERS
# ==================================================

def build_all_briefs(
    verified,
    subscribers,
    features,
    collection
):

    # Use failed recharges from the six-month feature window.
    six_month_failed = (
        features.set_index("subscriber_id")["n_failed_6m"]
        .to_dict()
    )

    subscriber_details = subscribers.set_index("subscriber_id")

    retrieved = retrieve_retention_policy(collection)

    print("\nRETRIEVED POLICY SOURCES")
    print("------------------------")

    for item in retrieved:
        print(item["source"])

    briefs = []

    for _, row in verified.iterrows():

        subscriber_id = row["subscriber_id"]

        customer = subscriber_details.loc[subscriber_id]

        probability = float(
            row["recomputed_churn_probability"]
        )

        tenure = int(customer["tenure_months"])

        failed_count = int(
            six_month_failed.get(subscriber_id, 0)
        )

        risk_band = determine_risk_band(probability)

        brief = generate_retention_brief(
            subscriber_id=subscriber_id,
            risk_probability=probability,
            risk_band=risk_band,
            tenure=tenure,
            failed_recharge_count=failed_count,
            segment_name=str(row["segment_name"]),
            revenue_at_risk=float(row["revenue_at_risk_inr"]),
            predicted_recharge=float(
                row["recomputed_next_recharge"]
            ),
            retrieved=retrieved
        )

        briefs.append(brief)

        print(
            f"Completed: {subscriber_id} | "
            f"{brief.risk_band} | "
            f"{brief.recommended_action}"
        )

    return briefs


# ==================================================
# 12. SAVE OUTPUT AND PRINT SUMMARY
# ==================================================

def save_and_report(briefs):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for brief in briefs:

            if hasattr(brief, "model_dump_json"):
                line = brief.model_dump_json()
            else:
                line = brief.json()

            file.write(line + "\n")

    print("\n======================================")
    print("RETENTION COPILOT SUMMARY")
    print("======================================")

    print("Total priority subscribers:", len(briefs))

    risk_counts = {}

    for brief in briefs:
        risk_counts[brief.risk_band] = (
            risk_counts.get(brief.risk_band, 0) + 1
        )

    print("\nRisk distribution:")

    for risk, count in sorted(risk_counts.items()):
        print(f"{risk}: {count}")

    action_counts = {}

    for brief in briefs:
        action = brief.recommended_action
        action_counts[action] = action_counts.get(action, 0) + 1

    print("\nRecommended actions:")

    for action, count in action_counts.items():
        print(f"{action}: {count}")

    source_counts = {}

    for brief in briefs:
        source = brief.policy_source
        source_counts[source] = source_counts.get(source, 0) + 1

    print("\nPolicy sources:")

    for source, count in source_counts.items():
        print(f"{source}: {count}")

    print("\nSaved output:")
    print(OUTPUT_FILE.relative_to(ROOT))


# ==================================================
# 13. MAIN
# ==================================================

def main():

    print("\n======================================")
    print("TATA PLAY RETENTION COPILOT")
    print("======================================")

    (
        subscribers,
        recharges,
        priority,
        segments,
        churn_model,
        spend_model
    ) = load_project_data()

    print("\nLoaded subscribers:", len(subscribers))
    print("Loaded priority subscribers:", len(priority))
    print("Loaded segments:", len(segments))

    if len(priority) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority)}."
        )

    verified, features = verify_predictions(
        priority,
        subscribers,
        recharges,
        churn_model,
        spend_model
    )

    client, collection = create_policy_database()

    briefs = build_all_briefs(
        verified,
        subscribers,
        features,
        collection
    )

    if len(briefs) != len(priority):
        raise ValueError("Not all priority subscribers received a brief.")

    save_and_report(briefs)

    print("\n======================================")
    print("RETENTION COPILOT COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
