"""Generate grounded and validated subscriber retention briefs."""

import json
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd

from pydantic import BaseModel, ConfigDict
from features import build_features
from llm_client import call_llm
from rag_policy_assistant import (
    create_vector_database,
    retrieve_policy
)

ROOT = Path(__file__).resolve().parent.parent
DB_FILE = ROOT / "data/tataplay.db"
POLICY_DIR = ROOT / "data/policies"
OUTPUT_DIR = ROOT / "outputs"

POLICY_SOURCE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    """Required retention brief schema."""

    model_config = ConfigDict(extra="forbid")

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


@lru_cache(maxsize=1)
def load_resources():
    """Load saved models, priority data and policy collection."""

    priority = pd.read_csv(
        OUTPUT_DIR / "retention_priority.csv"
    ).set_index("subscriber_id")

    segments = pd.read_csv(
        OUTPUT_DIR / "segments.csv"
    ).set_index("subscriber_id")

    model = joblib.load(
        OUTPUT_DIR / "churn_model.joblib"
    )

    client = chromadb.Client()

    collection, documents = create_vector_database(
        client,
        "retention_copilot_policy",
        400,
        60
    )

    assert collection.count() == 13

    print("Policy chunks:", len(documents))

    return priority, segments, model, client, collection


def determine_risk_band(probability):
    """Convert churn probability into a risk band."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


def determine_action(risk_band, tenure, n_failed):
    """Determine the expected action for validation."""

    if risk_band == "High" and n_failed >= 3:
        return (
            "Offer an auto-renew setup call and a "
            "7 day grace extension."
        )

    if risk_band == "High" and tenure >= 12:
        return (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return (
        "No retention offer applies; keep monitoring "
        "the account."
    )


def read_subscriber(subscriber_id):
    """Read subscriber details and recharge history using SQL."""

    with sqlite3.connect(DB_FILE) as connection:

        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,)
        )

        facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(
                    CASE WHEN r.status = 'failed'
                    AND DATE(r.recharge_date)
                    BETWEEN '2025-10-01' AND '2026-03-31'
                    THEN 1 ELSE 0 END
                ), 0) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            connection,
            params=(subscriber_id,)
        )

    assert len(subscribers) == 1
    assert len(facts) == 1

    features = build_features(
        subscribers,
        recharges
    ).replace({None: np.nan})

    tenure = int(facts.iloc[0]["tenure_months"])
    n_failed = int(facts.iloc[0]["n_failed_6m"])

    assert n_failed == int(
        features.iloc[0]["n_failed_6m"]
    )

    return features, tenure, n_failed


def response_to_text(response):
    """Extract the assistant text from the client response."""

    if isinstance(response, str):
        return response.strip()

    if isinstance(response, dict):
        if "choices" in response:
            return response["choices"][0]["message"]["content"].strip()

        if "content" in response:
            return str(response["content"]).strip()

    return str(response).strip()


def build_brief(subscriber_id):
    """Build and validate one subscriber retention brief."""

    priority, segments, model, client, collection = load_resources()

    row = priority.loc[subscriber_id]

    features, tenure, n_failed = read_subscriber(
        subscriber_id
    )

    probability = float(row["churn_probability"])

    recomputed_probability = float(
        model.predict_proba(
            features[list(model.feature_names_in_)]
        )[0, 1]
    )

    assert round(probability, 4) == round(
        recomputed_probability, 4
    ), f"Probability mismatch: {subscriber_id}"

    risk_band = determine_risk_band(probability)

    segment = str(
        segments.loc[subscriber_id, "segment_name"]
    )

    assert segment == row["segment_name"]

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve_policy(
        collection,
        query,
        top_k=3
    )

    assert len(retrieved) == 3

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    valid_sources = {
        item["source"] for item in retrieved
    }

    assert POLICY_SOURCE in valid_sources

    system_prompt = (
        "RETENTION BRIEF. Reply with one JSON object only. "
        "Use only the supplied policy context. "
        "Return subscriber_id, risk_band, "
        "recommended_action and policy_source. "
        "Do not invent policy information."
    )

    user_prompt = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{context}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    expected_action = determine_action(
        risk_band,
        tenure,
        n_failed
    )

    last_error = None

    for attempt in range(1, 4):

        response = call_llm(
            messages,
            temperature=0,
            max_tokens=300
        )

        raw_text = response_to_text(response)

        try:

            brief = RetentionBrief.model_validate_json(
                raw_text
            )

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID mismatch")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band mismatch")

            if brief.recommended_action != expected_action:
                raise ValueError("Policy action mismatch")

            if brief.policy_source != POLICY_SOURCE:
                raise ValueError("Incorrect policy source")

            if brief.policy_source not in valid_sources:
                raise ValueError("Source was not retrieved")

            if not (POLICY_DIR / brief.policy_source).is_file():
                raise ValueError("Policy file does not exist")

            return {
                **brief.model_dump(),
                "churn_probability": probability,
                "tenure_months": tenure,
                "failed_recharges_6m": n_failed,
                "segment_name": segment,
                "predicted_next_recharge_inr": float(
                    row["predicted_next_recharge_inr"]
                ),
                "revenue_at_risk_inr": float(
                    row["revenue_at_risk_inr"]
                ),
                "retrieved_sources": sorted(valid_sources),
                "attempts": attempt
            }

        except ValueError as error:

            last_error = error

            if attempt < 3:
                messages.append({
                    "role": "assistant",
                    "content": raw_text
                })

                messages.append({
                    "role": "user",
                    "content": (
                        f"VALIDATION ERROR: {error}. "
                        "Return corrected JSON only."
                    )
                })

    raise ValueError(
        f"Manual review required for {subscriber_id}: "
        f"{last_error}"
    )


def main():
    """Generate all priority briefs and report results."""

    priority, _, _, _, _ = load_resources()

    assert len(priority) == 15
    assert priority.index.is_unique

    records = []

    print("\nRETENTION COPILOT")
    print("-----------------")

    for subscriber_id in priority.index:

        record = build_brief(subscriber_id)
        records.append(record)

        print(
            f"{subscriber_id} | "
            f"{record['risk_band']} | "
            f"{record['recommended_action']}"
        )

    assert len(records) == 15

    output_file = OUTPUT_DIR / "retention_briefs.jsonl"

    with output_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nRETENTION COPILOT SUMMARY")
    print("Valid briefs:", len(records))
    print("Probability consistency checks: PASSED")
    print("Pydantic validation: PASSED")
    print("Policy consistency checks: PASSED")

    risk_counts = Counter(
        record["risk_band"] for record in records
    )

    print("\nRISK DISTRIBUTION")

    for band in ["High", "Medium", "Low"]:
        print(f"{band}: {risk_counts[band]}")

    print("\nRECOMMENDED ACTIONS")

    for action, count in Counter(
        record["recommended_action"]
        for record in records
    ).items():
        print(f"{action}: {count}")

    print("\nPOLICY SOURCES")

    for source, count in Counter(
        record["policy_source"]
        for record in records
    ).items():
        print(f"{source}: {count}")

    print("\nSaved: outputs/retention_briefs.jsonl")
    print("RETENTION COPILOT COMPLETED.")


if __name__ == "__main__":
    main()

