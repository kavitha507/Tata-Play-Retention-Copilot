"""Calculate revenue at risk for the churn-model test subscribers."""

import pandas as pd
import numpy as np
import joblib

df = pd.read_csv("outputs/churn_features.csv")
scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

churn_model = joblib.load("outputs/churn_model.joblib")
spend_model = joblib.load("outputs/spend_model.joblib")

# Use exactly the 480 test subscribers from Part B
assert len(scores) == 480
assert scores["subscriber_id"].is_unique

test_df = scores.merge(
    df.drop(columns=["churned"]),
    on="subscriber_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

assert test_df["_merge"].eq("both").all()
test_df = test_df.drop(columns="_merge")

# Use the exact features expected by the saved models
churn_features = list(churn_model.feature_names_in_)
spend_features = list(spend_model.feature_names_in_)

# Verify churn probabilities
verified_probabilities = churn_model.predict_proba(
    test_df[churn_features]
)[:, 1]

assert np.allclose(
    verified_probabilities,
    test_df["churn_probability"].values,
    atol=1e-12,
    rtol=0
)

print("Churn probability verification: PASSED")

# Predict next-cycle recharge
test_df["predicted_next_recharge_inr"] = (
    spend_model.predict(test_df[spend_features])
)

# Calculate revenue at risk
test_df["revenue_at_risk_inr"] = (
    test_df["churn_probability"]
    * test_df["predicted_next_recharge_inr"]
)

# Read actual segment names
test_df = test_df.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert test_df["segment_name"].notna().all()

# Select top 15 subscribers
priority = test_df.sort_values(
    ["revenue_at_risk_inr", "subscriber_id"],
    ascending=[False, True]
).head(15)

output_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]

priority = priority[output_columns].copy()

assert len(priority) == 15

churned_count = int(priority["churned"].sum())

print("\nREVENUE AT RISK ANALYSIS")
print("Test subscribers:", len(test_df))
print("Priority subscribers:", len(priority))
print("Churned subscribers in top 15:", churned_count)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority.round(4).to_string(index=False))

print(
    "\nTotal estimated revenue at risk (INR):",
    round(priority["revenue_at_risk_inr"].sum(), 2)
)

assert churned_count >= 9, "Acceptance criterion failed"

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nAcceptance criterion: PASSED")
print("Saved: outputs/retention_priority.csv")
print("REVENUE AT RISK COMPLETED.")
