
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# 1. Load required files
df = pd.read_csv("outputs/churn_features.csv")
scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

churn_model = joblib.load("outputs/churn_model.joblib")
spend_model = joblib.load("outputs/spend_model.joblib")

# 2. Recreate the original churn-model test set
_, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["churned"],
    random_state=42
)

# 3. Prepare spend-model features
spend_features = [
    "tenure_months",
    "monthly_recharge_inr",
    "add_on_count",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# 4. Predict next-cycle recharge
predicted_recharge = spend_model.predict(
    test_df[spend_features]
)

test_df = test_df.copy()
test_df["predicted_next_recharge_inr"] = predicted_recharge

# 5. Attach saved churn probabilities
test_df = test_df.merge(
    scores[["subscriber_id", "churn_probability"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# 6. Verify churn probabilities using the saved churn model
X_test = test_df.drop(
    columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr",
        "predicted_next_recharge_inr"
    ]
)

verified_probabilities = churn_model.predict_proba(X_test)[:, 1]

assert (
    (test_df["churn_probability"] - verified_probabilities)
    .abs()
    .max() < 1e-4
), "Churn probabilities do not match the saved model!"

# 7. Calculate revenue at risk
test_df["revenue_at_risk_inr"] = (
    test_df["churn_probability"]
    * test_df["predicted_next_recharge_inr"]
)

# 8. Add customer segment names
segment_names = {
    0: "Budget / Moderate-Risk",
    1: "Loyal Standard",
    2: "Premium",
    3: "At-Risk New"
}

test_df = test_df.merge(
    segments[["subscriber_id", "segment_id"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

test_df["segment_name"] = test_df["segment_id"].map(segment_names)

# 9. Select top 15 subscribers
priority = test_df.sort_values(
    "revenue_at_risk_inr",
    ascending=False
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

# 10. Save results
priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nREVENUE AT RISK ANALYSIS")
print("Test subscribers:", len(test_df))
print("Priority subscribers:", len(priority))
print(
    "Churned subscribers in top 15:",
    int(priority["churned"].sum())
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority.round(2).to_string(index=False))

print(
    "\nTotal estimated revenue at risk (top 15): INR",
    round(priority["revenue_at_risk_inr"].sum(), 2)
)

print("\nSaved: outputs/retention_priority.csv")
