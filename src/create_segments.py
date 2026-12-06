
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load customer features
df = pd.read_csv("outputs/churn_features.csv")

# Select clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means with K = 4
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# Calculate customer profiles
profiles = df.groupby("segment_id").agg(
    subscribers=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_viewing_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profiles["churn_rate"] = profiles["churn_rate"] * 100

print("\nCUSTOMER SEGMENT PROFILES")
print(profiles.round(2).to_string(index=False))

# Assign business names based on cluster profiles
segment_names = {
    0: "Budget / Moderate-Risk",
    1: "Loyal Standard",
    2: "Premium",
    3: "At-Risk New"
}

df["segment_name"] = df["segment_id"].map(segment_names)
profiles["segment_name"] = profiles["segment_id"].map(segment_names)

assert df["segment_name"].notna().all()
assert len(df) == 2400
assert df["subscriber_id"].is_unique

# Save subscriber-level segment assignments
df[["subscriber_id", "segment_id", "segment_name"]].to_csv(
    "outputs/segments.csv",
    index=False
)

# Save segment profiles
profiles.to_csv(
    "outputs/segment_profiles.csv",
    index=False
)

print("\nSaved: outputs/segments.csv")
print("Saved: outputs/segment_profiles.csv")

