
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge

# Load data
df = pd.read_csv("outputs/churn_features.csv")

# Keep active subscribers
active = df[df["churned"] == 0].copy()

features = [
    "tenure_months",
    "monthly_recharge_inr",
    "support_calls_90d",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

X = active[features]
y = active["next_cycle_recharge_inr"]

# Same initial train-test split as spend_model.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge alpha=30": Ridge(alpha=30)
}

results = []

# Repeat experiment using five different 80% samples
for seed in range(5):

    X_sample = X_train.sample(frac=0.8, random_state=seed)
    y_sample = y_train.loc[X_sample.index]

    for name, estimator in models.items():

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])

        pipeline.fit(X_sample, y_sample)

        coefficient = pipeline.named_steps[
            "model"
        ].coef_[features.index("hours_watched_per_week")]

        results.append({
            "seed": seed,
            "model": name,
            "hours_coefficient": coefficient
        })

results_df = pd.DataFrame(results)

print("\nCOEFFICIENT STABILITY RESULTS")
print(results_df.round(3).to_string(index=False))

print("\nSTANDARD DEVIATION OF COEFFICIENTS")

summary = results_df.groupby("model")[
    "hours_coefficient"
].agg(["mean", "std"])

# Population standard deviation
summary["population_std"] = (
    results_df.groupby("model")["hours_coefficient"]
    .std(ddof=0)
)

print(summary.round(3).to_string())

results_df.to_csv(
    "outputs/spend_stability.csv",
    index=False
)

print("\nSaved: outputs/spend_stability.csv")

