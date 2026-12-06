"""Interpret both tuned churn models."""

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from preprocessing import create_preprocessor

# Load selected Random Forest model
model = joblib.load("outputs/churn_model.joblib")

df = pd.read_csv("outputs/churn_features.csv")

X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

# Recreate original split
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20,
    stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25,
    stratify=y_dev, random_state=42
)

# Verify saved predictions
saved_scores = pd.read_csv("outputs/test_scores.csv")

assert np.array_equal(
    df.loc[X_test.index, "subscriber_id"].values,
    saved_scores["subscriber_id"].values
)

probabilities = model.predict_proba(X_test)[:, 1]

matches = np.allclose(
    probabilities,
    saved_scores["churn_probability"].values,
    atol=1e-12,
    rtol=0
)

assert matches

print("SAVED MODEL VERIFICATION")
print("Test predictions match saved scores:", matches)

# Random Forest feature importance
rf_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

rf_values = model.named_steps[
    "model"
].feature_importances_

rf_importance = pd.DataFrame({
    "feature": rf_names,
    "importance": rf_values
}).sort_values("importance", ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(rf_importance.head(5).to_string(index=False))

rf_importance.to_csv(
    "outputs/random_forest_importance.csv",
    index=False
)

# Recreate tuned Logistic Regression
lr_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", LogisticRegression(
        C=100,
        max_iter=1000
    ))
])

lr_model.fit(X_train, y_train)

lr_names = lr_model.named_steps[
    "preprocessor"
].get_feature_names_out()

lr_values = lr_model.named_steps["model"].coef_[0]

lr_coefficients = pd.DataFrame({
    "feature": lr_names,
    "coefficient": lr_values
}).sort_values("coefficient", ascending=False)

print("\nTOP POSITIVE COEFFICIENTS (UP TO 10)")
print(lr_coefficients[lr_coefficients["coefficient"] > 0].head(10).to_string(index=False))

print("\nTOP NEGATIVE COEFFICIENTS (UP TO 10)")
print(
    lr_coefficients[lr_coefficients["coefficient"] < 0].tail(10)
    .sort_values("coefficient")
    .to_string(index=False)
)

print("\nREQUIRED BUSINESS FEATURES")

required = [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m"
]

for feature in required:
    rows = lr_coefficients[
        lr_coefficients["feature"].str.endswith(feature)
    ]
    print(rows.to_string(index=False))

lr_coefficients.to_csv(
    "outputs/logistic_coefficients.csv",
    index=False
)

print("\nFILES SAVED")
print("outputs/random_forest_importance.csv")
print("outputs/logistic_coefficients.csv")

print("\nMODEL INTERPRETATION COMPLETED.")

