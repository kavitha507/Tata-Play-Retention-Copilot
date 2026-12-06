

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# 1. Load saved model
model = joblib.load("outputs/churn_model.joblib")

# 2. Recreate the exact test split
df = pd.read_csv("outputs/churn_features.csv")

X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# 3. Verify saved model predictions
saved_scores = pd.read_csv("outputs/test_scores.csv")

reloaded_probabilities = model.predict_proba(X_test)[:, 1]

matches = np.allclose(
    reloaded_probabilities,
    saved_scores["churn_probability"].values,
    atol=1e-12
)

print("SAVED MODEL VERIFICATION")
print("Test predictions match saved scores:", matches)

# 4. Extract feature names and coefficients
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

# Sort by coefficient
importance = importance.sort_values(
    "coefficient",
    ascending=False
)

print("\nTOP 10 POSITIVE CHURN COEFFICIENTS")
print(importance.head(10).to_string(index=False))

print("\nTOP 10 NEGATIVE CHURN COEFFICIENTS")
print(
    importance.tail(10)
    .sort_values("coefficient")
    .to_string(index=False)
)

# 5. Save coefficients
importance.to_csv(
    "outputs/logistic_coefficients.csv",
    index=False
)

print("\nSaved: outputs/logistic_coefficients.csv")
