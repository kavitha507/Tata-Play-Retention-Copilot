
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor


# 1. Load dataset
df = pd.read_csv("outputs/churn_features.csv")

# Keep subscriber IDs separately
subscriber_ids = df["subscriber_id"]

# 2. Separate features and target
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

# 3. Recreate the same train / validation / test split
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

# Get the matching subscriber IDs for test rows
test_ids = subscriber_ids.loc[X_test.index]

# 4. Create the selected Logistic Regression pipeline
final_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", LogisticRegression(
        C=100,
        max_iter=1000
    ))
])

# 5. Train using training data only
final_model.fit(X_train, y_train)

# 6. Predict churn probabilities on test data
test_probabilities = final_model.predict_proba(X_test)[:, 1]

# Selected threshold from validation
BEST_THRESHOLD = 0.20

test_predictions = (
    test_probabilities >= BEST_THRESHOLD
).astype(int)

# 7. Evaluate test results
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_cost = (fn * 1200) + (fp * 300)

print("FINAL TEST EVALUATION")
print("=" * 50)

print("Selected model: Logistic Regression")
print("Selected threshold:", BEST_THRESHOLD)

print("\nTest Accuracy:", round(
    accuracy_score(y_test, test_predictions), 3
))

print("Test Precision:", round(
    precision_score(y_test, test_predictions), 3
))

print("Test Recall:", round(
    recall_score(y_test, test_predictions), 3
))

print("Test F1:", round(
    f1_score(y_test, test_predictions), 3
))

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

print("\nBusiness Cost Calculation:")
print("False Negatives:", fn, "x INR 1200 =", fn * 1200)
print("False Positives:", fp, "x INR 300 =", fp * 300)
print("Total Test Cost: INR", test_cost)

# 8. Compare with business baselines
no_action_cost = int(y_test.sum() * 1200)
offer_all_cost = int((y_test == 0).sum() * 300)

print("\nBusiness Baselines:")
print("No action cost: INR", no_action_cost)
print("Offer everyone cost: INR", offer_all_cost)

# 9. Save the trained model
os.makedirs("outputs", exist_ok=True)

joblib.dump(final_model, "outputs/churn_model.joblib")

# 10. Save test scores
test_scores = pd.DataFrame({
    "subscriber_id": test_ids.values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\nFILES SAVED:")
print("outputs/churn_model.joblib")
print("outputs/test_scores.csv")

print("\nTest rows:", len(test_scores))

print("\nTEST EVALUATION COMPLETED.")
