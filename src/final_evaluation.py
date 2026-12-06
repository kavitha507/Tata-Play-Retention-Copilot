"""Evaluate tuned churn models and persist the validation-selected pipeline."""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor

df = pd.read_csv("outputs/churn_features.csv")

subscriber_ids = df["subscriber_id"]

X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20,
    stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25,
    stratify=y_dev, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(
        C=100, max_iter=1000
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        max_features=5,
        random_state=42
    )
}

threshold_results = pd.read_csv(
    "outputs/threshold_results.csv"
)

best_thresholds = (
    threshold_results
    .sort_values(["total_cost", "threshold"])
    .drop_duplicates("model")
    .set_index("model")
)

selected_name = best_thresholds["total_cost"].idxmin()

print("SELECTED USING VALIDATION COST:", selected_name)

no_action_cost = int(y_test.sum() * 1200)
offer_all_cost = int((y_test == 0).sum() * 300)

results = []
trained_models = {}
probabilities_by_model = {}

for name, estimator in models.items():

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    threshold = float(
        best_thresholds.loc[name, "threshold"]
    )

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    cost = int(fn * 1200 + fp * 300)

    result = {
        "model": name,
        "threshold": threshold,
        "validation_cost": int(
            best_thresholds.loc[name, "total_cost"]
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "test_cost": cost
    }

    results.append(result)
    trained_models[name] = pipeline
    probabilities_by_model[name] = probabilities

    print("\n", name)
    print("-" * 45)

    for key, value in result.items():
        print(key, ":", value)

results_df = pd.DataFrame(results)

selected = results_df[
    results_df["model"] == selected_name
].iloc[0]

print("\nBUSINESS BASELINES")
print("No action cost:", no_action_cost)
print("Offer everyone cost:", offer_all_cost)

print("\nSELECTED MODEL")
print(selected_name)
print("Threshold:", selected["threshold"])
print("Test cost:", selected["test_cost"])
print("Savings:", no_action_cost - selected["test_cost"])

print("\nACCEPTANCE CHECKS")

assert selected["test_cost"] <= 0.60 * no_action_cost
assert selected["recall"] >= 0.55
assert selected["f1"] >= 0.50

print("Cost requirement: PASSED")
print("Recall requirement: PASSED")
print("F1 requirement: PASSED")

os.makedirs("outputs", exist_ok=True)

final_model = trained_models[selected_name]
test_probabilities = probabilities_by_model[selected_name]

joblib.dump(
    final_model,
    "outputs/churn_model.joblib"
)

reloaded_model = joblib.load(
    "outputs/churn_model.joblib"
)

reloaded_probabilities = (
    reloaded_model.predict_proba(X_test)[:, 1]
)

assert np.array_equal(
    test_probabilities,
    reloaded_probabilities
)

print("Reloaded predictions: IDENTICAL")

test_scores = pd.DataFrame({
    "subscriber_id": subscriber_ids.loc[X_test.index].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    "outputs/test_scores.csv", index=False
)

results_df.to_csv(
    "outputs/final_test_evaluation.csv", index=False
)

print("\nTest rows:", len(test_scores))
print("FINAL TEST EVALUATION COMPLETED.")
