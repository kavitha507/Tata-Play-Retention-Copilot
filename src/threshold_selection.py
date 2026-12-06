
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor


# 1. Load data
df = pd.read_csv("outputs/churn_features.csv")

X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

# 2. Same data split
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

# 3. Define tuned models
models = {
    "Logistic Regression": LogisticRegression(
        C=100,
        max_iter=1000
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        max_features=5,
        random_state=42
    )
}

# 4. Business costs
FN_COST = 1200
FP_COST = 300

# Thresholds from 0.10 to 0.90
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

all_results = []

print("BUSINESS COST THRESHOLD SELECTION")
print("=" * 60)

for name, model in models.items():

    # Build pipeline
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    # Train only on training data
    pipeline.fit(X_train, y_train)

    # Get churn probabilities for validation data
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    model_results = []

    for threshold in thresholds:

        # Convert probabilities into predictions
        predictions = (probabilities >= threshold).astype(int)

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        # Calculate business cost
        total_cost = (fn * FN_COST) + (fp * FP_COST)

        model_results.append({
            "model": name,
            "threshold": round(float(threshold), 2),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "total_cost": total_cost
        })

    # Find lowest-cost threshold for this model
    model_df = pd.DataFrame(model_results)
    model_df = model_df.sort_values(
        ["total_cost", "threshold"]
    )

    best = model_df.iloc[0]

    print(f"\n{name}")
    print("-" * 40)
    print("Best threshold:", best["threshold"])
    print("Validation cost: INR", int(best["total_cost"]))
    print("Precision:", round(best["precision"], 3))
    print("Recall:", round(best["recall"], 3))
    print("F1:", round(best["f1"], 3))
    print(
        "Confusion matrix:",
        [[int(best["tn"]), int(best["fp"])],
         [int(best["fn"]), int(best["tp"])]]
    )

    all_results.extend(model_results)


# 5. Compare with simple business baselines
no_action_cost = int(y_val.sum() * FN_COST)
offer_all_cost = int((y_val == 0).sum() * FP_COST)

print("\nBUSINESS BASELINES")
print("No retention offers: INR", no_action_cost)
print("Offer everyone: INR", offer_all_cost)


# 6. Save every threshold result
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "outputs/threshold_results.csv",
    index=False
)

# 7. Select the model with the lowest validation cost
best_overall = results_df.sort_values(
    ["total_cost", "threshold"]
).iloc[0]

print("\nBEST MODEL BASED ON VALIDATION COST")
print("Model:", best_overall["model"])
print("Threshold:", best_overall["threshold"])
print("Validation cost: INR", int(best_overall["total_cost"]))

print("\nSaved: outputs/threshold_results.csv")
print("\nTEST DATA WAS NOT USED.")

