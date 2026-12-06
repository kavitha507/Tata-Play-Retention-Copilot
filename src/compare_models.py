
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor


# 1. Load dataset
df = pd.read_csv("outputs/churn_features.csv")

# 2. Separate features and target
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

# 3. Split data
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

# 4. Preprocess
preprocessor = create_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

# 5. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 6. Train and evaluate
print("MODEL COMPARISON")
print("=" * 65)

for name, model in models.items():

    model.fit(X_train_processed, y_train)

    # Training predictions
    train_pred = model.predict(X_train_processed)

    # Validation predictions
    val_pred = model.predict(X_val_processed)

    print(f"\n{name}")
    print("-" * 40)

    print(
        "Training Accuracy:",
        round(accuracy_score(y_train, train_pred), 3)
    )

    print(
        "Validation Accuracy:",
        round(accuracy_score(y_val, val_pred), 3)
    )

    print(
        "Validation Precision:",
        round(precision_score(y_val, val_pred, zero_division=0), 3)
    )

    print(
        "Validation Recall:",
        round(recall_score(y_val, val_pred, zero_division=0), 3)
    )

    print(
        "Validation F1:",
        round(f1_score(y_val, val_pred, zero_division=0), 3)
    )

print("\nTEST DATA WAS NOT USED.")
