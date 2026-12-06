
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

from sklearn.pipeline import Pipeline
from preprocessing import create_preprocessor


# Load data
df = pd.read_csv("outputs/churn_features.csv")

X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y = df["churned"].astype(int)

# Same train-validation-test split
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

print("DECISION TREE DEPTH COMPARISON")
print("-" * 55)

# Test tree depths from 1 to 10
for depth in range(1, 11):

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_pred)
    val_accuracy = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    print(
        f"Depth: {depth:2d} | "
        f"Train Accuracy: {train_accuracy:.3f} | "
        f"Validation Accuracy: {val_accuracy:.3f} | "
        f"Validation F1: {val_f1:.3f}"
    )

print("\nTEST DATA WAS NOT USED.")
