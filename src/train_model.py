
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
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

# 4. Preprocess data
preprocessor = create_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

# 5. Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# 6. Train model
model.fit(X_train_processed, y_train)

# 7. Predict validation data
y_pred = model.predict(X_val_processed)

# 8. Evaluate model
print("LOGISTIC REGRESSION - VALIDATION RESULTS")

print("\nAccuracy:", round(accuracy_score(y_val, y_pred), 3))
print("Precision:", round(precision_score(y_val, y_pred), 3))
print("Recall:", round(recall_score(y_val, y_pred), 3))
print("F1 Score:", round(f1_score(y_val, y_pred), 3))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

print("\nClassification Report:")
print(classification_report(y_val, y_pred))
