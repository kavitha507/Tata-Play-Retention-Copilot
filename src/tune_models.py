
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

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

# 2. Create same train-validation-test split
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

# 3. Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 4. Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", LogisticRegression(max_iter=1000))
])

lr_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("TUNING LOGISTIC REGRESSION...")
lr_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION RESULTS")
print("Best parameters:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))
print("CV F1 Std:", round(lr_search.cv_results_["std_test_score"][lr_search.best_index_], 3))


# 5. Random Forest pipeline
rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTUNING RANDOM FOREST...")
rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST RESULTS")
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))
print("CV F1 Std:", round(rf_search.cv_results_["std_test_score"][rf_search.best_index_], 3))
print("Parameter combinations:", len(rf_search.cv_results_["params"]))
print("Total CV fits:", len(rf_search.cv_results_["params"]) * 5)


# 6. Save tuning results
results = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "best_parameters": str(lr_search.best_params_),
        "best_cv_f1": lr_search.best_score_
    },
    {
        "model": "Random Forest",
        "best_parameters": str(rf_search.best_params_),
        "best_cv_f1": rf_search.best_score_
    }
])

results.to_csv("outputs/grid_search_results.csv", index=False)

print("\nSaved: outputs/grid_search_results.csv")
print("\nValidation and test data were not used in GridSearchCV.")
print("Test data was not used.")

