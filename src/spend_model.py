
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Load dataset
df = pd.read_csv("outputs/churn_features.csv")

# 2. Keep only active subscribers
active = df[df["churned"] == 0].copy()

# 3. Select seven input features
features = [
    "tenure_months",
    "monthly_recharge_inr",
    "add_on_count",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

target = "next_cycle_recharge_inr"

X = active[features]
y = active[target]

print("SPEND PREDICTION")
print("Active subscribers:", len(active))
print("Input features:", len(features))

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# 5. Define three models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000)
}

results = []

# 6. Train and evaluate each model
for name, model in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results.append({
        "Model": name,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })

# 7. Tune Ridge and Lasso using training data only
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

tuned_models = {}

for name, estimator in [
    ("Ridge", Ridge()),
    ("Lasso", Lasso(max_iter=10000))
]:

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])

    search = GridSearchCV(
        pipeline,
        {"model__alpha": alphas},
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    tuned_models[name] = best_model

    results.append({
        "Model": name + " Tuned",
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    })

    print(
        f"\n{name} best alpha:",
        search.best_params_["model__alpha"]
    )

# 8. Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(3).to_string(index=False))

# 9. Save results and best Ridge model
results_df.to_csv(
    "outputs/spend_model_comparison.csv",
    index=False
)

joblib.dump(
    tuned_models["Ridge"],
    "outputs/spend_model.joblib"
)

print("\nSaved: outputs/spend_model_comparison.csv")
print("Saved: outputs/spend_model.joblib")
