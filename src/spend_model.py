"""Train and evaluate next-cycle recharge prediction models."""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

df = pd.read_csv("outputs/churn_features.csv")

active = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = active[features]
y = active["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("SPEND PREDICTION")
print("Active subscribers:", len(active))
print("Input features:", len(features))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

alphas = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000)
}

results = []
trained_models = {}

for name, estimator in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])

    if name == "Linear Regression":

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

        cv_r2 = cv_scores.mean()
        best_alpha = None

        pipeline.fit(X_train, y_train)
        best_model = pipeline

    else:

        search = GridSearchCV(
            pipeline,
            {"model__alpha": alphas},
            cv=5,
            scoring="r2",
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        best_alpha = search.best_params_["model__alpha"]
        cv_r2 = search.best_score_

    predictions = best_model.predict(X_test)

    results.append({
        "Model": name,
        "Best_Alpha": best_alpha,
        "CV_R2": cv_r2,
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        )
    })

    trained_models[name] = best_model

results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(4).to_string(index=False))

# Lasso coefficient analysis
lasso_coefficients = pd.DataFrame({
    "feature": features,
    "coefficient": trained_models[
        "Lasso"
    ].named_steps["model"].coef_
})

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients.to_string(index=False))

zero_features = lasso_coefficients.loc[
    lasso_coefficients["coefficient"] == 0,
    "feature"
].tolist()

print("\nEXACT ZERO COEFFICIENTS")
print(zero_features)

# Save results and tuned Ridge pipeline
results_df.to_csv(
    "outputs/spend_model_comparison.csv",
    index=False
)

lasso_coefficients.to_csv(
    "outputs/lasso_coefficients.csv",
    index=False
)

joblib.dump(
    trained_models["Ridge"],
    "outputs/spend_model.joblib"
)

print("\nFILES SAVED")
print("outputs/spend_model_comparison.csv")
print("outputs/lasso_coefficients.csv")
print("outputs/spend_model.joblib")

print("\nSPEND MODEL COMPLETED.")
