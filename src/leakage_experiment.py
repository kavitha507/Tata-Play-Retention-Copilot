"""Demonstrate the effect of future-information leakage."""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("outputs/churn_features.csv")

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

y = df["churned"].astype(int)

dev, test = train_test_split(
    df,
    test_size=0.20,
    stratify=y,
    random_state=42
)

train, val = train_test_split(
    dev,
    test_size=0.25,
    stratify=dev["churned"],
    random_state=42
)

results = []

for use_leakage in [True, False]:

    numeric = numeric_features.copy()
    categorical = categorical_features.copy()

    if use_leakage:
        numeric.append("next_cycle_recharge_inr")
        categorical.append("closure_request_logged")

    columns = numeric + categorical

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric
        ),
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]),
            categorical
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ])

    model.fit(
        train[columns],
        train["churned"]
    )

    predictions = model.predict(val[columns])

    results.append({
        "experiment": (
            "With leakage" if use_leakage
            else "Without leakage"
        ),
        "validation_accuracy": accuracy_score(
            val["churned"],
            predictions
        ),
        "validation_f1": f1_score(
            val["churned"],
            predictions
        )
    })

results_df = pd.DataFrame(results)

print("DATA LEAKAGE EXPERIMENT")
print("-----------------------")

print("Training rows:", len(train))
print("Validation rows:", len(val))
print("Held-out test rows:", len(test))

print("\nRESULTS")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "outputs/leakage_experiment.csv",
    index=False
)

print("\nTest data was not used for model evaluation.")
print("Saved: outputs/leakage_experiment.csv")
print("LEAKAGE EXPERIMENT COMPLETED.")
