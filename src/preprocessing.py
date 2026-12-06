
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


# Numerical features
NUMERIC_FEATURES = [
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

# Categorical features
CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


def create_preprocessor():

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


if __name__ == "__main__":

    # Load feature dataset
    df = pd.read_csv("outputs/churn_features.csv")

    # Remove target and leakage columns
    X = df.drop(columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ])

    y = df["churned"].astype(int)

    # Recreate the same train/validation/test split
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

    # Create preprocessing pipeline
    preprocessor = create_preprocessor()

    # Fit ONLY on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation and test data
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    # Display results
    print("PREPROCESSING COMPLETED")

    print("\nOriginal training shape:", X_train.shape)
    print("Processed training shape:", X_train_processed.shape)

    print("Processed validation shape:", X_val_processed.shape)
    print("Processed test shape:", X_test_processed.shape)

    print("\nNumerical features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    # Check median age learned from training data
    numeric_imputer = (
        preprocessor.named_transformers_["num"]
        .named_steps["imputer"]
    )

    age_index = NUMERIC_FEATURES.index("age")

    print("\nTraining median age:", numeric_imputer.statistics_[age_index])

    # Check scaling mean for tenure
    scaler = (
        preprocessor.named_transformers_["num"]
        .named_steps["scaler"]
    )

    tenure_index = NUMERIC_FEATURES.index("tenure_months")

    print("Training mean tenure:", scaler.mean_[tenure_index])

    print("\nAll preprocessing fitted using training data only.")

    # Compare training and full-data statistics
    print("\nFull dataset mean tenure:",
          df["tenure_months"].mean())

    # Confirm that preprocessing removes missing values
    import numpy as np

    for name, matrix in [
        ("Training", X_train_processed),
        ("Validation", X_val_processed),
        ("Test", X_test_processed)
    ]:
        values = (
            matrix.toarray()
            if hasattr(matrix, "toarray")
            else matrix
        )

        missing = int(np.isnan(values).sum())

        print(f"{name} missing values after preprocessing: {missing}")

        assert missing == 0

    # Majority-class validation baseline
    baseline_accuracy = (y_val == 0).mean()

    print("\nMajority-class baseline accuracy:",
          round(baseline_accuracy, 4))

    print("Majority-class baseline F1: 0.0")

    print("\nPREPROCESSING CHECKS PASSED.")
