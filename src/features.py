
from pathlib import Path
import pandas as pd


SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def build_features(subscribers, recharges):
    """
    Create churn prediction features using information
    available on or before 31 March 2026.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert recharge dates into datetime
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    # Consider only recharge records available by snapshot date
    recharges = recharges[
        recharges["recharge_date"] <= SNAPSHOT_DATE
    ].copy()

    # Last six months: 1 October 2025 to 31 March 2026
    six_month_start = SNAPSHOT_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)

    recent_recharges = recharges[
        recharges["recharge_date"] >= six_month_start
    ].copy()

    # Count successful recharges in the last six months
    successful = recent_recharges[
        recent_recharges["status"] == "success"
    ]

    success_counts = (
        successful.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges in the last six months
    failed = recent_recharges[
        recent_recharges["status"] == "failed"
    ]

    failed_counts = (
        failed.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find the latest successful recharge for each subscriber
    all_successful = recharges[
        recharges["status"] == "success"
    ]

    last_recharge = (
        all_successful.groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate days since the last successful recharge
    recency = (
        SNAPSHOT_DATE - last_recharge
    ).dt.days.rename("recency_days")

    # Combine recharge features
    recharge_features = pd.concat(
        [success_counts, failed_counts, recency],
        axis=1
    )

    # Merge recharge features with subscriber information
    features = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharge activity get zero counts
    features["n_success_6m"] = (
        features["n_success_6m"].fillna(0).astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"].fillna(0).astype(int)
    )

    # Missing recency remains missing; do not invent a date
    return features


if __name__ == "__main__":

    # Load cleaned datasets
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    # Build features
    feature_data = build_features(subscribers, recharges)

    # Create outputs folder
    Path("outputs").mkdir(exist_ok=True)

    # Save feature dataset
    output_file = Path("outputs/churn_features.csv")
    feature_data.to_csv(output_file, index=False)

    print("FEATURE ENGINEERING COMPLETED")

    print("Total subscribers:", len(feature_data))

    print("\nNew features:")
    print([
        "n_success_6m",
        "n_failed_6m",
        "recency_days"
    ])

    print("\nMissing recency values:")
    print(feature_data["recency_days"].isna().sum())

    print("\nFeature dataset shape:")
    print(feature_data.shape)

    print("\nSaved to:", output_file)
