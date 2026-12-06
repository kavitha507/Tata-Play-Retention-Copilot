"""Audit the raw subscriber and recharge datasets."""

import pandas as pd
from pathlib import Path

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

Path("outputs").mkdir(exist_ok=True)

for name, df in [
    ("subscribers", subscribers),
    ("recharges", recharges)
]:
    audit = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percent": (
            df.isna().mean() * 100
        ).round(4).values
    })

    print(f"\nRAW {name.upper()} AUDIT")
    print("Shape:", df.shape)
    print(audit.to_string(index=False))

    audit.to_csv(
        f"outputs/raw_{name}_audit.csv",
        index=False
    )

print("\nSUBSCRIBER QUALITY CHECKS")

print("Total rows:", len(subscribers))
print("Exact duplicates:", subscribers.duplicated().sum())
print("Distinct subscriber IDs:",
      subscribers["subscriber_id"].nunique())

age = pd.to_numeric(subscribers["age"], errors="coerce")

print("Blank age:", subscribers["age"].isna().sum())
print("Invalid age:", ((age < 10) | (age > 100)).sum())

print("Blank payment mode:",
      subscribers["payment_mode"].isna().sum())

print("Raw city spellings:",
      subscribers["city"].nunique())

print("Raw auto-renew spellings:",
      subscribers["auto_renew"].nunique())

print("Blank next-cycle recharge:",
      subscribers["next_cycle_recharge_inr"].isna().sum())

print("\nRECHARGE QUALITY CHECKS")

print("Total rows:", len(recharges))
print("Exact duplicates:", recharges.duplicated().sum())
print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())

amount = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print("Non-numeric amounts:", amount.isna().sum())

print("Raw status spellings:",
      recharges["status"].nunique())

print("Orphan recharge rows:",
      (~recharges["subscriber_id"].isin(
          subscribers["subscriber_id"]
      )).sum())

print("\nRAW DATA AUDIT COMPLETED.")
