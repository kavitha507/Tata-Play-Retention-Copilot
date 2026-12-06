
from pathlib import Path
import pandas as pd

# Step 1: Read raw recharge and cleaned subscriber datasets
recharges = pd.read_csv("data/raw/recharges.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Original recharge rows:", len(recharges))

# Step 2: Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

print("After removing duplicates:", len(recharges))

# Step 3: Remove orphan subscriber records
valid_subscriber_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

print("After removing orphan records:", len(recharges))

# Step 4: Standardize recharge status
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

# Step 5: Convert recharge amounts into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Step 6: Replace invalid amounts using monthly recharge amount
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

missing_amount = recharges["amount_inr"].isna()

recharges.loc[missing_amount, "amount_inr"] = (
    recharges.loc[missing_amount, "subscriber_id"]
    .map(monthly_amounts)
)

# Step 7: Convert recharge dates into datetime format
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Step 8: Save cleaned recharge dataset
output_folder = Path("data/clean")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "recharges.csv"

recharges.to_csv(output_file, index=False)

# Step 9: Display cleaning results
print("\nRECHARGE CLEANING COMPLETED")

print("Final recharge rows:", len(recharges))

print("\nStatus counts:")
print(recharges["status"].value_counts())

print("\nRemaining missing values:")
print(recharges.isnull().sum()[recharges.isnull().sum() > 0])

successful = recharges[recharges["status"] == "success"]

print("\nSuccessful recharge count:", len(successful))
print(
    "Successful recharge amount total:",
    successful["amount_inr"].sum()
)

print("Saved to:", output_file)
