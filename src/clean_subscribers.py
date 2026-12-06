
from pathlib import Path
import pandas as pd

# Step 1: Read the original subscriber dataset
input_file = Path("data/raw/subscribers.csv")
output_folder = Path("data/clean")
output_folder.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_file)

print("Original rows:", len(df))

# Step 2: Remove exact duplicate rows
df = df.drop_duplicates().copy()

print("Rows after removing duplicates:", len(df))

# Step 3: Standardize city names
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

df["city"] = (
    df["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Step 4: Standardize auto-renew values
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["auto_renew"] = (
    df["auto_renew"]
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# Step 5: Convert invalid ages into missing values
df["age"] = pd.to_numeric(df["age"], errors="coerce")

invalid_age = (df["age"] < 10) | (df["age"] > 100)
df.loc[invalid_age, "age"] = pd.NA

# Step 6: Save the cleaned subscriber dataset
output_file = output_folder / "subscribers.csv"
df.to_csv(output_file, index=False)

# Step 7: Display cleaning results
print("\nCLEANING COMPLETED")
print("Final rows:", len(df))
print("Unique subscribers:", df["subscriber_id"].nunique())

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nCity counts:")
print(df["city"].value_counts().sort_index())

print("\nAuto-renew counts:")
print(df["auto_renew"].value_counts())

print("\nChurned subscribers:", df["churned"].sum())
print("Saved to:", output_file)
