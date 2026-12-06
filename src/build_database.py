
from pathlib import Path
import shutil
import sqlite3
import pandas as pd

# Project paths
data_folder = Path("data")
clean_folder = data_folder / "clean"
clean_folder.mkdir(parents=True, exist_ok=True)

# Step 1: Copy plans.csv unchanged
source_plans = data_folder / "raw" / "plans.csv"
clean_plans = clean_folder / "plans.csv"

shutil.copy2(source_plans, clean_plans)

print("Plans copied unchanged.")

# Step 2: Read cleaned CSV files
subscribers = pd.read_csv(clean_folder / "subscribers.csv")
recharges = pd.read_csv(clean_folder / "recharges.csv")
plans = pd.read_csv(clean_plans)

# Step 3: Create SQLite database
database_path = data_folder / "tataplay.db"

connection = sqlite3.connect(database_path)

# Step 4: Store datasets as database tables
subscribers.to_sql(
    "subscribers", connection, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", connection, if_exists="replace", index=False
)

plans.to_sql(
    "plans", connection, if_exists="replace", index=False
)

# Step 5: Verify database tables
cursor = connection.cursor()

cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
)

print("\nDATABASE TABLES:")
for table in cursor.fetchall():
    print(table[0])

print("\nTABLE ROW COUNTS:")

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(table, ":", cursor.fetchone()[0])

connection.close()

print("\nDatabase created successfully:", database_path)
