
import sqlite3
from pathlib import Path

import pandas as pd

# Connect to the SQLite database
connection = sqlite3.connect("data/tataplay.db")

# Read all four SQL queries
sql_file = Path("sql/queries.sql")
sql_text = sql_file.read_text(encoding="utf-8")

queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

print("Total SQL queries:", len(queries))

# Execute Q1
print("\n========== Q1: REVENUE BY PLAN ==========")

q1 = pd.read_sql_query(queries[0], connection)
print(q1.to_string(index=False))

# Execute Q2
print("\n========== Q2: NEVER RECHARGED SUBSCRIBERS ==========")

q2 = pd.read_sql_query(queries[1], connection)

print("Never successfully recharged:", len(q2))
print("With zero tenure:", (q2["tenure_months"] == 0).sum())
print("\nFirst 10 records:")
print(q2.head(10).to_string(index=False))

# Execute Q3
print("\n========== Q3: CITY-WISE REVENUE RANKINGS ==========")

q3 = pd.read_sql_query(queries[2], connection)

print("\nRank 1 subscribers in each city:")
print(
    q3[q3["revenue_rank"] == 1]
    .groupby("city")
    .size()
    .to_string()
)

print("\nFirst four Kolkata records:")
print(
    q3[q3["city"] == "Kolkata"]
    .head(4)
    .to_string(index=False)
)

# Execute Q4
print("\n========== Q4: RUNNING RECHARGE TOTAL ==========")

q4 = pd.read_sql_query(queries[3], connection)
print(q4.to_string(index=False))

connection.close()

print("\nAll four SQL queries executed successfully.")
