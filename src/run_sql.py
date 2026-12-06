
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

# Independent pandas verification of SQL Q1

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

successful = recharges[
    recharges["status"] == "success"
].copy()

merged = successful.merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id"
).merge(
    plans[["plan_id", "plan_name"]],
    on="plan_id"
)

pandas_q1 = merged.groupby(
    "plan_name", as_index=False
).agg(
    total_revenue_inr=("amount_inr", "sum"),
    average_recharge_inr=("amount_inr", "mean"),
    distinct_subscribers=("subscriber_id", "nunique")
)

pandas_q1["average_recharge_inr"] = (
    pandas_q1["average_recharge_inr"].round(2)
)

pandas_q1 = pandas_q1.sort_values(
    "plan_name"
).reset_index(drop=True)

sql_q1 = q1.sort_values(
    "plan_name"
).reset_index(drop=True)

pd.testing.assert_frame_equal(
    sql_q1,
    pandas_q1,
    check_dtype=False
)

print("\nSQL VS PANDAS VERIFICATION")
print(pandas_q1.to_string(index=False))
print("SQL and pandas results match: PASSED")

# Compare ranking functions

ranking_counts = pd.DataFrame({
    "RANK": q3[q3["revenue_rank"] == 1]
        .groupby("city").size(),

    "DENSE_RANK": q3[q3["dense_revenue_rank"] == 1]
        .groupby("city").size(),

    "ROW_NUMBER": q3[q3["row_num"] == 1]
        .groupby("city").size()
})

print("\nRANKING FUNCTION COMPARISON")
print(ranking_counts.to_string())

assert (ranking_counts["ROW_NUMBER"] == 1).all()

assert (
    ranking_counts["RANK"] ==
    ranking_counts["DENSE_RANK"]
).all()

print("\nRanking verification: PASSED")

# Save SQL results

Path("outputs").mkdir(exist_ok=True)

q1.to_csv("outputs/sql_q1_revenue.csv", index=False)
q2.to_csv("outputs/sql_q2_no_success.csv", index=False)
q3.to_csv("outputs/sql_q3_rankings.csv", index=False)
q4.to_csv("outputs/sql_q4_running_total.csv", index=False)

ranking_counts.to_csv("outputs/sql_ranking_counts.csv")

print("\nALL SQL VERIFICATION CHECKS PASSED.")
