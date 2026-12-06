
import pandas as pd

from sklearn.model_selection import train_test_split

# Step 1: Load feature dataset
df = pd.read_csv("outputs/churn_features.csv")

# Step 2: Separate input features and target
X = df.drop(
    columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]
)

y = df["churned"].astype(int)

# Step 3: First split
# 80% development data and 20% test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Step 4: Split development data
# 75% training and 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

# Step 5: Display split information
print("DATA SPLITTING COMPLETED")

print("\nDataset sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nChurned subscribers:")
print("Training:", y_train.sum())
print("Validation:", y_val.sum())
print("Testing:", y_test.sum())

print("\nNon-churned subscribers:")
print("Training:", (y_train == 0).sum())
print("Validation:", (y_val == 0).sum())
print("Testing:", (y_test == 0).sum())

print("\nInput feature count:", X_train.shape[1])

print("\nLeakage columns excluded:")
print("closure_request_logged")
print("next_cycle_recharge_inr")
