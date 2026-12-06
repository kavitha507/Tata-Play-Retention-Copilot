
import pandas as pd
from pathlib import Path

# Load feature dataset
df = pd.read_csv("outputs/churn_features.csv")

# Select five usage-related features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "add_on_count"
]

# Calculate correlation matrix
corr_matrix = df[features].corr()

print("\nCORRELATION MATRIX")
print(corr_matrix.round(3).to_string())

# Find strongly correlated feature pairs
print("\nHIGHLY CORRELATED FEATURE PAIRS (|correlation| > 0.90)")

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        value = corr_matrix.iloc[i, j]

        if abs(value) > 0.90:
            print(
                f"{features[i]} - {features[j]}: {value:.3f}"
            )

# Save correlation matrix
Path("outputs").mkdir(exist_ok=True)

corr_matrix.to_csv("outputs/correlation_matrix.csv")

print("\nSaved: outputs/correlation_matrix.csv")
