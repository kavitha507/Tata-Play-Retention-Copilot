
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

# 1. Load the feature dataset
df = pd.read_csv("outputs/churn_features.csv")

# 2. Select three features for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# 3. Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("CUSTOMER SEGMENTATION")
print("Total subscribers:", len(df))
print("Features used:", features)
print("Standardization completed.")

# 4. Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

# 5. Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS EVALUATION RESULTS")
print(results_df.round(3).to_string(index=False))

# 6. Save results
Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/kmeans_metrics.csv",
    index=False
)

print("\nSaved: outputs/kmeans_metrics.csv")
