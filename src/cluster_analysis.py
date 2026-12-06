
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

# 7. New subscriber assignment using K=4

import numpy as np

kmeans_final = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

kmeans_final.fit(X_scaled)

segment_names = {
    0: "Budget / Moderate-Risk",
    1: "Loyal Standard",
    2: "Premium",
    3: "At-Risk New"
}

new_subscriber = pd.DataFrame(
    [[4, 15, 520]],
    columns=features
)

new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distances manually

distances = np.sqrt(
    np.sum(
        (kmeans_final.cluster_centers_ - new_scaled[0]) ** 2,
        axis=1
    )
)

distance_table = pd.DataFrame({
    "segment_id": range(4),
    "segment_name": [
        segment_names[i] for i in range(4)
    ],
    "euclidean_distance": distances
})

manual_cluster = int(np.argmin(distances))

predicted_cluster = int(
    kmeans_final.predict(new_scaled)[0]
)

print("\nNEW SUBSCRIBER ASSIGNMENT")

print("\nOriginal features:")
print(new_subscriber.to_string(index=False))

print("\nStandardized features:")
print(new_scaled.round(4))

print("\nStandardized cluster centroids:")
print(kmeans_final.cluster_centers_.round(4))

print("\nDISTANCE TO EACH CENTROID")
print(distance_table.round(4).to_string(index=False))

print("\nManual nearest cluster:", manual_cluster)
print("KMeans predicted cluster:", predicted_cluster)
print("Assigned segment:", segment_names[manual_cluster])

assert manual_cluster == predicted_cluster

distance_table.to_csv(
    "outputs/new_subscriber_distances.csv",
    index=False
)

print("Manual assignment verification: PASSED")
print("NEW SUBSCRIBER ASSIGNMENT COMPLETED.")
