import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def run_segmentation(data_path: str = "data/processed/delivery_hero_clean.csv") -> None:
    df = pd.read_csv(data_path)
    cluster_features = ["days_since_last_order", "order_count", "avg_order_value", "promo_dependency", "delay_ratio"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_features])

    # Evaluate k=2..6
    print("--- Silhouette Scores ---")
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels, sample_size=3000, random_state=42)
        print(f"k={k}: Silhouette Score = {score:.3f}")

    # Fit final k=4 segmentation model
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    summary = df.groupby("cluster")[cluster_features + ["churned"]].mean().round(2)
    summary["user_count"] = df["cluster"].value_counts()
    print("\n--- Customer Cluster Profiles ---")
    print(summary)

    df.to_csv("data/processed/delivery_hero_segmented.csv", index=False)

    # Plot cluster comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="cluster", y="churned", hue="cluster", palette="viridis", legend=False)
    plt.title("Churn Rate Across Customer Segments (Clusters 0–3)")
    plt.ylabel("Churn Rate")
    plt.xlabel("Cluster ID")
    plt.tight_layout()
    plt.savefig("reports/figures/04_customer_segments.png", dpi=300)
    plt.close()
    print("[Step 5 Complete] Segmented dataset and figure saved.")

if __name__ == "__main__":
    run_segmentation()
