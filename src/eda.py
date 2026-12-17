import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(data_path: str = "data/processed/delivery_hero_clean.csv") -> None:
    df = pd.read_csv(data_path)
    os.makedirs("reports/figures", exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Summary stats
    print("--- Summary Statistics by Churn Status ---")
    print(df.groupby("churned")[["order_count", "avg_order_value", "delay_ratio", "days_since_last_order", "delivery_rating"]].mean().round(2))

    # Figure 1: Churn Class Balance and Delivery Delay Impact
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    churn_counts = df["churned"].value_counts(normalize=True) * 100
    sns.barplot(x=["Retained (0)", "Churned (1)"], y=churn_counts.values, hue=["Retained (0)", "Churned (1)"], palette=["#2b5c8f", "#d95f02"], legend=False, ax=axes[0])
    axes[0].set_title("Customer Retention vs. Churn Distribution (%)")
    axes[0].set_ylabel("Percentage of Users (%)")
    for idx, val in enumerate(churn_counts.values):
        axes[0].text(idx, val + 1, f"{val:.1f}%", ha="center", fontweight="bold")

    sns.boxplot(data=df, x="churned", y="delay_ratio", hue="churned", palette=["#2b5c8f", "#d95f02"], legend=False, ax=axes[1])
    axes[1].set_title("Delivery Delay Ratio by Churn Status")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Retained (0)", "Churned (1)"])
    axes[1].set_ylabel("Actual / Estimated Delivery Time")

    plt.tight_layout()
    plt.savefig("reports/figures/01_churn_and_delay.png", dpi=300)
    plt.close()

    # Figure 2: Recency and Rating Effects
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.kdeplot(data=df, x="days_since_last_order", hue="churned", fill=True, palette=["#2b5c8f", "#d95f02"], ax=axes[0])
    axes[0].set_title("Recency Distribution (Days Since Last Order)")
    axes[0].set_xlabel("Days Since Last Order")

    rating_churn = df.groupby("delivery_rating")["churned"].mean() * 100
    sns.barplot(x=rating_churn.index, y=rating_churn.values, hue=rating_churn.index, palette="Reds_r", legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Delivery Rating")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Delivery Rating (1 to 5 Stars)")

    plt.tight_layout()
    plt.savefig("reports/figures/02_recency_and_ratings.png", dpi=300)
    plt.close()

    # Figure 3: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_cols = ["age", "order_count", "avg_order_value", "delay_ratio", "promo_dependency", "days_since_last_order", "delivery_rating", "churned"]
    corr = df[numeric_cols].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Spearman Correlation Matrix of Key Features")
    plt.tight_layout()
    plt.savefig("reports/figures/03_correlation_heatmap.png", dpi=300)
    plt.close()

    print("[Step 4 Complete] Saved 3 EDA figures to reports/figures/")

if __name__ == "__main__":
    run_eda()
