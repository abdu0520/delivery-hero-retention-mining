import os
import numpy as np
import pandas as pd

def generate_dataset(n_customers: int = 10000, seed: int = 42) -> None:
    np.random.seed(seed)
    os.makedirs("data/raw", exist_ok=True)

    customer_id = [f"DH_{100000 + i}" for i in range(n_customers)]
    age = np.random.randint(18, 65, size=n_customers)
    city_tier = np.random.choice(
        ["Tier 1 (Metro)", "Tier 2", "Tier 3"], size=n_customers, p=[0.55, 0.30, 0.15]
    )
    preferred_cuisine = np.random.choice(
        ["Burgers & Fast Food", "Asian", "Pizza", "Groceries/Quick-Commerce", "Healthy/Bowls"],
        size=n_customers,
    )
    payment_method = np.random.choice(
        ["Card", "PayPal", "Apple Pay", "Cash"], size=n_customers, p=[0.45, 0.25, 0.20, 0.10]
    )

    order_count = np.random.negative_binomial(n=2, p=0.18, size=n_customers) + 1
    promo_orders = np.random.binomial(n=order_count, p=0.35)
    total_spend = np.round(order_count * np.random.uniform(14.0, 38.0, size=n_customers), 2)

    estimated_delivery_mins = np.random.randint(20, 45, size=n_customers)
    delay_factor = np.random.lognormal(mean=0.05, sigma=0.25, size=n_customers)
    actual_delivery_mins = np.round(estimated_delivery_mins * delay_factor, 1)

    days_since_last_order = np.random.exponential(scale=18, size=n_customers).astype(int)
    delivery_rating = np.random.choice(
        [1.0, 2.0, 3.0, 4.0, 5.0], size=n_customers, p=[0.06, 0.08, 0.14, 0.32, 0.40]
    )

    delay_ratio = actual_delivery_mins / estimated_delivery_mins
    churn_logit = (
        -2.2
        + 1.6 * (delay_ratio - 1.0)
        + 0.045 * days_since_last_order
        - 0.35 * (delivery_rating - 3.0)
        - 0.05 * order_count
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churned = np.random.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "age": age,
        "city_tier": city_tier,
        "preferred_cuisine": preferred_cuisine,
        "payment_method": payment_method,
        "order_count": order_count,
        "promo_orders": promo_orders,
        "total_spend": total_spend,
        "estimated_delivery_mins": estimated_delivery_mins,
        "actual_delivery_mins": actual_delivery_mins,
        "days_since_last_order": days_since_last_order,
        "delivery_rating": delivery_rating,
        "churned": churned,
    })

    # Inject ~5% missing ratings and 15 extreme outliers for preprocessing demonstration
    missing_idx = np.random.choice(df.index, size=int(0.05 * n_customers), replace=False)
    df.loc[missing_idx, "delivery_rating"] = np.nan
    outlier_idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[outlier_idx, "actual_delivery_mins"] = np.random.uniform(190, 300, size=15)

    df.to_csv("data/raw/delivery_hero_orders.csv", index=False)
    print(f"[Step 2 Complete] Saved {len(df)} rows | Churn rate: {df['churned'].mean():.2%}")

if __name__ == "__main__":
    generate_dataset()
