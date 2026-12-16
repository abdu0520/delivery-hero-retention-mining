import os
import numpy as np
import pandas as pd

def clean_and_engineer(input_path: str = "data/raw/delivery_hero_orders.csv",
                       output_path: str = "data/processed/delivery_hero_clean.csv") -> pd.DataFrame:
    df = pd.read_csv(input_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. Track missing ratings before imputation (non-rating behavior is informative)
    df["is_unrated"] = df["delivery_rating"].isna().astype(int)
    df["delivery_rating"] = df["delivery_rating"].fillna(df["delivery_rating"].median())

    # 2. Cap extreme actual delivery time outliers at the 99th percentile
    cap_99 = df["actual_delivery_mins"].quantile(0.99)
    df["actual_delivery_mins"] = np.clip(df["actual_delivery_mins"], a_min=5, a_max=cap_99)

    # 3. Feature engineering
    df["delay_ratio"] = np.round(df["actual_delivery_mins"] / df["estimated_delivery_mins"], 3)
    df["is_late"] = (df["delay_ratio"] > 1.25).astype(int)
    df["avg_order_value"] = np.round(df["total_spend"] / df["order_count"], 2)
    df["promo_dependency"] = np.round(df["promo_orders"] / df["order_count"], 3)

    df.to_csv(output_path, index=False)
    print(f"[Step 3 Complete] Cleaned dataset saved to {output_path} | Shape: {df.shape}")
    return df

if __name__ == "__main__":
    clean_and_engineer()
