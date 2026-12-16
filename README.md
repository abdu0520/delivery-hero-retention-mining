# Delivery Hero — Customer Churn Prediction & Retention Mining

## 1. Project Objective & Scope
In the hyper-competitive quick-commerce and food delivery sector, customer retention directly determines unit economics. This project applies an end-to-end data mining pipeline to identify operational and behavioral churn drivers at **Delivery Hero**, segment customers into actionable personas, and predict at-risk accounts before churn occurs.

## 2. Repository Structure
- `data/raw/` : Raw operational order logs
- `data/processed/` : Cleaned, feature-engineered & segmented datasets
- `src/generate_data.py` : Operational dataset generator
- `src/preprocessing.py` : Imputation, outlier capping & feature engineering
- `src/eda.py` : Statistical summaries & EDA visualizations
- `src/clustering.py` : K-Means customer segmentation
- `src/modeling.py` : Supervised churn modeling, ROC & SHAP analysis
- `reports/figures/` : High-resolution charts for stakeholder reporting
- `requirements.txt` : Project dependencies

## 3. How to Reproduce
1. Create and activate a virtual environment: `python3 -m venv .venv && source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the pipeline in order:
   - `python src/generate_data.py`
   - `python src/preprocessing.py`
   - `python src/eda.py`
   - `python src/clustering.py`
   - `python src/modeling.py`

## 4. Key Findings & Stakeholder Recommendations
1. **Mitigate Late-Delivery Churn Immediately:** Customers experiencing a `delay_ratio > 1.25` (actual delivery >25% longer than estimated) exhibit sharply elevated churn. **Action:** Trigger automated €3–€5 apology vouchers immediately upon late order completion.
2. **Intervene at the 18-Day Recency Cliff:** Churn probability accelerates steeply once `days_since_last_order` crosses 18 days. **Action:** Automate personalized push notifications on Day 14 tailored to the user's `preferred_cuisine`.
3. **Shift Deal Hunters to Subscriptions:** High `promo_dependency` users churn when blanket discounts expire. **Action:** Transition voucher-heavy segments toward minimum-basket free-delivery thresholds or Pandapro/Delivery Hero Pro memberships.
