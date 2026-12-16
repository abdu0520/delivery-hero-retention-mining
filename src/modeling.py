import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

def train_and_evaluate(data_path: str = "data/processed/delivery_hero_segmented.csv") -> None:
    df = pd.read_csv(data_path)

    numeric_features = [
        "age", "order_count", "avg_order_value", "delay_ratio",
        "promo_dependency", "days_since_last_order", "delivery_rating", "is_unrated"
    ]
    categorical_features = ["city_tier", "preferred_cuisine", "payment_method"]

    X = df[numeric_features + categorical_features]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=5, class_weight="balanced", random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    print("--- 5-Fold Cross-Validation Results (Train Set) ---")
    fitted_pipelines = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        print(
            f"{name:20s} | Acc: {scores['test_accuracy'].mean():.3f} | "
            f"Prec: {scores['test_precision'].mean():.3f} | "
            f"Rec: {scores['test_recall'].mean():.3f} | "
            f"F1: {scores['test_f1'].mean():.3f} | "
            f"ROC-AUC: {scores['test_roc_auc'].mean():.3f}"
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

    # Plot ROC Curves on Test Set
    plt.figure(figsize=(8, 6))
    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves on Hold-Out Test Set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("reports/figures/05_roc_curves.png", dpi=300)
    plt.close()

    # Best Model Evaluation + Threshold Tuning (0.40 for higher Recall)
    best_pipe = fitted_pipelines["Gradient Boosting"]
    y_probs = best_pipe.predict_proba(X_test)[:, 1]
    custom_threshold = 0.40
    y_pred_tuned = (y_probs >= custom_threshold).astype(int)

    print(f"\n--- Gradient Boosting Hold-Out Test Report (Threshold = {custom_threshold}) ---")
    print(classification_report(y_test, y_pred_tuned))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_tuned)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"])
    plt.title(f"Gradient Boosting Confusion Matrix (Threshold = {custom_threshold})")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("reports/figures/06_confusion_matrix.png", dpi=300)
    plt.close()

    # SHAP Feature Importance
    X_test_transformed = best_pipe.named_steps["prep"].transform(X_test)
    feature_names = numeric_features + list(
        best_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(categorical_features)
    )
    explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
    shap_values = explainer.shap_values(X_test_transformed[:500])

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_transformed[:500], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/07_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("[Step 6 Complete] Saved ROC curve, Confusion Matrix, and SHAP summary plots.")

if __name__ == "__main__":
    train_and_evaluate()
