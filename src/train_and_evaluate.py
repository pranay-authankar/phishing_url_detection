"""
Model Training, Evaluation, and Comparison Pipeline.

Trains four supervised ML classifiers on the preprocessed URL lexical features:
  1. Logistic Regression (with StandardScaler pipeline)
  2. Decision Tree Classifier
  3. Random Forest Classifier
  4. XGBoost Classifier

Evaluates all models on the held-out test set, saves comparison tables,
plots, classification reports, and persists trained models + metadata.

Run from the project root:
    python -m src.train_and_evaluate
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.feature_extraction import FEATURE_NAMES


TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODELS_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

RANDOM_STATE = 42


def load_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load preprocessed training and test sets and verify expected schema."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Processed train/test CSVs not found. Run 'python -m src.preprocess' first."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["label"].astype(int)
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df["label"].astype(int)
    return X_train, y_train, X_test, y_test


def build_models() -> dict[str, object]:
    """Create the four classifiers to train and compare."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=10,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(
    name: str,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    train_seconds: float,
) -> dict:
    """Compute test-set classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    # Probability of class 1 (Legitimate) for ROC-AUC
    y_prob_legit = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob_legit),
        "Macro_F1": f1_score(y_test, y_pred, average="macro"),
        # Phishing is label 0; tracking precision/recall/F1 specifically for catching phishing
        "Phishing_Precision": precision_score(y_test, y_pred, pos_label=0),
        "Phishing_Recall": recall_score(y_test, y_pred, pos_label=0),
        "Phishing_F1": f1_score(y_test, y_pred, pos_label=0),
        "Train_Time_Sec": train_seconds,
    }
    report_str = classification_report(
        y_test, y_pred, target_names=["Phishing (0)", "Legitimate (1)"], digits=4
    )
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob_legit)

    return {
        "metrics": metrics,
        "report": report_str,
        "confusion_matrix": cm,
        "roc": (fpr, tpr, metrics["ROC_AUC"]),
    }


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path) -> None:
    """Save a grouped bar chart comparing key metrics across all models."""
    sns.set_theme(style="whitegrid")
    metric_cols = ["Accuracy", "ROC_AUC", "Macro_F1", "Phishing_F1"]
    melted = results_df.melt(
        id_vars="Model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_title("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold")
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(title="Metric", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(output_dir / "05_model_comparison_metrics.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(eval_details: dict, output_dir: Path) -> None:
    """Save a 2x2 grid of confusion matrices for all evaluated models."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    axes_flat = axes.flatten()
    tick_labels = ["Phishing (0)", "Legitimate (1)"]

    for ax, (name, details) in zip(axes_flat, eval_details.items()):
        cm = details["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=tick_labels,
            yticklabels=tick_labels,
            ax=ax,
        )
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "06_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_roc_curves(eval_details: dict, output_dir: Path) -> None:
    """Save overlaid ROC curves for all models."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, details in eval_details.items():
        fpr, tpr, auc_val = details["roc"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.5000)")
    ax.set_title("ROC Curves Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "07_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(model_name: str, model: object, output_dir: Path) -> None:
    """Save top 15 feature importances for a tree-based model."""
    if not hasattr(model, "feature_importances_"):
        return

    importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    top_15 = importances.sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    top_15.plot(kind="barh", color="#2c7fb8", ax=ax)
    ax.set_title(
        f"Top 15 Most Important URL Features ({model_name})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "08_feature_importance.png", dpi=150)
    plt.close(fig)


def slugify_name(name: str) -> str:
    return name.lower().replace(" ", "_")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed train and test splits...")
    X_train, y_train, X_test, y_test = load_splits()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    models = build_models()
    all_metrics = []
    eval_details = {}
    report_blocks = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - t0

        details = evaluate_model(name, model, X_test, y_test, train_seconds)
        eval_details[name] = details
        all_metrics.append(details["metrics"])

        # Save each individual trained model
        model_file = MODELS_DIR / f"{slugify_name(name)}.joblib"
        joblib.dump(model, model_file)

        m = details["metrics"]
        print(
            f"  Done in {train_seconds:.2f}s | "
            f"Accuracy={m['Accuracy']:.4f} | ROC_AUC={m['ROC_AUC']:.4f} | "
            f"Phishing_F1={m['Phishing_F1']:.4f}"
        )

        report_blocks.append(f"{'=' * 65}\nMODEL: {name}\n{'=' * 65}\n{details['report']}")

    results_df = pd.DataFrame(all_metrics).sort_values(
        by=["ROC_AUC", "Phishing_F1", "Accuracy"], ascending=False
    ).reset_index(drop=True)

    comparison_csv = OUTPUT_DIR / "model_comparison.csv"
    results_df.to_csv(comparison_csv, index=False)

    reports_txt = OUTPUT_DIR / "classification_reports.txt"
    reports_txt.write_text("\n\n".join(report_blocks), encoding="utf-8")

    # Select best model
    best_model_name = results_df.loc[0, "Model"]
    best_model = models[best_model_name]
    best_model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    # Save metadata for Streamlit app and documentation
    metadata = {
        "best_model_name": best_model_name,
        "feature_names": FEATURE_NAMES,
        "label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "comparison": results_df.round(6).to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Generate visual comparison charts
    plot_model_comparison(results_df, OUTPUT_DIR)
    plot_confusion_matrices(eval_details, OUTPUT_DIR)
    plot_roc_curves(eval_details, OUTPUT_DIR)

    # Feature importance plot for best model (if tree-based) or fallback to XGBoost/RF
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model_name, best_model, OUTPUT_DIR)
    elif "XGBoost" in models:
        plot_feature_importance("XGBoost", models["XGBoost"], OUTPUT_DIR)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON SUMMARY (Sorted by ROC_AUC)")
    print("=" * 65)
    print(results_df.round(4).to_string(index=False))
    print(f"\nBest Model: {best_model_name} -> saved to {best_model_path}")


if __name__ == "__main__":
    main()
