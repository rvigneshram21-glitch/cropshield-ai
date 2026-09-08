"""Evaluation utilities for model performance, confusion matrices, and feature importance."""

from pathlib import Path
from typing import List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import REPORT_DIR


def plot_confusion_matrix(
    y_true,
    y_pred,
    classes: List[str],
    title: str = "Condition Classification — Confusion Matrix",
    save_filename: str = "confusion_matrix_condition.png",
) -> Path:
    """Plots and saves a formatted confusion matrix."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = REPORT_DIR / save_filename

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
    )
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Predicted Condition", fontsize=12)
    plt.ylabel("Actual Condition", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Confusion matrix saved to: {save_path}")
    return save_path


def format_classification_metrics(y_true, y_pred, classes: Optional[List[str]] = None) -> str:
    """Returns a formatted per-class and overall classification metrics report."""
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    lines = []
    lines.append(f"{'Class':<26} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    lines.append("-" * 70)

    for label in (classes or report_dict.keys()):
        if label in report_dict and isinstance(report_dict[label], dict):
            p = report_dict[label]["precision"] * 100
            r = report_dict[label]["recall"] * 100
            f1 = report_dict[label]["f1-score"] * 100
            s = int(report_dict[label]["support"])
            lines.append(f"{label:<26} {p:>9.2f}% {r:>9.2f}% {f1:>9.2f}% {s:>10}")

    lines.append("-" * 70)
    acc = accuracy_score(y_true, y_pred) * 100
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100

    lines.append(f"{'Accuracy':<26} {acc:>31.2f}%")
    lines.append(f"{'Balanced Accuracy':<26} {bal_acc:>31.2f}%")
    lines.append(f"{'Macro F1':<26} {macro_f1:>31.2f}%")
    lines.append(f"{'Weighted F1':<26} {weighted_f1:>31.2f}%")

    return "\n".join(lines)


def plot_feature_importance(
    model_pipeline,
    feature_names: List[str],
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    title: str = "Feature Importance (Restricted Physical Sensor Set)",
    save_filename: str = "feature_importance.png",
) -> Optional[Path]:
    """Extracts and visualizes feature importances from a trained pipeline.

    Supports tree-based feature_importances_, linear model coefficients,
    and model-agnostic permutation_importance (ideal for HistGradientBoosting).

    IMPORTANT: Correlation / model importance does not prove direct agricultural causality.
    """
    from sklearn.inspection import permutation_importance

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = REPORT_DIR / save_filename

    classifier = model_pipeline.named_steps.get("classifier", model_pipeline)
    preprocessor = model_pipeline.named_steps.get("preprocessor", None)

    importances = None
    names_to_plot = feature_names

    # If permutation evaluation is possible on raw features, prefer it for non-tree models
    if X_val is not None and y_val is not None:
        try:
            print("Calculating permutation importance on validation/test set...")
            perm_result = permutation_importance(
                model_pipeline,
                X_val,
                y_val,
                n_repeats=5,
                random_state=42,
                n_jobs=-1,
            )
            importances = perm_result.importances_mean
            names_to_plot = list(X_val.columns)
        except Exception as e:
            print(f"Permutation importance fallback: {e}")

    if importances is None:
        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
        elif hasattr(classifier, "coef_"):
            importances = np.mean(np.abs(classifier.coef_), axis=0)

        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            try:
                names_to_plot = list(preprocessor.get_feature_names_out())
            except Exception:
                pass

    if importances is None or len(importances) != len(names_to_plot):
        print("Could not compute valid feature importances for this model configuration.")
        return None

    df_imp = pd.DataFrame({
        "Feature": names_to_plot,
        "Importance": importances,
    }).sort_values(by="Importance", ascending=False)

    print("\nTOP 10 MOST IMPORTANT AGRICULTURAL FEATURES:")
    print("-" * 50)
    for idx, (_, row) in enumerate(df_imp.head(10).iterrows(), 1):
        print(f"{idx:>2}. {row['Feature']:<28} : {row['Importance']:.4f}")
    print("-" * 50)
    print("NOTE: Feature importance reflects model correlation, not definitive agricultural causation.")

    # Plot top 10 features in ascending order for horizontal bar chart
    df_plot = df_imp.head(10).sort_values(by="Importance", ascending=True)

    plt.figure(figsize=(10, 6))
    plt.barh(df_plot["Feature"], df_plot["Importance"], color="#166534")
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Importance Score (Permutation / Impurity Drop)", fontsize=12)
    plt.ylabel("Agricultural Feature", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Feature importance plot saved to: {save_path}")
    return save_path


