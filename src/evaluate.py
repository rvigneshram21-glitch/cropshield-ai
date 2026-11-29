import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import REPORT_DIR



def format_classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes comprehensive evaluation metrics."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Macro_Precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Weighted_Precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Macro_Recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "Weighted_Recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Weighted_F1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    classes: List[str],
    filename: str = "confusion_matrix.png",
    title: str = "CropShield AI — Condition Confusion Matrix",
) -> Path:
    """Generates and saves a publication-ready confusion matrix heatmap."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
    )
    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Predicted Condition", fontsize=12)
    plt.ylabel("Actual Condition", fontsize=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_path = REPORT_DIR / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {out_path}")
    return out_path


def plot_feature_importance(
    pipeline: Any,
    feature_names: List[str],
    filename: str = "feature_importance.png",
) -> Optional[Path]:
    """Extracts and plots feature importances if available on the model."""
    classifier = pipeline.named_steps.get("classifier")
    importances = None

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = np.mean(np.abs(classifier.coef_), axis=0)

    if importances is None:
        return None

    # Handle dimension match
    if len(importances) != len(feature_names):
        labels = [f"Feature_{i}" for i in range(len(importances))]
    else:
        labels = feature_names

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df_imp = pd.DataFrame({"Feature": labels, "Importance": importances})
    df_imp = df_imp.sort_values(by="Importance", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(df_imp["Feature"], df_imp["Importance"], color="#2b5c8f")
    plt.title("CropShield AI — 6-Feature Importance Profile", fontsize=13, fontweight="bold")
    plt.xlabel("Relative Importance", fontsize=11)
    plt.tight_layout()

    out_path = REPORT_DIR / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved feature importance plot to: {out_path}")
    return out_path


def calibrate_and_evaluate_model(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Any, Dict[str, Any]]:
    """Calibrates model output probabilities using CalibratedClassifierCV (sigmoid/isotonic)

    to ensure confidence scores are mathematically reliable, avoiding overconfident 99.99% claims.
    """
    print("\nCalibrating model probabilities with 3-fold cross-validation...")

    # We use sigmoid (Platt scaling) or isotonic calibration
    calibrated = CalibratedClassifierCV(
        estimator=pipeline,
        method="sigmoid",
        cv=3,
    )
    calibrated.fit(X_train, y_train)

    y_test_pred = calibrated.predict(X_test)
    probs = calibrated.predict_proba(X_test)
    max_probs = np.max(probs, axis=1)

    classes = list(calibrated.classes_)
    metrics = format_classification_metrics(y_test, y_test_pred)

    mean_conf = float(np.mean(max_probs) * 100)
    median_conf = float(np.median(max_probs) * 100)
    min_conf = float(np.min(max_probs) * 100)

    print(f"Calibrated Confidence Distribution -> Mean: {mean_conf:.1f}%, Median: {median_conf:.1f}%, Min: {min_conf:.1f}%")

    calibration_info = {
        "method": "sigmoid_platt_scaling",
        "mean_confidence": mean_conf,
        "median_confidence": median_conf,
        "min_confidence": min_conf,
        "classes": classes,
        "test_metrics": metrics,
    }

    return calibrated, calibration_info


if __name__ == "__main__":
    print("CropShield AI — Testing Evaluation Module...")
    y_true_mock = pd.Series(["Normal", "Water_Stress", "Heat_Stress", "Saturated"] * 10)
    y_pred_mock = np.array(["Normal", "Water_Stress", "Heat_Stress", "Saturated"] * 10)
    mock_metrics = format_classification_metrics(y_true_mock, y_pred_mock)
    print("Computed Classification Metrics:")
    for k, v in mock_metrics.items():
        print(f"  {k}: {v:.4f}")
    print("CropShield AI Evaluation Module verified successfully.")
