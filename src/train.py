"""Master retraining, evaluation, and serialization pipeline for CropShield AI.

Produces production artifacts, model metadata, and edge deployment benchmarks.
"""

import datetime
import json
import platform
import sys
from pathlib import Path

import joblib
import sklearn

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CONDITION_MODEL_PATH,
    CROP_TO_INDEX,
    FEATURE_COLUMNS,
    MODEL_DIR,
    MODEL_METADATA_PATH,
    MODEL_VERSION,
    UNCERTAINTY_THRESHOLD,
)
from src.data_loader import load_train_and_test_data
from src.eda import run_eda
from src.evaluate import (
    calibrate_and_evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
)
from src.model_comparison import evaluate_condition_candidates
from src.preprocessing import validate_input_features


# Ensure stdout supports UTF-8 on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    print("=" * 80)
    print("CROPSHIELD AI - 6-FEATURE RETRAINING & TINYML INTEGRATION PIPELINE")
    print("=" * 80)
    print(f"Model Version: {MODEL_VERSION}")
    print(f"Canonical Features (6): {FEATURE_COLUMNS}")

    # 1. Dataset Inspection & EDA Report
    run_eda()

    # 2. Data Loading, Train-Only Augmentation & Untouched Test Set Isolation
    X_train, X_test, y_cond_train, y_cond_test, y_pump_train, y_pump_test = load_train_and_test_data(
        force_rebuild=True
    )

    print(f"\nTraining set size: {len(X_train):,} observations")
    print(f"Untouched test set size: {len(X_test):,} observations")

    # Leakage check
    validate_input_features(X_train)
    validate_input_features(X_test)

    # 3. Model Comparison (5-Fold Stratified CV + Test Evaluation)
    df_comparison, fitted_candidates, best_model_name = evaluate_condition_candidates(
        X_train,
        y_cond_train,
        X_test,
        y_cond_test,
    )

    print("\n" + "=" * 75)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 75)
    print(df_comparison.to_string(index=False))

    # 4. Final Model Selection
    raw_best_pipeline = fitted_candidates[best_model_name]
    best_row = df_comparison[df_comparison["Model"] == best_model_name].iloc[0]

    print("\n" + "=" * 65)
    print("SELECTED PRODUCTION MODEL")
    print("=" * 65)
    print(f"Selected Classifier   : {best_model_name}")
    print(f"CV Macro F1           : {best_row['CV_Macro_F1']:.4f}")
    print(f"CV Balanced Accuracy  : {best_row['CV_Balanced_Acc']:.4f}")
    print(f"CV Minority Recall    : {best_row['CV_Minority_Recall']:.4f}")
    print(f"Test Macro F1         : {best_row['Test_Macro_F1']:.4f}")
    print(f"Inference Latency     : {best_row['Inference_Latency_ms']:.4f} ms/sample")
    print(f"Serialized Size       : {best_row['Model_Size_KB']:.1f} KB")

    # 5. Calibrate Probabilities
    calibrated_pipeline, calib_info = calibrate_and_evaluate_model(
        raw_best_pipeline,
        X_train,
        y_cond_train,
        X_test,
        y_cond_test,
    )

    # 6. Generate Confusion Matrix & Feature Importance Plots
    classes = sorted(y_cond_train.unique())
    y_test_pred = calibrated_pipeline.predict(X_test)

    cm_path = plot_confusion_matrix(
        y_cond_test,
        y_test_pred,
        classes=classes,
        filename="condition_confusion_matrix.png",
        title=f"CropShield AI — Condition Confusion Matrix ({best_model_name})",
    )

    imp_path = plot_feature_importance(
        raw_best_pipeline,
        feature_names=FEATURE_COLUMNS,
        filename="condition_feature_importance.png",
    )

    # 7. Save Production Model Artifacts
    joblib.dump(calibrated_pipeline, CONDITION_MODEL_PATH)
    print(f"\nProduction condition model saved to: {CONDITION_MODEL_PATH}")

    # Also save raw pipeline for C-code extraction / edge export
    raw_model_path = MODEL_DIR / "raw_best_condition_pipeline.joblib"
    joblib.dump(raw_best_pipeline, raw_model_path)

    # 8. Build Comprehensive Model Metadata
    metadata = {
        "model_name": best_model_name,
        "model_version": MODEL_VERSION,
        "features": FEATURE_COLUMNS,
        "feature_order": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "forbidden_features": [
            "Nitrogen", "Phosphorus", "Potassium", "Light_Lux",
            "Barometric_Pressure_hPa", "Condition_Label", "Pump_Action"
        ],
        "classes": classes,
        "crop_mapping": CROP_TO_INDEX,
        "training_dataset_records": len(X_train),
        "test_dataset_records": len(X_test),
        "cv_performance": {
            "folds": 5,
            "cv_accuracy": float(best_row["CV_Accuracy"]),
            "cv_macro_f1": float(best_row["CV_Macro_F1"]),
            "cv_weighted_f1": float(best_row["CV_Weighted_F1"]),
            "cv_balanced_accuracy": float(best_row["CV_Balanced_Acc"]),
            "cv_minority_recall": float(best_row["CV_Minority_Recall"]),
        },
        "test_performance": {
            "test_accuracy": float(best_row["Test_Accuracy"]),
            "test_macro_f1": float(best_row["Test_Macro_F1"]),
            "test_weighted_f1": float(best_row["Test_Weighted_F1"]),
            "test_balanced_accuracy": float(best_row["Test_Balanced_Acc"]),
            "test_minority_recall": float(best_row["Test_Minority_Recall"]),
        },
        "edge_deployment_profile": {
            "latency_ms_per_sample": float(best_row["Inference_Latency_ms"]),
            "model_size_kb": float(best_row["Model_Size_KB"]),
            "target_hardware": ["Raspberry Pi 5", "ESP32-S3"],
        },
        "calibration": {
            "method": calib_info["method"],
            "uncertainty_threshold": UNCERTAINTY_THRESHOLD,
            "mean_confidence": calib_info["mean_confidence"],
            "median_confidence": calib_info["median_confidence"],
            "min_confidence": calib_info["min_confidence"],
        },
        "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "os": platform.platform(),
        },
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata saved to: {MODEL_METADATA_PATH}")

    print("\n" + "=" * 80)
    print("RETRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
