from pathlib import Path
import sys

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))


# =========================================================
# CONFIG
# =========================================================

from src.config import (
    DATA_PATH,
    MODEL_DIR,
    REPORT_DIR,
    FEATURE_COLUMNS,
    CONDITION_TARGET,
    PUMP_TARGET,
)


# =========================================================
# 1. LOAD DATASET
# =========================================================

def load_dataset() -> pd.DataFrame:

    print("\n" + "=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}"
        )

    df = pd.read_excel(DATA_PATH)

    # Keep only the feature/target schema used by training.
    tracking_columns = ["Data_Source", "Synthetic_ID"]
    df = df.drop(columns=tracking_columns, errors="ignore")

    print(f"\nDataset shape : {df.shape}")
    print(f"Number of rows: {len(df)}")
    print(f"Number of cols: {len(df.columns)}")
    print(f"Active source dataset: {DATA_PATH}")

    print("\nColumns:")
    for column in df.columns:
        print(f"  - {column}")

    return df


# =========================================================
# 2. VALIDATE DATASET
# =========================================================

def validate_dataset(df: pd.DataFrame) -> None:

    print("\n" + "=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)
    print(f"Training dataset source: {DATA_PATH}")

    required_columns = (
        FEATURE_COLUMNS
        + [CONDITION_TARGET, PUMP_TARGET]
    )

    # Check required columns
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"\nMissing columns:\n{missing_columns}"
        )

    print("\nAll required columns are present.")

    # Missing values
    missing_values = (
        df[required_columns]
        .isnull()
        .sum()
    )

    total_missing = missing_values.sum()

    print(f"\nTotal missing values: {total_missing}")

    if total_missing > 0:

        print("\nMissing values by column:")

        print(
            missing_values[
                missing_values > 0
            ]
        )

    else:
        print("No missing values detected.")

    # Duplicate rows
    duplicate_count = df.duplicated().sum()

    print(
        f"\nDuplicate rows: {duplicate_count}"
    )

    # Condition distribution
    print("\nCondition distribution:")
    print(
        df[CONDITION_TARGET]
        .value_counts()
    )

    # Pump distribution
    print("\nPump action distribution:")
    print(
        df[PUMP_TARGET]
        .value_counts()
    )


# =========================================================
# 3. PREPROCESSOR
# =========================================================

def create_preprocessor():

    categorical_features = [
        "Crop_Type"
    ]

    numerical_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[

            (
                "categorical",

                OneHotEncoder(
                    handle_unknown="ignore"
                ),

                categorical_features,
            ),

            (
                "numerical",

                "passthrough",

                numerical_features,
            ),
        ]
    )

    return preprocessor


# =========================================================
# 4. CONDITION RANDOM FOREST
# =========================================================

def create_condition_model():

    preprocessor = (
        create_preprocessor()
    )

    classifier = RandomForestClassifier(

        n_estimators=400,

        random_state=42,

        class_weight="balanced_subsample",

        min_samples_leaf=2,

        n_jobs=-1,
    )

    model = Pipeline(
        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "classifier",
                classifier
            ),
        ]
    )

    return model


# =========================================================
# 5. PUMP RANDOM FOREST
# =========================================================

def create_pump_model():

    preprocessor = (
        create_preprocessor()
    )

    classifier = RandomForestClassifier(

        n_estimators=400,

        random_state=42,

        class_weight="balanced",

        min_samples_leaf=2,

        n_jobs=-1,
    )

    model = Pipeline(
        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "classifier",
                classifier
            ),
        ]
    )

    return model


# =========================================================
# 6. SAVE CONDITION REPORT
# =========================================================

def save_condition_report(
    y_test,
    predictions,
):

    report = classification_report(
        y_test,
        predictions,
        digits=4,
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    accuracy_percentage = (
        accuracy * 100
    )

    report_text = (

        "SMART FARMING - CONDITION MODEL\n"

        + "=" * 60

        + "\n\n"

        + f"Accuracy: "
          f"{accuracy_percentage:.2f}%\n\n"

        + report
    )

    output_path = (
        REPORT_DIR
        / "condition_report.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            report_text
        )

    print(
        f"\nCondition report saved to:"
        f"\n{output_path}"
    )


# =========================================================
# 7. SAVE PUMP REPORT
# =========================================================

def save_pump_report(
    y_test,
    predictions,
):

    report = classification_report(
        y_test,
        predictions,
        digits=4,
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    accuracy_percentage = (
        accuracy * 100
    )

    report_text = (

        "SMART FARMING - PUMP MODEL\n"

        + "=" * 60

        + "\n\n"

        + f"Accuracy: "
          f"{accuracy_percentage:.2f}%\n\n"

        + report
    )

    output_path = (
        REPORT_DIR
        / "pump_report.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            report_text
        )

    print(
        f"\nPump report saved to:"
        f"\n{output_path}"
    )


# =========================================================
# 8. CONFUSION MATRIX
# =========================================================

def save_condition_confusion_matrix(
    y_test,
    predictions,
):

    labels = sorted(
        y_test.unique()
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    plt.figure(
        figsize=(9, 7)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.title(
        "Condition Classification Confusion Matrix"
    )

    plt.tight_layout()

    output_path = (
        REPORT_DIR
        / "confusion_matrix_condition.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
    )

    plt.close()

    print(
        f"\nConfusion matrix saved to:"
        f"\n{output_path}"
    )


# =========================================================
# 9. TRAIN CONDITION MODEL
# =========================================================

def train_condition_model(df):

    print("\n")
    print("=" * 70)
    print("TRAINING CONDITION MODEL")
    print("=" * 70)

    # Features
    X = df[
        FEATURE_COLUMNS
    ]

    # Target
    y = df[
        CONDITION_TARGET
    ]

    # Train-test split
    X_train, X_test, y_train, y_test = (
        train_test_split(

            X,

            y,

            test_size=0.20,

            random_state=42,

            stratify=y,
        )
    )

    print(
        f"\nTraining samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples : "
        f"{len(X_test)}"
    )

    # Create model
    model = (
        create_condition_model()
    )

    print(
        "\nTraining Random Forest..."
    )

    # Train
    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training completed."
    )

    # Prediction
    predictions = (
        model.predict(X_test)
    )

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    accuracy_percentage = (
        accuracy * 100
    )

    # Terminal result
    print("\n")
    print(
        "=" * 70
    )

    print(
        "CONDITION MODEL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"\nAccuracy: "
        f"{accuracy_percentage:.2f}%"
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_test,
            predictions,
            digits=4,
        )
    )

    # Save report
    save_condition_report(
        y_test,
        predictions,
    )

    # Confusion matrix
    save_condition_confusion_matrix(
        y_test,
        predictions,
    )

    # Save model
    model_path = (
        MODEL_DIR
        / "condition_model.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    print(
        f"\nCondition model saved to:"
        f"\n{model_path}"
    )

    return (
        model,
        accuracy_percentage,
    )


# =========================================================
# 10. TRAIN PUMP MODEL
# =========================================================

def train_pump_model(df):

    print("\n")
    print("=" * 70)
    print("TRAINING PUMP MODEL")
    print("=" * 70)

    # Features
    X = df[
        FEATURE_COLUMNS
    ]

    # Target
    y = df[
        PUMP_TARGET
    ]

    # Train-test split
    X_train, X_test, y_train, y_test = (
        train_test_split(

            X,

            y,

            test_size=0.20,

            random_state=42,

            stratify=y,
        )
    )

    print(
        f"\nTraining samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples : "
        f"{len(X_test)}"
    )

    # Create model
    model = (
        create_pump_model()
    )

    print(
        "\nTraining Random Forest..."
    )

    # Train
    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training completed."
    )

    # Prediction
    predictions = (
        model.predict(X_test)
    )

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    accuracy_percentage = (
        accuracy * 100
    )

    # Terminal result
    print("\n")
    print(
        "=" * 70
    )

    print(
        "PUMP MODEL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"\nAccuracy: "
        f"{accuracy_percentage:.2f}%"
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_test,
            predictions,
            digits=4,
        )
    )

    # Save report
    save_pump_report(
        y_test,
        predictions,
    )

    # Save model
    model_path = (
        MODEL_DIR
        / "pump_model.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    print(
        f"\nPump model saved to:"
        f"\n{model_path}"
    )

    return (
        model,
        accuracy_percentage,
    )


# =========================================================
# 11. MAIN
# =========================================================

def main():

    print("\n")
    print("=" * 70)
    print("SMART FARMING ML TRAINING PIPELINE")
    print("=" * 70)

    # Load
    df = load_dataset()

    # Validate
    validate_dataset(df)

    # Train condition model
    (
        condition_model,
        condition_accuracy,
    ) = train_condition_model(df)

    # Train pump model
    (
        pump_model,
        pump_accuracy,
    ) = train_pump_model(df)

    # =====================================================
    # FINAL ACCURACY SUMMARY
    # =====================================================

    print("\n")
    print("=" * 70)
    print("FINAL MODEL ACCURACY")
    print("=" * 70)

    print(
        f"\nCondition Model : "
        f"{condition_accuracy:.2f}%"
    )

    print(
        f"Pump Model      : "
        f"{pump_accuracy:.2f}%"
    )

    print("\n")

    print(
        "=" * 70
    )

    print(
        "TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )

    # Generated models
    print("\nGenerated models:")

    print(
        f"\n1. Condition model:"
        f"\n   {MODEL_DIR / 'condition_model.joblib'}"
    )

    print(
        f"\n2. Pump model:"
        f"\n   {MODEL_DIR / 'pump_model.joblib'}"
    )

    # Generated reports
    print("\nGenerated reports:")

    print(
        f"\n1. Condition report:"
        f"\n   {REPORT_DIR / 'condition_report.txt'}"
    )

    print(
        f"\n2. Pump report:"
        f"\n   {REPORT_DIR / 'pump_report.txt'}"
    )

    print(
        f"\n3. Confusion matrix:"
        f"\n   {REPORT_DIR / 'confusion_matrix_condition.png'}"
    )

    print("\n")


# =========================================================
# RUN PROGRAM
# =========================================================

if __name__ == "__main__":
    main()

