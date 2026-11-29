"""Data loading, stratified train/test partitioning, and dataset serialization for CropShield AI."""

import sys
from pathlib import Path
from typing import Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.augmentation import generate_synthetic_training_data
from src.config import (
    AUGMENTED_DATA_PATH,
    CONDITION_TARGET,
    CROP_TO_INDEX,
    FEATURE_COLUMNS,
    ORIGINAL_DATA_PATH,
    ORIGINAL_DATA_XLSX,
    PUMP_TARGET,
    RANDOM_STATE,
    TEST_DATA_PATH,
    TEST_DATA_XLSX,
    TEST_SIZE,
)
from src.preprocessing import validate_input_features


def load_raw_dataset() -> pd.DataFrame:
    """Loads the base dataset (CSV or Excel) and verifies the 6 required features."""
    if ORIGINAL_DATA_PATH.exists():
        print(f"Loading raw dataset from CSV: {ORIGINAL_DATA_PATH}")
        df = pd.read_csv(ORIGINAL_DATA_PATH)
    elif ORIGINAL_DATA_XLSX.exists():
        print(f"Loading raw dataset from Excel: {ORIGINAL_DATA_XLSX}")
        df = pd.read_excel(ORIGINAL_DATA_XLSX)
    else:
        raise FileNotFoundError(
            f"Base dataset not found at {ORIGINAL_DATA_PATH} or {ORIGINAL_DATA_XLSX}"
        )

    # Clean whitespace in column names
    df.columns = [c.strip() for c in df.columns]

    # Verify required 6 features and targets are present
    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Raw dataset is missing required features: {missing_features}")

    if CONDITION_TARGET not in df.columns:
        raise ValueError(f"Raw dataset is missing target column: {CONDITION_TARGET}")

    # Ensure Pump_Action column exists
    if PUMP_TARGET not in df.columns:
        print("Deriving deterministic Pump_Action target...")
        df[PUMP_TARGET] = np.where(
            (df[CONDITION_TARGET].isin(["Water_Stress", "Heat_Stress"])) & (df["Rain_Detected"] == 0),
            1,
            0,
        )

    # Filter/isolate only known crops if needed
    valid_crops = set(CROP_TO_INDEX.keys())
    df = df[df["Crop_Type"].isin(valid_crops)].reset_index(drop=True)

    print(f"Loaded {len(df):,} valid observations across {df['Crop_Type'].nunique()} crops.")
    print(f"Condition distribution:\n{df[CONDITION_TARGET].value_counts().to_dict()}")

    return df


def prepare_datasets(
    force_rebuild: bool = False,
    synthetic_count: int = 10000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits original data into 80% train and 20% test, augments ONLY the train set,

    and saves `augmented_smart_farming_dataset.csv` and `test_dataset.csv`.
    """
    if not force_rebuild and AUGMENTED_DATA_PATH.exists() and TEST_DATA_PATH.exists():
        print(f"Loading existing prepared datasets from:\n  - {AUGMENTED_DATA_PATH}\n  - {TEST_DATA_PATH}")
        augmented_train_df = pd.read_csv(AUGMENTED_DATA_PATH)
        test_df = pd.read_csv(TEST_DATA_PATH)
        return augmented_train_df, test_df

    print("\nPreparing 6-feature datasets from base dataset...")
    raw_df = load_raw_dataset()

    # 1. Stratified 80/20 train/test split on original dataset BEFORE any augmentation
    train_orig, test_orig = train_test_split(
        raw_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=raw_df[CONDITION_TARGET],
    )

    print(f"Base split: {len(train_orig):,} Train | {len(test_orig):,} Untouched Test")

    # 2. Save untouched test set (CSV and Excel for convenience)
    test_df = test_orig.copy()
    test_df["Data_Source"] = "Original"
    test_df.to_csv(TEST_DATA_PATH, index=False)
    try:
        test_df.to_excel(TEST_DATA_XLSX, index=False)
    except Exception:
        pass
    print(f"Saved untouched test set to: {TEST_DATA_PATH}")

    # 3. Augment ONLY the training partition
    augmented_train_df, _ = generate_synthetic_training_data(
        train_df=train_orig,
        target_synthetic_count=synthetic_count,
        random_state=RANDOM_STATE,
    )

    # 4. Save augmented training dataset
    augmented_train_df.to_csv(AUGMENTED_DATA_PATH, index=False)
    print(f"Saved augmented dataset ({len(augmented_train_df):,} rows) to: {AUGMENTED_DATA_PATH}")

    return augmented_train_df, test_df


def load_train_and_test_data(
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Prepares and loads features and targets for training and evaluation.

    Guarantees strict 6-feature representation and zero leakage.
    """
    augmented_train_df, test_df = prepare_datasets(force_rebuild=force_rebuild)

    # Extract exact 6 features in canonical order
    X_train = augmented_train_df[FEATURE_COLUMNS].copy()
    y_cond_train = augmented_train_df[CONDITION_TARGET].copy()
    y_pump_train = augmented_train_df[PUMP_TARGET].copy()

    X_test = test_df[FEATURE_COLUMNS].copy()
    y_cond_test = test_df[CONDITION_TARGET].copy()
    y_pump_test = test_df[PUMP_TARGET].copy()

    # Leakage audits
    validate_input_features(X_train)
    validate_input_features(X_test)

    return X_train, X_test, y_cond_train, y_cond_test, y_pump_train, y_pump_test


if __name__ == "__main__":
    print("CropShield AI — Verifying Data Loader...")
    raw = load_raw_dataset()
    print(f"Raw dataset loaded successfully. Shape: {raw.shape}")
    print("CropShield AI Data Loader verified.")
