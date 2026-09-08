"""Data loading, stratified train/test partitioning, and dataset serialization."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.augmentation import generate_synthetic_training_data
from src.config import (
    AUGMENTED_DATA_PATH,
    CONDITION_TARGET,
    FEATURE_COLUMNS,
    ORIGINAL_DATA_PATH,
    PUMP_TARGET,
    RANDOM_STATE,
    REPORT_DIR,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRACKING_COLUMNS,
)
from src.preprocessing import validate_input_features


def load_raw_dataset(path: Path = ORIGINAL_DATA_PATH) -> pd.DataFrame:
    """Loads the base Excel dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Base dataset not found at: {path}")
    df = pd.read_excel(path)
    return df


def prepare_datasets(
    force_rebuild: bool = False,
    synthetic_count: int = 12000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits original data into 80% train and 20% test, augments ONLY the train set,

    and saves `augmented_smart_farming_dataset.xlsx` and `test_dataset.xlsx`.
    """
    if not force_rebuild and AUGMENTED_DATA_PATH.exists() and TEST_DATA_PATH.exists():
        print(f"Loading existing prepared datasets from:\n  - {AUGMENTED_DATA_PATH}\n  - {TEST_DATA_PATH}")
        augmented_train_df = pd.read_excel(AUGMENTED_DATA_PATH)
        test_df = pd.read_excel(TEST_DATA_PATH)
        return augmented_train_df, test_df

    print("\nPreparing datasets from original base file...")
    raw_df = load_raw_dataset()

    # 1. Stratified 80/20 train/test split on original dataset BEFORE any augmentation
    train_orig, test_orig = train_test_split(
        raw_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=raw_df[CONDITION_TARGET],
    )

    print(f"Original 10k dataset split: {len(train_orig):,} Train | {len(test_orig):,} Untouched Test")

    # 2. Save untouched test set
    test_df = test_orig.copy()
    test_df["Data_Source"] = "Original"
    test_df.to_excel(TEST_DATA_PATH, index=False)
    print(f"Saved untouched test set to: {TEST_DATA_PATH}")

    # 3. Augment ONLY the training partition
    augmented_train_df, _ = generate_synthetic_training_data(
        train_df=train_orig,
        target_synthetic_count=synthetic_count,
        random_state=RANDOM_STATE,
    )

    # 4. Save augmented training dataset
    augmented_train_df.to_excel(AUGMENTED_DATA_PATH, index=False)
    print(f"Saved augmented dataset ({len(augmented_train_df):,} rows) to: {AUGMENTED_DATA_PATH}")

    return augmented_train_df, test_df


def load_train_and_test_data(
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Prepares and loads features and targets for training and evaluation.

    Guarantees that tracking columns and targets are excluded from feature matrices.
    """
    augmented_train_df, test_df = prepare_datasets(force_rebuild=force_rebuild)

    # Extract features (drop tracking and target columns)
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
