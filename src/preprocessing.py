"""Preprocessing pipelines and feature validators for smart farming sensor telemetry."""

from typing import List, Optional
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


def validate_input_features(df: pd.DataFrame, is_training: bool = False) -> None:
    """Validates that input features match the expected schema and prevents label

    leakage.
    """
    cols = set(df.columns)

    # Check for target leakage
    for target in ["Condition_Label", "Pump_Action"]:
        if target in cols:
            raise ValueError(
                f"LEAKAGE DETECTED: Target '{target}' was found in feature matrix! "
                f"Execution halted immediately."
            )

    # Check for missing required feature columns
    missing = [c for c in FEATURE_COLUMNS if c not in cols]
    if missing:
        raise ValueError(
            f"Missing required sensor features: {missing}. Expected: {FEATURE_COLUMNS}"
        )


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Builds a scikit-learn ColumnTransformer with robust imputation and one-hot

    encoding.

    Args:
        scale_numeric: If True, applies StandardScaler to numeric features (for Logistic Regression).
                       If False, numeric features pass through after median imputation (for Tree Ensembles).
    """
    # Categorical pipeline: handle missing + one-hot encode
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Numeric pipeline: median imputation + optional scaling
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(num_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
            ("num", num_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor
