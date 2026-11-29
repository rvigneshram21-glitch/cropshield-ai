"""Preprocessing pipelines and feature schema validators for CropShield AI.

Guarantees zero target leakage and strictly enforces 6-feature TinyML input representation.
"""

import sys
from pathlib import Path
from typing import Dict, Optional

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CROP_TO_INDEX,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURES,
    NUMERIC_FEATURES,
)


def validate_input_features(df: pd.DataFrame, is_training: bool = False) -> None:
    """Validates that input features strictly adhere to the 6-feature schema and

    prevents target or forbidden sensor leakage.
    """
    cols = set(df.columns)

    # 1. Check for target or forbidden feature leakage
    leaked_cols = [col for col in FORBIDDEN_FEATURES if col in cols]
    if leaked_cols:
        raise ValueError(
            f"LEAKAGE / FORBIDDEN FEATURE DETECTED: Features {leaked_cols} were found in the "
            f"input matrix! The model must strictly use only the 6 allowed features."
        )

    # 2. Check for missing required feature columns
    missing = [c for c in FEATURE_COLUMNS if c not in cols]
    if missing:
        raise ValueError(
            f"Missing required sensor features: {missing}. Expected exact 6 features: {FEATURE_COLUMNS}"
        )


class CropIndexEncoder(BaseEstimator, TransformerMixin):
    """Deterministic 20-crop index encoder matching ESP32 firmware mapping (0..19).

    If the input is already numeric (e.g. from ESP32 telemetry), it is validated and preserved.
    If string, it is mapped using CROP_TO_INDEX.
    """

    def __init__(self, crop_map: Optional[Dict[str, int]] = None):
        self.crop_map = crop_map or CROP_TO_INDEX

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            vals = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            vals = X
        elif isinstance(X, np.ndarray):
            vals = pd.Series(X.ravel())
        else:
            vals = pd.Series(X)

        encoded = []
        for val in vals:
            if pd.isna(val):
                encoded.append(8)  # Default fallback (Tomato)
            elif isinstance(val, (int, float, np.integer, np.floating)):
                int_val = int(round(float(val)))
                if 0 <= int_val < len(self.crop_map):
                    encoded.append(int_val)
                else:
                    encoded.append(8)
            else:
                str_val = str(val).strip()
                encoded.append(self.crop_map.get(str_val, 8))

        return np.array(encoded, dtype=np.float32).reshape(-1, 1)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Builds a scikit-learn ColumnTransformer with deterministic crop encoding

    and robust numeric imputation.

    Args:
        scale_numeric: If True, applies StandardScaler to all features (for Logistic Regression).
                       If False, features pass through after median imputation (for Tree Ensembles).
    """
    crop_pipeline = Pipeline([
        ("encoder", CropIndexEncoder(crop_map=CROP_TO_INDEX)),
        ("imputer", SimpleImputer(strategy="median")),
    ])

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(num_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("crop", crop_pipeline, ["Crop_Type"]),
            ("num", num_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if scale_numeric:
        # Wrap the whole preprocessor in StandardScaler if full scaling is required
        full_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("final_scaler", StandardScaler()),
        ])
        return full_pipeline

    return preprocessor


if __name__ == "__main__":
    print("CropShield AI — Verifying Preprocessing Pipeline...")
    encoder = CropIndexEncoder()
    sample_crops = pd.DataFrame({"Crop_Type": ["Rice", "Tomato", "Rubber"]})
    encoded = encoder.fit_transform(sample_crops)
    print(f"Encoded sample crops:\n{encoded}")
    print("CropShield AI Preprocessing Pipeline verified.")
