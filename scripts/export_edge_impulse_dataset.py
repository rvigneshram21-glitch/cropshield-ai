"""Exports clean Edge Impulse compatible datasets containing strictly the 6 allowed features.

Produces training and testing CSVs formatted for Edge Impulse Studio tabular ingestion.
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AUGMENTED_DATA_PATH,
    CONDITION_TARGET,
    CROP_TO_INDEX,
    DATA_DIR,
    FEATURE_COLUMNS,
    TEST_DATA_PATH,
)


def export_edge_impulse_csvs():
    """Generates clean CSV exports for Edge Impulse Studio."""
    print("=" * 70)
    print("EXPORTING EDGE IMPULSE COMPLIANT DATASETS (STRICT 6-FEATURE SUITE)")
    print("=" * 70)

    if not AUGMENTED_DATA_PATH.exists() or not TEST_DATA_PATH.exists():
        print("Prepared datasets not found. Please run `python src/train.py` first.")
        return

    train_df = pd.read_csv(AUGMENTED_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    export_cols = FEATURE_COLUMNS + [CONDITION_TARGET]

    # Clean subset
    train_clean = train_df[export_cols].copy()
    test_clean = test_df[export_cols].copy()

    # Drop any NaN rows for clean Edge Impulse ingestion
    train_clean = train_clean.dropna().reset_index(drop=True)
    test_clean = test_clean.dropna().reset_index(drop=True)

    # 1. Export with numeric crop index (0..19)
    train_numeric = train_clean.copy()
    test_numeric = test_clean.copy()
    train_numeric["Crop_Type"] = train_numeric["Crop_Type"].map(CROP_TO_INDEX)
    test_numeric["Crop_Type"] = test_numeric["Crop_Type"].map(CROP_TO_INDEX)

    out_train_num = DATA_DIR / "edge_impulse_train_numeric.csv"
    out_test_num = DATA_DIR / "edge_impulse_test_numeric.csv"
    train_numeric.to_csv(out_train_num, index=False)
    test_numeric.to_csv(out_test_num, index=False)

    # 2. Export with string crop names
    out_train_str = DATA_DIR / "edge_impulse_train_string.csv"
    out_test_str = DATA_DIR / "edge_impulse_test_string.csv"
    train_clean.to_csv(out_train_str, index=False)
    test_clean.to_csv(out_test_str, index=False)

    print(f"Exported Edge Impulse numeric train set: {out_train_num} ({len(train_numeric):,} rows)")
    print(f"Exported Edge Impulse numeric test set : {out_test_num} ({len(test_numeric):,} rows)")
    print(f"Exported Edge Impulse string train set : {out_train_str} ({len(train_clean):,} rows)")
    print(f"Exported Edge Impulse string test set  : {out_test_str} ({len(test_clean):,} rows)")

    print("\nAllowed Features in Export:")
    for idx, f in enumerate(FEATURE_COLUMNS, 1):
        print(f"  {idx}. {f}")
    print(f"Target Column: {CONDITION_TARGET}")
    print("=" * 70)


if __name__ == "__main__":
    export_edge_impulse_csvs()
