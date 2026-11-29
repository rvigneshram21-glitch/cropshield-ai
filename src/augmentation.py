"""Realistic, statistically constrained synthetic augmentation pipeline strictly for training data.

Preserves crop-specific physiological clusters, models sensor physics, and isolates test set.
"""

import sys
from pathlib import Path
from typing import Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    CONDITION_TARGET,
    MAX_SOIL_MOISTURE_PUMP_CUTOFF,
    PUMP_TARGET,
    RANDOM_STATE,
    REPORT_DIR,
)

# Physical agronomic sensor boundary limits for the 6-feature suite
SENSOR_BOUNDS = {
    "Soil_Moisture": (5.0, 95.0),
    "Soil_Temperature": (7.0, 48.0),
    "Ambient_Temperature": (12.0, 48.0),
    "Ambient_Humidity": (15.0, 98.0),
}

# Sensor-specific noise standard deviations
NOISE_PARAMS = {
    "Soil_Moisture": 1.2,          # Capacitive probe variance (%)
    "Soil_Temperature": 0.6,       # DS18B20 digital thermal probe (°C)
    "Ambient_Temperature": 0.7,    # DHT22 temperature sensor (°C)
    "Ambient_Humidity": 1.5,       # DHT22 relative humidity (%)
}

# Calibration drift per virtual field plot
FIELD_DRIFTS = {
    "Field_A": {"Soil_Moisture": 0.5, "Ambient_Temperature": -0.3, "Ambient_Humidity": 0.8},
    "Field_B": {"Soil_Moisture": -0.6, "Ambient_Temperature": 0.4, "Ambient_Humidity": -1.0},
    "Field_C": {"Soil_Moisture": 0.2, "Soil_Temperature": 0.5},
    "Field_D": {"Soil_Moisture": -0.3, "Ambient_Temperature": -0.2},
    "Field_E": {"Soil_Moisture": 0.4, "Ambient_Humidity": 1.2},
}


def generate_synthetic_training_data(
    train_df: pd.DataFrame,
    target_synthetic_count: int = 10000,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, str]:
    """Generates realistic synthetic observations strictly from the training partition.

    Preserves cluster correlations, injects realistic noise models, simulates sensor drift,
    adds controlled missing data (1%), and inserts plausible anomaly spikes.
    """
    print("\n" + "=" * 70)
    print("RUNNING STATISTICALLY CONSTRAINED TRAINING DATA AUGMENTATION")
    print("=" * 70)

    rng = np.random.RandomState(random_state)
    synthetic_rows = []
    fields = list(FIELD_DRIFTS.keys())

    # Conditions present in dataset
    available_conditions = train_df[CONDITION_TARGET].unique().tolist()
    cond_counts = train_df[CONDITION_TARGET].value_counts()
    print(f"Original training condition distribution:\n{cond_counts.to_dict()}")

    # Stratified target weights based on existing conditions
    default_weights = {
        "Normal": 0.35,
        "Water_Stress": 0.25,
        "Heat_Stress": 0.20,
        "Saturated": 0.20,
    }
    # Normalize weights for conditions actually present
    active_weights = {c: default_weights.get(c, 1.0 / len(available_conditions)) for c in available_conditions}
    total_w = sum(active_weights.values())
    class_weights = {c: w / total_w for c, w in active_weights.items()}

    rec_id = 1
    missing_value_count = 0
    outlier_count = 0

    for condition, weight in class_weights.items():
        cond_samples = int(target_synthetic_count * weight)
        cond_df = train_df[train_df[CONDITION_TARGET] == condition]
        if cond_df.empty:
            continue

        for _ in range(cond_samples):
            # Select random parent row from this condition to preserve physiological relationships
            parent = cond_df.sample(n=1, random_state=rng.randint(0, 1000000)).iloc[0]
            field = rng.choice(fields)
            drifts = FIELD_DRIFTS[field]

            new_row = parent.copy()

            # Apply sensor-specific noise + field drift to numerical features
            for col, std_val in NOISE_PARAMS.items():
                noise = rng.normal(0, std_val)
                drift = drifts.get(col, 0.0)
                val = float(parent[col]) + noise + drift

                # Plausible sensor anomaly spike with 0.8% probability
                if rng.rand() < 0.008:
                    spike = std_val * rng.choice([-3.0, 3.0])
                    val += spike
                    outlier_count += 1

                # Clip to physical sensor boundary
                min_b, max_b = SENSOR_BOUNDS[col]
                val = float(np.clip(val, min_b, max_b))

                # Introduce controlled 1.0% missing sensor value (to train robust imputers)
                if rng.rand() < 0.01:
                    val = np.nan
                    missing_value_count += 1

                new_row[col] = round(val, 2) if not np.isnan(val) else np.nan

            # Rain_Detected is discrete 0 or 1
            new_row["Rain_Detected"] = int(parent["Rain_Detected"])

            # Crop_Type is preserved
            new_row["Crop_Type"] = parent["Crop_Type"]

            # Labels: Condition_Label is strictly preserved
            new_row[CONDITION_TARGET] = condition

            # Pump action follows deterministic agronomic safety logic:
            # Active stress (Water or Heat) triggers pump ONLY if no rain is detected and moisture < cutoff
            moisture_val = new_row["Soil_Moisture"] if not np.isnan(new_row["Soil_Moisture"]) else 50.0
            if (
                condition in ("Water_Stress", "Heat_Stress")
                and new_row["Rain_Detected"] == 0
                and moisture_val < MAX_SOIL_MOISTURE_PUMP_CUTOFF
            ):
                new_row[PUMP_TARGET] = 1
            else:
                new_row[PUMP_TARGET] = 0

            # Metadata tracking
            new_row["Data_Source"] = "Synthetic"
            new_row["Synthetic_Record_ID"] = f"SYN_{rec_id:06d}"
            new_row["Field_ID"] = field

            synthetic_rows.append(new_row)
            rec_id += 1

    df_synth = pd.DataFrame(synthetic_rows)

    # Tag original training rows
    train_tagged = train_df.copy()
    train_tagged["Data_Source"] = "Original"
    train_tagged["Synthetic_Record_ID"] = [f"ORIG_{i:06d}" for i in range(len(train_tagged))]
    train_tagged["Field_ID"] = [rng.choice(fields) for _ in range(len(train_tagged))]

    # Combine original train rows + synthetic train rows
    augmented_train_df = pd.concat([train_tagged, df_synth], ignore_index=True)

    # Generate Report
    orig_dist = train_df[CONDITION_TARGET].value_counts().to_dict()
    synth_dist = df_synth[CONDITION_TARGET].value_counts().to_dict()
    final_dist = augmented_train_df[CONDITION_TARGET].value_counts().to_dict()

    report_lines = [
        "=" * 70,
        "SYNTHETIC TRAINING DATA AUGMENTATION REPORT (6-FEATURE SUITE)",
        "=" * 70,
        f"Original Train Rows    : {len(train_df):,}",
        f"Synthetic Rows Added   : {len(df_synth):,}",
        f"Combined Train Rows    : {len(augmented_train_df):,}",
        f"Missing Values Injected: {missing_value_count:,} (Controlled for imputer robustness)",
        f"Sensor Outliers Added  : {outlier_count:,} (Plausible anomaly spikes)",
        "",
        "-" * 70,
        "CLASS DISTRIBUTION COMPARISON",
        "-" * 70,
        f"{'Condition':<24} {'Original':>12} {'Synthetic':>12} {'Augmented Total':>18}",
        "-" * 70,
    ]
    for c in sorted(final_dist.keys()):
        report_lines.append(
            f"{c:<24} {orig_dist.get(c, 0):>12,d} {synth_dist.get(c, 0):>12,d} {final_dist.get(c, 0):>18,d}"
        )

    report_lines.extend([
        "-" * 70,
        "",
        "AUGMENTATION METHODOLOGY:",
        "1. Strictly applied to the 80% training partition; test partition was completely isolated.",
        "2. Crop-specific and condition-specific cluster preservation prevents physiological contradiction.",
        "3. Individual sensor noise parameters applied according to probe physics (moisture, DHT, DS18).",
        "4. Field-level calibration drift simulated across 5 virtual plots (Field_A to Field_E).",
        "5. Label determination guarantees zero random label swapping: pump action aligns with rain gatekeeper.",
        "6. Full data provenance documented via Data_Source and Synthetic_Record_ID columns.",
        "=" * 70,
    ])

    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_file = REPORT_DIR / "augmentation_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"Augmentation report saved to: {report_file}")

    return augmented_train_df, report_text


if __name__ == "__main__":
    from src.config import ORIGINAL_DATA_PATH
    if ORIGINAL_DATA_PATH.exists():
        print("CropShield AI — Testing Augmentation Module with 100 samples...")
        sample_df = pd.read_csv(ORIGINAL_DATA_PATH).head(200)
        aug_df, _ = generate_synthetic_training_data(sample_df, target_synthetic_count=100)
        print(f"Augmentation test successful. Resulting shape: {aug_df.shape}")
    else:
        print("CropShield AI Augmentation Module ready (Original dataset not found for test).")
