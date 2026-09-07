#!/usr/bin/env python3
"""Statistically constrained augmentation pipeline for the smart farming dataset."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "multi_crop_smart_farming_10k.xlsx"
OUTPUT_XLSX_PATH = BASE_DIR / "data" / "extended_smart_farming_dataset.xlsx"
OUTPUT_CSV_PATH = BASE_DIR / "data" / "extended_smart_farming_dataset.csv"
REPORT_PATH = BASE_DIR / "reports" / "dataset_expansion_report.txt"

NUMERIC_COLUMNS = [
    "Soil_Moisture",
    "Soil_Temperature",
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Light_Lux",
]

BOUNDARY_RULES = {
    "Soil_Moisture": (5.0, 95.0),
    "Soil_Temperature": (7.0, 48.0),
    "Ambient_Temperature": (12.0, 48.0),
    "Ambient_Humidity": (15.0, 98.0),
    "Nitrogen": (5.0, 115.5),
    "Phosphorus": (5.0, 77.2),
    "Potassium": (20.0, 250.0),
    "Light_Lux": (1000.0, 110000.0),
}

CONDITION_ORDER = [
    "Normal",
    "Nutrient_Deficiency",
    "Water_Stress",
    "Saturated",
    "Heat_Stress",
]

ORIGINAL_COLUMNS = [
    "Crop_Type",
    "Soil_Moisture",
    "Soil_Temperature",
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Rain_Detected",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Light_Lux",
    "Condition_Label",
    "Pump_Action",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expand the smart farming dataset with realistic, statistically constrained synthetic rows."
    )
    parser.add_argument(
        "--target_rows",
        type=int,
        default=50_000,
        help="Final dataset size (default: 50,000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentation.",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_excel(path)
    required = set(ORIGINAL_COLUMNS)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[ORIGINAL_COLUMNS].copy()
    df["Crop_Type"] = df["Crop_Type"].astype(str).str.strip()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Rain_Detected"] = pd.to_numeric(df["Rain_Detected"], errors="coerce").astype(int)
    df["Pump_Action"] = pd.to_numeric(df["Pump_Action"], errors="coerce").astype(int)
    df["Condition_Label"] = df["Condition_Label"].astype(str).str.strip()

    if df.empty:
        raise ValueError("The input dataset is empty.")

    return df


def build_stratum_allocation(original_df: pd.DataFrame, target_rows: int) -> Dict[Tuple[str, str], int]:
    if target_rows < len(original_df):
        raise ValueError(
            f"target_rows ({target_rows}) must be greater than or equal to the original dataset size ({len(original_df)})."
        )

    synthetic_target = target_rows - len(original_df)
    stratum_counts = original_df.groupby(["Crop_Type", "Condition_Label"]).size().sort_values(ascending=False)
    total = stratum_counts.sum()
    if total == 0:
        raise ValueError("No original rows available to model by stratum.")

    raw_alloc = (stratum_counts / total) * synthetic_target
    allocations = raw_alloc.round().astype(int)

    remainder = synthetic_target - int(allocations.sum())
    if remainder > 0:
        order = raw_alloc.sub(allocations).abs().sort_values(ascending=False).index
        for key in order:
            if remainder == 0:
                break
            allocations[key] += 1
            remainder -= 1
    elif remainder < 0:
        loss = abs(remainder)
        for key in raw_alloc.index:
            if loss == 0:
                break
            if allocations[key] > 0:
                allocations[key] -= 1
                loss -= 1

    # Ensure each stratum still has a non-negative count.
    allocations = {key: max(0, int(val)) for key, val in allocations.items()}
    return dict(allocations)


def make_covariance_matrix(values: pd.DataFrame) -> np.ndarray:
    matrix = values.cov().to_numpy()
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape == ():
        matrix = np.array([[float(matrix)]])
    if matrix.shape[0] == 0:
        return np.eye(len(values.columns))
    if np.linalg.det(matrix) <= 0 or not np.all(np.isfinite(matrix)):
        matrix = matrix + 1e-6 * np.eye(matrix.shape[0])
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        matrix = matrix + 1e-6 * np.eye(matrix.shape[0])
    return matrix


def clip_numeric_array(array: np.ndarray, column_name: str) -> np.ndarray:
    lo, hi = BOUNDARY_RULES[column_name]
    return np.clip(np.asarray(array, dtype=float), lo, hi)


def quantize_and_noise(values: np.ndarray, rng: np.random.Generator, col_name: str) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if col_name in {"Nitrogen", "Phosphorus", "Potassium"}:
        step = 0.5
        out = out + rng.normal(loc=0.0, scale=0.25, size=out.shape)
        out = out + rng.choice(np.array([-0.5, 0.0, 0.5]), size=out.shape, p=[0.3, 0.4, 0.3])
        out = np.round(out / step) * step
    elif col_name == "Soil_Moisture":
        out = out + rng.normal(loc=0.0, scale=1.2, size=out.shape)
        out = out + rng.uniform(-1.5, 1.5, size=out.shape)
    elif col_name in {"Soil_Temperature", "Ambient_Temperature"}:
        out = out + rng.normal(loc=0.0, scale=0.35, size=out.shape)
    elif col_name == "Ambient_Humidity":
        out = out + rng.normal(loc=0.0, scale=2.8, size=out.shape)
    elif col_name == "Light_Lux":
        cloud_factor = rng.choice(np.array([1.0, 0.88, 0.7, 0.52, 0.35]), p=[0.35, 0.3, 0.2, 0.1, 0.05])
        out = out * cloud_factor + rng.normal(loc=0.0, scale=out * 0.08)
    return out


def apply_sensor_physics(
    sample: pd.DataFrame,
    condition_label: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    sample = sample.copy()

    # Soil moisture with drift and noise.
    sample["Soil_Moisture"] = quantize_and_noise(sample["Soil_Moisture"].to_numpy(), rng, "Soil_Moisture")
    sample["Soil_Moisture"] = clip_numeric_array(sample["Soil_Moisture"].to_numpy(), "Soil_Moisture")

    # Temperature relationship: thermal damping keeps soil temperature close to ambient.
    soil_temp = sample["Soil_Temperature"].to_numpy() + rng.normal(0.0, 0.35, size=len(sample))
    ambient_temp = sample["Ambient_Temperature"].to_numpy() + rng.normal(0.0, 0.35, size=len(sample))
    soil_temp = np.clip(soil_temp, 7.0, 48.0)
    ambient_temp = np.clip(ambient_temp, 12.0, 48.0)
    for i in range(len(sample)):
        if soil_temp[i] > ambient_temp[i] + 6.0:
            soil_temp[i] = ambient_temp[i] + 6.0
        elif soil_temp[i] < ambient_temp[i] - 6.0:
            soil_temp[i] = ambient_temp[i] - 6.0
    sample["Soil_Temperature"] = soil_temp
    sample["Ambient_Temperature"] = ambient_temp

    # Ambient humidity inversely tied to high ambient temperatures.
    humidity = sample["Ambient_Humidity"].to_numpy() + rng.normal(0.0, 2.8, size=len(sample))
    for i in range(len(sample)):
        if sample.iloc[i]["Ambient_Temperature"] > 30.0:
            humidity[i] -= 0.35 * (sample.iloc[i]["Ambient_Temperature"] - 30.0)
    sample["Ambient_Humidity"] = clip_numeric_array(humidity, "Ambient_Humidity")

    # NPK quantization noise.
    for col in ["Nitrogen", "Phosphorus", "Potassium"]:
        sample[col] = quantize_and_noise(sample[col].to_numpy(), rng, col)
        sample[col] = clip_numeric_array(sample[col].to_numpy(), col)

    # Light lux with Poisson-like dispersion and cloud cover reduction.
    lux = sample["Light_Lux"].to_numpy()
    lux = np.abs(lux)
    lux = lux + rng.normal(0.0, np.abs(lux) * 0.08, size=lux.shape)
    lux = np.clip(lux, 1000.0, 110000.0)
    sample["Light_Lux"] = lux

    # Make condition-specific adjustments to preserve physical meaning.
    if condition_label == "Water_Stress":
        sample["Soil_Moisture"] = np.clip(sample["Soil_Moisture"].to_numpy(), 5.0, 30.0)
    elif condition_label == "Saturated":
        sample["Soil_Moisture"] = np.clip(sample["Soil_Moisture"].to_numpy(), 80.0, 95.0)
    elif condition_label == "Heat_Stress":
        sample["Ambient_Temperature"] = np.clip(sample["Ambient_Temperature"].to_numpy(), 38.0, 48.0)
        sample["Ambient_Humidity"] = np.clip(sample["Ambient_Humidity"].to_numpy(), 15.0, 65.0)
    elif condition_label == "Nutrient_Deficiency":
        sample["Nitrogen"] = np.clip(sample["Nitrogen"].to_numpy(), 5.0, 45.0)
        sample["Phosphorus"] = np.clip(sample["Phosphorus"].to_numpy(), 5.0, 25.0)
        sample["Potassium"] = np.clip(sample["Potassium"].to_numpy(), 20.0, 150.0)

    for col in NUMERIC_COLUMNS:
        sample[col] = clip_numeric_array(sample[col].to_numpy(), col)

    return sample


def generate_synthetic_rows(
    original_df: pd.DataFrame,
    allocations: Dict[Tuple[str, str], int],
    rng: np.random.Generator,
) -> pd.DataFrame:
    synthetic_rows: List[pd.DataFrame] = []

    grouped = original_df.groupby(["Crop_Type", "Condition_Label"])
    for (crop_name, condition_name), count in allocations.items():
        if count <= 0:
            continue
        stratum_df = grouped.get_group((crop_name, condition_name))[NUMERIC_COLUMNS].copy()
        if stratum_df.empty:
            continue

        mean_vector = stratum_df.mean().to_numpy(dtype=float)
        covariance = make_covariance_matrix(stratum_df)
        chol = np.linalg.cholesky(covariance + 1e-8 * np.eye(covariance.shape[0]))

        sample_count = count
        z = rng.standard_normal(size=(sample_count, len(NUMERIC_COLUMNS)))
        generated = z @ chol.T + mean_vector
        generated_df = pd.DataFrame(generated, columns=NUMERIC_COLUMNS)
        generated_df = apply_sensor_physics(generated_df, condition_name, rng)

        rain_rate = float(original_df[(original_df["Crop_Type"] == crop_name) & (original_df["Condition_Label"] == condition_name)]["Rain_Detected"].mean())
        generated_df["Rain_Detected"] = rng.binomial(1, rain_rate, size=sample_count).astype(int)

        # Safety interlock and agronomic logic.
        pump_values = []
        for _, row in generated_df.iterrows():
            soil_moisture = float(row["Soil_Moisture"])
            ambient_temp = float(row["Ambient_Temperature"])
            ambient_humidity = float(row["Ambient_Humidity"])
            rain_detected = int(row["Rain_Detected"])

            if rain_detected == 1:
                pump_action = 0
            elif condition_name == "Water_Stress":
                pump_action = int(soil_moisture < 30 or (ambient_temp >= 30 and soil_moisture < 35))
            elif condition_name == "Heat_Stress":
                pump_action = int(ambient_temp > 38 and ambient_humidity < 60)
            elif condition_name == "Saturated":
                pump_action = 0
            elif condition_name == "Nutrient_Deficiency":
                pump_action = 0
            else:
                pump_action = 0

            if soil_moisture > 80:
                pump_action = 0
            if rain_detected == 1:
                pump_action = 0

            pump_values.append(pump_action)

        generated_df["Pump_Action"] = np.array(pump_values, dtype=int)
        generated_df["Crop_Type"] = crop_name
        generated_df["Condition_Label"] = condition_name
        generated_df = generated_df[[
            "Crop_Type",
            "Soil_Moisture",
            "Soil_Temperature",
            "Ambient_Temperature",
            "Ambient_Humidity",
            "Rain_Detected",
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Light_Lux",
            "Condition_Label",
            "Pump_Action",
        ]]
        synthetic_rows.append(generated_df)

    if not synthetic_rows:
        return pd.DataFrame(columns=ORIGINAL_COLUMNS)

    synthetic_df = pd.concat(synthetic_rows, ignore_index=True)
    return synthetic_df


def add_tracking_columns(df: pd.DataFrame, is_synthetic: bool, offset: int = 0) -> pd.DataFrame:
    tracked = df.copy()
    if is_synthetic:
        tracked["Data_Source"] = "Synthetic_Augmented"
        tracked["Synthetic_ID"] = [
            f"SYN_{str(crop).replace(' ', '_').upper()}_{i:05d}"
            for i, crop in enumerate(tracked["Crop_Type"], start=1)
        ]
    else:
        tracked["Data_Source"] = "Original"
        tracked["Synthetic_ID"] = [f"ORIG_{idx:05d}" for idx in range(len(tracked))]
    return tracked


def validate_boundary_constraints(df: pd.DataFrame) -> Dict[str, int]:
    violations = {}
    for col, (lo, hi) in BOUNDARY_RULES.items():
        bad = df[col].lt(lo) | df[col].gt(hi)
        violations[col] = int(bad.sum())
    return violations


def validate_label_logic(df: pd.DataFrame) -> List[str]:
    violations = []
    rain_pump = df[(df["Rain_Detected"] == 1) & (df["Pump_Action"] == 1)]
    if not rain_pump.empty:
        violations.append(f"Rain_Detected == 1 with Pump_Action == 1: {len(rain_pump)} rows")

    saturated_pump = df[(df["Condition_Label"] == "Saturated") & (df["Pump_Action"] == 1)]
    if not saturated_pump.empty:
        violations.append(f"Condition_Label == Saturated with Pump_Action == 1: {len(saturated_pump)} rows")

    return violations


def compute_ks_checks(original_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    sample_size = min(600, len(original_df), len(synthetic_df))
    if sample_size < 2:
        raise ValueError("Unable to compute KS checks with an insufficient sample size.")
    for column in NUMERIC_COLUMNS:
        original_sample = original_df[column].sample(n=sample_size, random_state=42).to_numpy()
        synthetic_sample = synthetic_df[column].sample(n=sample_size, random_state=42).to_numpy()
        statistic, p_value = ks_2samp(original_sample, synthetic_sample)
        result[column] = {"statistic": float(statistic), "p_value": float(p_value)}
    return result


def summarize_report(
    original_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    extended_df: pd.DataFrame,
    ks_results: Dict[str, Dict[str, float]],
    boundary_violations: Dict[str, int],
) -> str:
    orig_crop_counts = original_df["Crop_Type"].value_counts().sort_index()
    synth_crop_counts = synthetic_df["Crop_Type"].value_counts().sort_index()
    all_crops = sorted(set(orig_crop_counts.index) | set(synth_crop_counts.index))

    condition_shift = (
        synthetic_df["Condition_Label"].value_counts().reindex(CONDITION_ORDER, fill_value=0)
        - original_df["Condition_Label"].value_counts().reindex(CONDITION_ORDER, fill_value=0)
    )

    lines: List[str] = []
    lines.append("SMART FARMING DATASET EXPANSION REPORT")
    lines.append("=" * 80)
    lines.append(f"Original rows: {len(original_df)}")
    lines.append(f"Synthetic rows: {len(synthetic_df)}")
    lines.append(f"Extended rows: {len(extended_df)}")
    lines.append("")
    lines.append("Target row count per crop:")
    for crop in all_crops:
        orig_count = int(orig_crop_counts.get(crop, 0))
        synth_count = int(synth_crop_counts.get(crop, 0))
        lines.append(f"  - {crop}: Original={orig_count}, Synthetic={synth_count}, Delta={synth_count - orig_count}")
    lines.append("")
    lines.append("Condition distribution delta (Synthetic - Original):")
    for cond in CONDITION_ORDER:
        delta = int(condition_shift.get(cond, 0))
        lines.append(f"  - {cond}: {delta}")
    lines.append("")
    lines.append("Kolmogorov-Smirnov test (original vs synthetic):")
    for col in NUMERIC_COLUMNS:
        p_value = ks_results[col]["p_value"]
        lines.append(f"  - {col}: statistic={ks_results[col]['statistic']:.6f}, p_value={p_value:.6f}")
    lines.append("")
    lines.append("Boundary validation:")
    for col, violations in boundary_violations.items():
        lines.append(f"  - {col}: violations={violations}")
    lines.append("")
    lines.append("Label contradiction check:")
    contradiction_violations = validate_label_logic(extended_df)
    if contradiction_violations:
        lines.extend(f"  - {item}" for item in contradiction_violations)
    else:
        lines.append("  - No contradictions detected.")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    original_df = load_dataset(DATA_PATH)
    OUTPUT_XLSX_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    allocations = build_stratum_allocation(original_df, args.target_rows)
    synthetic_df = generate_synthetic_rows(original_df, allocations, rng)

    if synthetic_df.empty:
        raise ValueError("Synthetic generation produced no rows. Check stratum allocation or dataset contents.")

    original_with_tracking = add_tracking_columns(original_df, is_synthetic=False)
    synthetic_with_tracking = add_tracking_columns(synthetic_df, is_synthetic=True)
    extended_df = pd.concat([original_with_tracking, synthetic_with_tracking], ignore_index=True)

    # Final placement of tracking columns for export.
    extended_df = extended_df[ORIGINAL_COLUMNS + ["Data_Source", "Synthetic_ID"]]

    ks_results = compute_ks_checks(original_df, synthetic_df)
    boundary_violations = validate_boundary_constraints(extended_df)
    contradiction_violations = validate_label_logic(extended_df)
    if any(value > 0 for value in boundary_violations.values()):
        raise ValueError(f"Boundary enforcement failed: {boundary_violations}")
    if contradiction_violations:
        raise ValueError(f"Label contradictions detected: {contradiction_violations}")

    if any(result["p_value"] <= 0.05 for result in ks_results.values()):
        raise ValueError(f"KS verification failed for at least one numerical feature: {ks_results}")

    extended_df.to_excel(OUTPUT_XLSX_PATH, index=False)
    extended_df.to_csv(OUTPUT_CSV_PATH, index=False)

    report_text = summarize_report(original_df, synthetic_df, extended_df, ks_results, boundary_violations)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nSaved augmented dataset to: {OUTPUT_XLSX_PATH}")
    print(f"Saved CSV mirror to: {OUTPUT_CSV_PATH}")
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
