"""Inference module providing hardware-ready 6-feature predictions and diagnostics for CropShield AI."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CANDIDATE_MODEL_DIR,
    CONDITION_MODEL_PATH,
    CROP_TO_INDEX,
    FEATURE_COLUMNS,
    INDEX_TO_CROP,
    MODEL_METADATA_PATH,
)
from src.decision_engine import decide_pump_action
from src.preprocessing import validate_input_features


def load_production_models() -> Tuple[Any, Dict[str, Any]]:
    """Loads trained calibrated condition model and metadata."""
    if not CONDITION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Condition model not found at: {CONDITION_MODEL_PATH}. "
            f"Please run `python run_pipeline.py` first."
        )

    condition_model = joblib.load(CONDITION_MODEL_PATH)
    metadata = {}
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return condition_model, metadata


def load_candidate_models() -> Dict[str, Any]:
    """Loads all saved candidate model pipelines."""
    candidates = {}
    if CANDIDATE_MODEL_DIR.exists():
        for file in sorted(CANDIDATE_MODEL_DIR.glob("*.joblib")):
            clean_name = file.stem.replace("_", " ").title()
            if "Xgboost" in clean_name:
                clean_name = "XGBoost"
            try:
                candidates[clean_name] = joblib.load(file)
            except Exception:
                pass
    return candidates


def predict_sensor_data(
    sensor_data: Dict[str, Any],
    manual_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Core hardware-ready prediction API for CropShield AI.

    Accepts sensor telemetry dictionary with exactly the 6 allowed features:
    Crop_Type, Soil_Moisture, Soil_Temperature, Ambient_Temperature,
    Ambient_Humidity, Rain_Detected.

    Evaluates calibrated condition model, calculates candidate model agreement,
    applies the hardware safety layer, and returns structured results.
    """
    # Verify required keys
    keys = set(sensor_data.keys())
    from src.config import FORBIDDEN_FEATURES
    forbidden_present = [c for c in FORBIDDEN_FEATURES if c in keys]
    if forbidden_present:
        raise ValueError(
            f"LEAKAGE / FORBIDDEN FEATURE DETECTED: {forbidden_present} found in telemetry. "
            f"Model strictly accepts only the 6 canonical features."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in keys]
    if missing:
        raise ValueError(
            f"Missing required sensor features: {missing}. Expected 6 features: {FEATURE_COLUMNS}"
        )

    # Normalize Crop_Type if passed as numeric index
    crop_val = sensor_data["Crop_Type"]
    if isinstance(crop_val, (int, float, np.integer, np.floating)):
        crop_name = INDEX_TO_CROP.get(int(crop_val), "Unknown")
    else:
        crop_name = str(crop_val)

    # Build DataFrame matching feature order
    input_df = pd.DataFrame([{
        "Crop_Type": crop_name,
        "Soil_Moisture": float(sensor_data["Soil_Moisture"]),
        "Soil_Temperature": float(sensor_data["Soil_Temperature"]),
        "Ambient_Temperature": float(sensor_data["Ambient_Temperature"]),
        "Ambient_Humidity": float(sensor_data["Ambient_Humidity"]),
        "Rain_Detected": int(sensor_data["Rain_Detected"]),
    }])[FEATURE_COLUMNS]

    validate_input_features(input_df)

    # Load production artifacts
    condition_model, metadata = load_production_models()
    candidate_models = load_candidate_models()
    if not candidate_models:
        candidate_models = {"Selected Model": condition_model}

    selected_model_name = metadata.get("model_name", "Condition Model")

    # Evaluate candidate models for Model Agreement
    candidate_preds = {}
    for name, model in candidate_models.items():
        try:
            pred = model.predict(input_df)[0]
            candidate_preds[name] = str(pred)
        except Exception:
            candidate_preds[name] = "Error"

    # Primary condition model prediction & calibrated confidence
    raw_pred = str(condition_model.predict(input_df)[0])
    calibrated_confidence = 85.0
    prob_dist = {}

    if hasattr(condition_model, "predict_proba"):
        probs = condition_model.predict_proba(input_df)[0]
        classes = list(getattr(condition_model, "classes_", metadata.get("classes", [])))
        if classes:
            prob_dist = {str(c): round(float(p) * 100, 2) for c, p in zip(classes, probs)}
            calibrated_confidence = round(float(np.max(probs) * 100), 1)

    # Calculate model agreement (e.g. 4/5 models agree)
    total_candidates = len(candidate_preds)
    agreeing_candidates = sum(1 for p in candidate_preds.values() if p == raw_pred)
    model_agreement_str = f"{agreeing_candidates}/{total_candidates}"

    # Pass through hierarchical decision & safety layer
    decision = decide_pump_action(
        condition=raw_pred,
        confidence=calibrated_confidence,
        sensor_data=sensor_data,
        manual_override=manual_override,
    )

    final_condition = decision["condition"]

    return {
        "crop": crop_name,
        "crop_index": CROP_TO_INDEX.get(crop_name, 8),
        "condition": final_condition,
        "raw_condition": raw_pred,
        "calibrated_confidence": calibrated_confidence,
        "probability_distribution": prob_dist,
        "pump_action": decision["action"],
        "pump_numeric": decision["numeric_action"],
        "advisory": decision["advisory"],
        "reason": decision["reason"],
        "safety_override": decision["safety_override"],
        "status": decision["status"],
        "selected_model": selected_model_name,
        "candidate_predictions": candidate_preds,
        "model_agreement": model_agreement_str,
    }


import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def display_prediction_terminal(result: Dict[str, Any], sensor_data: Dict[str, Any]) -> None:
    """Renders formatted diagnostics to the terminal matching hardware serial output."""
    print("\n" + "=" * 60)
    print("CROPSHIELD AI - DIAGNOSTIC TELEMETRY REPORT")
    print("=" * 60)
    print(f"Crop              : {result['crop']} (Index: {result['crop_index']})")
    print(f"Soil Moisture     : {sensor_data['Soil_Moisture']:.1f} %")
    print(f"Soil Temperature  : {sensor_data['Soil_Temperature']:.1f} °C")
    print(f"Ambient Temp      : {sensor_data['Ambient_Temperature']:.1f} °C")
    print(f"Ambient Humidity  : {sensor_data['Ambient_Humidity']:.1f} %")
    rain_str = "YES (PRECIPITATION)" if int(sensor_data['Rain_Detected']) == 1 else "NO (CLEAR)"
    print(f"Rain Detected     : {rain_str}")

    print("-" * 60)
    print("AI PREDICTION & CALIBRATION")
    print("-" * 60)
    print(f"Selected Model    : {result['selected_model']}")
    print(f"Predicted Condition: {result['condition']}")
    print(f"Calibrated Confidence: {result['calibrated_confidence']:.1f}%")

    if result.get("probability_distribution"):
        probs_str = ", ".join([f"{k}: {v:.1f}%" for k, v in result["probability_distribution"].items()])
        print(f"Probabilities     : {probs_str}")

    print(f"Candidate Agreement: {result['model_agreement']}")
    for m, p in result.get("candidate_predictions", {}).items():
        print(f"  - {m:<20} : {p}")

    print("-" * 60)
    print("PUMP DECISION & SAFETY LAYER")
    print("-" * 60)
    print(f"Pump Action       : {result['pump_action']} ({result['status']})")
    print(f"Safety Override   : {'YES' if result['safety_override'] else 'NO'}")
    print(f"Decision Reason   : {result['reason']}")
    print(f"Farmer Advisory   : {result['advisory']}")
    print("=" * 60)