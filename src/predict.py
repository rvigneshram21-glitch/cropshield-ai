"""Inference module providing reusable hardware-ready predictions and terminal display."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CANDIDATE_MODEL_DIR,
    CONDITION_MODEL_PATH,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    PUMP_MODEL_PATH,
)
from src.decision_engine import decide_pump_action, get_farmer_advisory
from src.preprocessing import validate_input_features


def load_production_models() -> Tuple[Any, Optional[Any], Dict[str, Any]]:
    """Loads trained condition model, pump model, and metadata."""
    if not CONDITION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Condition model not found at: {CONDITION_MODEL_PATH}. "
            f"Please run `python run_pipeline.py` first."
        )

    condition_model = joblib.load(CONDITION_MODEL_PATH)
    pump_model = joblib.load(PUMP_MODEL_PATH) if PUMP_MODEL_PATH.exists() else None

    metadata = {}
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return condition_model, pump_model, metadata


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


def predict_sensor_data(sensor_data: Dict[str, Any]) -> Dict[str, Any]:
    """Core hardware-ready prediction API.

    Accepts sensor telemetry dictionary with all 10 features, evaluates models, applies
    safety gatekeeper, and returns structured data.
    """
    # Verify required keys
    keys = set(sensor_data.keys())
    missing = [c for c in FEATURE_COLUMNS if c not in keys]
    if missing:
        raise ValueError(f"Missing required sensor features: {missing}. Expected: {FEATURE_COLUMNS}")

    # Build single-row DataFrame
    input_df = pd.DataFrame([sensor_data])[FEATURE_COLUMNS]
    validate_input_features(input_df)

    # Load production artifacts
    condition_model, pump_model, metadata = load_production_models()
    candidate_models = load_candidate_models()
    if not candidate_models:
        candidate_models = {"Selected Model": condition_model}

    selected_model_name = metadata.get("model_name", "Condition Model")

    # Evaluate candidate models
    candidate_preds = {}
    for name, model in candidate_models.items():
        try:
            pred = model.predict(input_df)[0]
            candidate_preds[name] = str(pred)
        except Exception:
            candidate_preds[name] = "Error"

    # Selected condition model prediction
    condition_pred = str(condition_model.predict(input_df)[0])
    condition_confidence = 95.0
    if hasattr(condition_model, "predict_proba"):
        probs = condition_model.predict_proba(input_df)[0]
        condition_confidence = round(float(np.max(probs) * 100), 2)

    # Model agreement
    total_cand = len(candidate_preds)
    agree_count = sum(1 for p in candidate_preds.values() if p == condition_pred)
    agreement_ratio = f"{agree_count} / {total_cand}"
    agreement_level = "HIGH" if (agree_count / max(1, total_cand)) >= 0.70 else "LOW"

    # Pump evaluation: Combine direct ML pump prediction with Decision/Safety engine
    pump_decision = decide_pump_action(condition_pred, sensor_data)
    pump_action = pump_decision["action"]
    numeric_pump = pump_decision["numeric_action"]
    pump_confidence = pump_decision.get("confidence", 95.0)

    if pump_model is not None and hasattr(pump_model, "predict_proba"):
        try:
            p_probs = pump_model.predict_proba(input_df)[0]
            pump_confidence = round(float(np.max(p_probs) * 100), 2)
        except Exception:
            pass

    # Farmer advisory
    advisory = get_farmer_advisory(condition_pred)

    return {
        "condition": condition_pred,
        "condition_confidence": condition_confidence,
        "pump_action": pump_action,
        "numeric_pump_action": numeric_pump,
        "pump_confidence": pump_confidence,
        "selected_model": selected_model_name,
        "model_agreement": agreement_ratio,
        "agreement_level": agreement_level,
        "advisory": advisory,
        "safety_override": pump_decision.get("safety_override", False),
        "safety_reason": pump_decision.get("reason", ""),
        "candidate_predictions": candidate_preds,
    }


def display_prediction_terminal(sensor_data: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Displays formatted terminal block matching Section 1 & Section 27."""
    print("=" * 60)
    print("             SMART FARMING ASSISTANT")
    print("=" * 60)
    print("\nSensor Input")
    print("-" * 60)
    print(f"{'Crop Type':<22} : {sensor_data['Crop_Type']}")
    print(f"{'Soil Moisture':<22} : {float(sensor_data['Soil_Moisture']):.1f}")
    print(f"{'Soil Temperature':<22} : {float(sensor_data['Soil_Temperature']):.1f}")
    print(f"{'Ambient Temperature':<22} : {float(sensor_data['Ambient_Temperature']):.1f}")
    print(f"{'Ambient Humidity':<22} : {float(sensor_data['Ambient_Humidity']):.1f}")
    print(f"{'Rain Detected':<22} : {int(sensor_data['Rain_Detected'])}")
    print(f"{'Nitrogen':<22} : {float(sensor_data['Nitrogen']):.1f}")
    print(f"{'Phosphorus':<22} : {float(sensor_data['Phosphorus']):.1f}")
    print(f"{'Potassium':<22} : {float(sensor_data['Potassium']):.1f}")
    print(f"{'Light Lux':<22} : {float(sensor_data['Light_Lux']):.0f}")

    print("\nAI RESULT")
    print("-" * 60)
    print(f"{'Condition':<22} : {result['condition']}")
    print(f"{'Condition Confidence':<22} : {result['condition_confidence']:.2f}%")
    print()
    print(f"{'Pump Action':<22} : {result['pump_action']}")
    print(f"{'Pump Confidence':<22} : {result['pump_confidence']:.2f}%")
    print()
    print(f"{'Farmer Advisory':<22} : {result['advisory']}")
    if result.get("safety_override"):
        print(f"{'Safety Notice':<22} : {result['safety_reason']}")
    print("=" * 60)


def main():
    sample = {
        "Crop_Type": "Tomato",
        "Soil_Moisture": 18.5,
        "Soil_Temperature": 31.2,
        "Ambient_Temperature": 36.4,
        "Ambient_Humidity": 41.8,
        "Rain_Detected": 0,
        "Nitrogen": 42.0,
        "Phosphorus": 31.0,
        "Potassium": 117.0,
        "Light_Lux": 68000.0,
    }
    result = predict_sensor_data(sample)
    display_prediction_terminal(sample, result)


if __name__ == "__main__":
    main()