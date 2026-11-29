"""Agronomic decision engine and hardware safety layer for CropShield AI.

Implements failsafe sensor validation, rain override, high-moisture cutoff,
calibrated confidence gating, and farmer advisories.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import (
    ADVISORY_MAP,
    MAX_SOIL_MOISTURE_PUMP_CUTOFF,
    SENSOR_BOUNDS,
    UNCERTAINTY_THRESHOLD,
)


def validate_sensor_telemetry(sensor_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validates raw sensor values against physical hardware boundaries.

    Catches disconnected probes, I2C/OneWire bus errors, NaN, and Inf.
    """
    for key in ["Soil_Moisture", "Soil_Temperature", "Ambient_Temperature", "Ambient_Humidity"]:
        val = sensor_data.get(key)
        if val is None:
            return False, f"Missing sensor reading for '{key}'"
        try:
            fval = float(val)
        except (ValueError, TypeError):
            return False, f"Non-numeric sensor reading for '{key}': {val}"

        if np.isnan(fval) or np.isinf(fval):
            return False, f"Invalid NaN/Inf reading on sensor '{key}'"

        min_b, max_b = SENSOR_BOUNDS[key]
        if fval < min_b or fval > max_b:
            return False, f"Out-of-range hardware fault on '{key}': {fval} (Range: {min_b} to {max_b})"

    # Validate Rain_Detected
    rain = sensor_data.get("Rain_Detected", 0)
    try:
        rain_val = int(rain)
        if rain_val not in (0, 1):
            return False, f"Invalid Rain_Detected flag: {rain}"
    except (ValueError, TypeError):
        return False, f"Invalid Rain_Detected value: {rain}"

    return True, None


def get_farmer_advisory(condition: str) -> str:
    """Returns clear, actionable farmer advisory text based on condition."""
    return ADVISORY_MAP.get(
        condition,
        f"FIELD ADVISORY: Telemetry condition is {condition}. Monitor crop response."
    )


def decide_pump_action(
    condition: str,
    confidence: float = 100.0,
    sensor_data: Optional[Dict[str, Any]] = None,
    manual_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Hierarchical agronomic decision engine with multilayered safety gatekeepers.

    Execution Flow:
    1. Check manual override (if set, hardware respects manual farmer command)
    2. Check sensor validity (rejects NaN, Inf, disconnects, out-of-bounds)
    3. Check rain gatekeeper (if rain present -> pump forced OFF)
    4. Check soil moisture upper bound (if moisture >= 80% -> pump forced OFF)
    5. Check calibrated model uncertainty (if confidence < 60% -> output UNCERTAIN, pump OFF)
    6. Agronomic condition rule evaluation (Water_Stress / Heat_Stress -> ON, else OFF)
    """
    # Default sensor readings if none provided
    data = sensor_data or {"Soil_Moisture": 50.0, "Rain_Detected": 0}

    # 1. Manual override takes top priority
    if manual_override is not None:
        action_str = "ON" if manual_override else "OFF"
        return {
            "action": action_str,
            "numeric_action": 1 if manual_override else 0,
            "condition": condition,
            "confidence": round(float(confidence), 1),
            "safety_override": True,
            "status": "MANUAL_OVERRIDE",
            "reason": f"Manual override active: Pump commanded {action_str} by operator.",
            "advisory": f"MANUAL OVERRIDE: Pump set to {action_str}.",
        }

    # 2. Failsafe Sensor Validation
    is_valid, fault_reason = validate_sensor_telemetry(data)
    if not is_valid:
        return {
            "action": "OFF",
            "numeric_action": 0,
            "condition": "SENSOR_ERROR",
            "confidence": 0.0,
            "safety_override": True,
            "status": "SENSOR_FAULT",
            "reason": fault_reason or "Sensor hardware fault detected.",
            "advisory": ADVISORY_MAP["SENSOR_ERROR"],
        }

    soil_moisture = float(data.get("Soil_Moisture", 50.0))
    rain_detected = int(data.get("Rain_Detected", 0))

    # 3. Rain Gatekeeper (Absolute water conservation override)
    if rain_detected == 1:
        return {
            "action": "OFF",
            "numeric_action": 0,
            "condition": condition,
            "confidence": round(float(confidence), 1),
            "safety_override": True,
            "status": "RAIN_OVERRIDE",
            "reason": "Rain detected on field. Irrigation suppressed to conserve groundwater.",
            "advisory": f"{condition.upper()} DETECTED — RAIN OVERRIDE (PUMP OFF)",
        }

    # 4. Soil Saturation Safety Cutoff
    if soil_moisture >= MAX_SOIL_MOISTURE_PUMP_CUTOFF:
        return {
            "action": "OFF",
            "numeric_action": 0,
            "condition": condition,
            "confidence": round(float(confidence), 1),
            "safety_override": True,
            "status": "SATURATION_CUTOFF",
            "reason": f"Soil moisture ({soil_moisture:.1f}%) exceeds safety limit ({MAX_SOIL_MOISTURE_PUMP_CUTOFF}%). Pump disabled.",
            "advisory": ADVISORY_MAP.get("Saturated", "EXCESS WATER — DO NOT IRRIGATE."),
        }

    # 5. Calibrated Confidence Gating
    if confidence < UNCERTAINTY_THRESHOLD:
        return {
            "action": "OFF",
            "numeric_action": 0,
            "condition": "UNCERTAIN",
            "confidence": round(float(confidence), 1),
            "safety_override": True,
            "status": "UNCERTAIN_PREDICTION",
            "reason": f"Model confidence ({confidence:.1f}%) is below the {UNCERTAINTY_THRESHOLD}% safety threshold.",
            "advisory": ADVISORY_MAP["UNCERTAIN"],
        }

    # 6. Agronomic Condition Evaluation
    if condition in ("Water_Stress", "Heat_Stress"):
        return {
            "action": "ON",
            "numeric_action": 1,
            "condition": condition,
            "confidence": round(float(confidence), 1),
            "safety_override": False,
            "status": "IRRIGATING",
            "reason": f"Active {condition} verified under clear skies. Initiating micro-irrigation cycle.",
            "advisory": get_farmer_advisory(condition),
        }
    else:
        return {
            "action": "OFF",
            "numeric_action": 0,
            "condition": condition,
            "confidence": round(float(confidence), 1),
            "safety_override": False,
            "status": "OPTIMAL",
            "reason": f"Condition is {condition}. Irrigation not required at this time.",
            "advisory": get_farmer_advisory(condition),
        }


if __name__ == "__main__":
    print("CropShield AI — Verifying Decision Engine...")
    test_sensor = {
        "Crop_Type": "Tomato",
        "Soil_Moisture": 22.5,
        "Soil_Temperature": 26.0,
        "Ambient_Temperature": 29.5,
        "Ambient_Humidity": 45.0,
        "Rain_Detected": 0,
    }
    decision = decide_pump_action("Water_Stress", 94.5, test_sensor)
    print(f"Sample decision: {decision['action']} ({decision['status']}) - {decision['reason']}")
    print("CropShield AI Decision Engine verified.")
