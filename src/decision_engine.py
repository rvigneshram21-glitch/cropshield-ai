"""Agronomic decision engine and hardware safety layer for smart irrigation control."""

from typing import Any, Dict, Optional, Tuple, Union
from src.config import ADVISORY_MAP


def evaluate_sensor_safety(sensor_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Inspects sensor readings for physical sensor anomalies or dangerous field

    conditions.
    """
    moisture = sensor_data.get("Soil_Moisture", 50.0)
    soil_temp = sensor_data.get("Soil_Temperature", 25.0)
    ambient_temp = sensor_data.get("Ambient_Temperature", 28.0)

    # 1. Soil saturation safety cutoff
    if moisture >= 85.0:
        return False, "SAFETY OVERRIDE: Soil moisture exceeds 85.0% threshold. Pump disabled to prevent flooding."

    # 2. Out-of-bounds sensor fault protection
    if moisture < 0.0 or moisture > 100.0:
        return False, f"SENSOR FAULT WARNING: Soil moisture reading {moisture}% is physically anomalous."

    if soil_temp > 55.0 or ambient_temp > 55.0:
        return False, "EXTREME HEAT FAULT: Sensor temperature exceeds safe operating parameters."

    return True, None


def decide_pump_action(
    condition: str,
    sensor_data: Union[Dict[str, Any], int, float, bool] = 0,
) -> Dict[str, Any]:
    """Evaluates crop condition and telemetry against agronomic rules and safety

    cutoffs.

    Accepts either a complete sensor dictionary or a direct Rain_Detected flag.
    """
    if isinstance(sensor_data, (int, float, bool)):
        sensor_dict = {"Rain_Detected": int(sensor_data), "Soil_Moisture": 50.0}
    elif isinstance(sensor_data, dict):
        sensor_dict = sensor_data
    else:
        sensor_dict = {"Rain_Detected": 0, "Soil_Moisture": 50.0}

    rain_flag = int(sensor_dict.get("Rain_Detected", 0)) == 1
    safe, fault_msg = evaluate_sensor_safety(sensor_dict)


    if condition in ("Water_Stress", "Heat_Stress"):
        if rain_flag:
            return {
                "action": "OFF",
                "numeric_action": 0,
                "confidence": 98.5,
                "reason": f"Active {condition} detected, but rain is present. Irrigation suppressed to conserve water.",
                "safety_override": False,
            }
        elif not safe:
            return {
                "action": "OFF",
                "numeric_action": 0,
                "confidence": 99.0,
                "reason": fault_msg or "Safety cutoff triggered.",
                "safety_override": True,
            }
        else:
            return {
                "action": "ON",
                "numeric_action": 1,
                "confidence": 96.0,
                "reason": f"Active {condition} without rain. Irrigation cycle activated.",
                "safety_override": False,
            }
    elif condition == "Saturated":
        return {
            "action": "OFF",
            "numeric_action": 0,
            "confidence": 99.9,
            "reason": "Soil is saturated. Pump disabled to prevent root asphyxiation.",
            "safety_override": False,
        }
    elif condition == "Nutrient_Deficiency":
        return {
            "action": "OFF",
            "numeric_action": 0,
            "confidence": 95.0,
            "reason": "Nutrient deficiency detected. Soil fertilization needed, not water irrigation.",
            "safety_override": False,
        }
    else:  # Normal
        return {
            "action": "OFF",
            "numeric_action": 0,
            "confidence": 98.0,
            "reason": "Soil telemetry is within optimal agronomic parameters.",
            "safety_override": False,
        }


def get_farmer_advisory(condition: str) -> str:
    """Returns agricultural advisory for the detected condition."""
    return ADVISORY_MAP.get(condition, "MONITOR SOIL SENSORS REGULARLY")
