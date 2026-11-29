"""Manual testing interface for CropShield AI providing interactive CLI and field scenarios."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CROP_TO_INDEX, INDEX_TO_CROP
from src.predict import display_prediction_terminal, predict_sensor_data

PRESET_SCENARIOS = [
    {
        "name": "Scenario 1: Water Stress Field (Low soil moisture, high ambient temp, clear sky)",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 16.5,
            "Soil_Temperature": 32.0,
            "Ambient_Temperature": 37.0,
            "Ambient_Humidity": 38.0,
            "Rain_Detected": 0,
        },
    },
    {
        "name": "Scenario 2: Normal Optimal Field (Optimal moisture and temperature parameters)",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 55.0,
            "Soil_Temperature": 24.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 62.0,
            "Rain_Detected": 0,
        },
    },
    {
        "name": "Scenario 3: Severe Heat Stress (Elevated soil and air temperatures, no rain)",
        "data": {
            "Crop_Type": "Maize",
            "Soil_Moisture": 28.0,
            "Soil_Temperature": 41.5,
            "Ambient_Temperature": 44.0,
            "Ambient_Humidity": 22.0,
            "Rain_Detected": 0,
        },
    },
    {
        "name": "Scenario 4: Rain Failsafe Override (Low moisture but active precipitation -> Pump must be OFF)",
        "data": {
            "Crop_Type": "Groundnut",
            "Soil_Moisture": 18.0,
            "Soil_Temperature": 28.0,
            "Ambient_Temperature": 29.0,
            "Ambient_Humidity": 85.0,
            "Rain_Detected": 1,
        },
    },
    {
        "name": "Scenario 5: High Moisture Safety Cutoff (Waterlogged soil >= 80% -> Pump must be OFF)",
        "data": {
            "Crop_Type": "Rice",
            "Soil_Moisture": 88.5,
            "Soil_Temperature": 26.0,
            "Ambient_Temperature": 28.0,
            "Ambient_Humidity": 90.0,
            "Rain_Detected": 0,
        },
    },
    {
        "name": "Scenario 6: Hardware Sensor Fault (Out of range / NaN reading)",
        "data": {
            "Crop_Type": "Wheat",
            "Soil_Moisture": 105.0,  # Invalid reading
            "Soil_Temperature": 25.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 60.0,
            "Rain_Detected": 0,
        },
    },
]


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def run_interactive_prompt():
    """Interactively prompts user for the 6 agricultural sensor features."""
    print("=" * 60)
    print("CROPSHIELD AI - MANUAL 6-FEATURE SENSOR PROMPT")
    print("=" * 60)
    print("Available crops (or enter 0-19):")
    crops_preview = ", ".join([f"{idx}:{name}" for name, idx in sorted(CROP_TO_INDEX.items(), key=lambda x: x[1])])
    print(crops_preview)
    print("-" * 60)

    def get_input(prompt_text, default_val, cast_func=float):
        val = input(f"{prompt_text} [{default_val}]: ").strip()
        if not val:
            return default_val
        try:
            return cast_func(val)
        except Exception:
            print(f"Invalid entry. Using default: {default_val}")
            return default_val

    crop_in = get_input("Select Crop Name or Index", "Tomato", cast_func=str)
    if crop_in.isdigit():
        crop_name = INDEX_TO_CROP.get(int(crop_in), "Tomato")
    else:
        crop_name = crop_in.capitalize() if crop_in.capitalize() in CROP_TO_INDEX else "Tomato"

    soil_moisture = get_input("Soil Moisture (0 - 100 %)", 22.5)
    soil_temp = get_input("Soil Temperature (°C)", 30.0)
    amb_temp = get_input("Ambient Temperature (°C)", 35.0)
    amb_hum = get_input("Ambient Humidity (0 - 100 %)", 45.0)
    rain = get_input("Rain Detected (0=No, 1=Yes)", 0, cast_func=int)

    sensor_data = {
        "Crop_Type": crop_name,
        "Soil_Moisture": soil_moisture,
        "Soil_Temperature": soil_temp,
        "Ambient_Temperature": amb_temp,
        "Ambient_Humidity": amb_hum,
        "Rain_Detected": rain,
    }

    result = predict_sensor_data(sensor_data)
    display_prediction_terminal(result, sensor_data)


def run_scenarios():
    """Runs all automated preset scenarios to demonstrate safety and AI logic."""
    print("=" * 70)
    print("RUNNING ALL CROPSHIELD AI TEST SCENARIOS")
    print("=" * 70)

    for sc in PRESET_SCENARIOS:
        print(f"\n>>> Running: {sc['name']}")
        result = predict_sensor_data(sc["data"])
        display_prediction_terminal(result, sc["data"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CropShield AI Manual Prediction Utility")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI entry")
    parser.add_argument("--scenarios", action="store_true", help="Run preset field scenarios")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_prompt()
    else:
        run_scenarios()