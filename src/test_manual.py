"""Manual terminal testing interface for entering sensor values or running field test cases."""

import argparse
import sys
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import display_prediction_terminal, predict_sensor_data

PRESET_SCENARIOS = [
    {
        "name": "Water Stress Field (Low moisture, High temp, No rain)",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 18.0,
            "Soil_Temperature": 31.0,
            "Ambient_Temperature": 36.5,
            "Ambient_Humidity": 40.0,
            "Rain_Detected": 0,
            "Nitrogen": 45.0,
            "Phosphorus": 30.0,
            "Potassium": 110.0,
            "Light_Lux": 70000.0,
        },
    },
    {
        "name": "Normal Field (Optimal conditions)",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 58.0,
            "Soil_Temperature": 24.0,
            "Ambient_Temperature": 26.5,
            "Ambient_Humidity": 65.0,
            "Rain_Detected": 0,
            "Nitrogen": 50.0,
            "Phosphorus": 35.0,
            "Potassium": 145.0,
            "Light_Lux": 45000.0,
        },
    },
    {
        "name": "Nutrient Deficiency Field (Low NPK, Normal environmental conditions)",
        "data": {
            "Crop_Type": "Wheat",
            "Soil_Moisture": 52.0,
            "Soil_Temperature": 25.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 60.0,
            "Rain_Detected": 0,
            "Nitrogen": 12.0,
            "Phosphorus": 8.0,
            "Potassium": 30.0,
            "Light_Lux": 50000.0,
        },
    },
    {
        "name": "Extreme Heat Stress Field (Very high soil & ambient temp)",
        "data": {
            "Crop_Type": "Millet",
            "Soil_Moisture": 30.0,
            "Soil_Temperature": 38.5,
            "Ambient_Temperature": 43.0,
            "Ambient_Humidity": 25.0,
            "Rain_Detected": 0,
            "Nitrogen": 40.0,
            "Phosphorus": 28.0,
            "Potassium": 120.0,
            "Light_Lux": 85000.0,
        },
    },
    {
        "name": "Saturated Soil with Precipitation (Excess water, Rain detected)",
        "data": {
            "Crop_Type": "Rice",
            "Soil_Moisture": 92.0,
            "Soil_Temperature": 24.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 90.0,
            "Rain_Detected": 1,
            "Nitrogen": 48.0,
            "Phosphorus": 32.0,
            "Potassium": 135.0,
            "Light_Lux": 25000.0,
        },
    },
]


def run_interactive_prompt():
    """Interactively prompts user for all 10 agricultural sensor features."""
    print("=" * 60)
    print("      MANUAL SENSOR ENTRY — SMART FARMING ASSISTANT")
    print("=" * 60)
    print("Enter field sensor telemetry below (or press Enter for default):")

    def get_input(prompt_text, default_val, cast_func=float):
        val = input(f"{prompt_text} [{default_val}]: ").strip()
        if not val:
            return default_val
        try:
            return cast_func(val)
        except Exception:
            return default_val

    crop_type = get_input("Crop Type (e.g. Tomato, Rice, Wheat)", "Tomato", str)
    soil_moisture = get_input("Soil Moisture (%)", 18.5)
    soil_temp = get_input("Soil Temperature (°C)", 31.2)
    amb_temp = get_input("Ambient Temperature (°C)", 36.4)
    amb_humidity = get_input("Ambient Humidity (%)", 41.8)
    rain_detected = get_input("Rain Detected (0 or 1)", 0, int)
    nitrogen = get_input("Nitrogen (N)", 42.0)
    phosphorus = get_input("Phosphorus (P)", 31.0)
    potassium = get_input("Potassium (K)", 117.0)
    light_lux = get_input("Light Lux", 68000.0)

    sensor_data = {
        "Crop_Type": crop_type,
        "Soil_Moisture": soil_moisture,
        "Soil_Temperature": soil_temp,
        "Ambient_Temperature": amb_temp,
        "Ambient_Humidity": amb_humidity,
        "Rain_Detected": rain_detected,
        "Nitrogen": nitrogen,
        "Phosphorus": phosphorus,
        "Potassium": potassium,
        "Light_Lux": light_lux,
    }

    result = predict_sensor_data(sensor_data)
    display_prediction_terminal(sensor_data, result)


def run_batch_scenarios():
    """Runs through preset field scenarios non-interactively."""
    print("=" * 60)
    print("   AUTOMATED PRESET SCENARIO VERIFICATION")
    print("=" * 60)
    for sc in PRESET_SCENARIOS:
        print(f"\n>>> TESTING SCENARIO: {sc['name']}")
        result = predict_sensor_data(sc["data"])
        display_prediction_terminal(sc["data"], result)


def main():
    parser = argparse.ArgumentParser(description="Manual terminal testing for Smart Farming ML.")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run non-interactive preset field scenarios.",
    )
    args = parser.parse_args()

    if args.batch or not sys.stdin.isatty():
        run_batch_scenarios()
    else:
        run_interactive_prompt()


if __name__ == "__main__":
    main()