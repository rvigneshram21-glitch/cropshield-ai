from pathlib import Path
import sys

import joblib
import pandas as pd


# Allow imports from src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import MODEL_DIR


CONDITION_MODEL_PATH = (
    MODEL_DIR / "condition_model.joblib"
)

PUMP_MODEL_PATH = (
    MODEL_DIR / "pump_model.joblib"
)


FEATURE_COLUMNS = [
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
]


def load_models():
    if not CONDITION_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Condition model not found. "
            "Run training first."
        )

    if not PUMP_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Pump model not found. "
            "Run training first."
        )

    condition_model = joblib.load(
        CONDITION_MODEL_PATH
    )

    pump_model = joblib.load(
        PUMP_MODEL_PATH
    )

    return condition_model, pump_model


def predict_farm_condition(input_data):
    condition_model, pump_model = load_models()

    # Convert input dictionary to DataFrame
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_COLUMNS,
    )

    # Condition prediction
    condition_prediction = (
        condition_model.predict(input_df)[0]
    )

    condition_probabilities = (
        condition_model.predict_proba(input_df)[0]
    )

    condition_classes = (
        condition_model
        .named_steps["classifier"]
        .classes_
    )

    condition_confidence = (
        max(condition_probabilities) * 100
    )

    # Pump prediction
    pump_prediction = int(
        pump_model.predict(input_df)[0]
    )

    pump_probabilities = (
        pump_model.predict_proba(input_df)[0]
    )

    pump_classes = (
        pump_model
        .named_steps["classifier"]
        .classes_
    )

    pump_confidence = (
        max(pump_probabilities) * 100
    )

    return {
        "condition": condition_prediction,
        "condition_confidence": condition_confidence,
        "pump_action": pump_prediction,
        "pump_confidence": pump_confidence,
    }


def get_advisory(condition, pump_action):
    if pump_action == 1:
        return "IRRIGATE NOW"

    if condition == "Heat_Stress":
        return "HEAT STRESS WARNING"

    if condition == "Nutrient_Deficiency":
        return "NUTRIENT DEFICIENCY DETECTED"

    if condition == "Saturated":
        return "EXCESS WATER - DO NOT IRRIGATE"

    if condition == "Water_Stress":
        return "WATER STRESS DETECTED"

    return "NO IMMEDIATE ACTION REQUIRED"


def display_result(input_data, result):
    print("\n")
    print("=" * 60)
    print("        SMART FARMING ASSISTANT")
    print("=" * 60)

    print("\nINPUT SENSOR DATA")
    print("-" * 60)

    for key, value in input_data.items():
        print(
            f"{key:<25}: {value}"
        )

    print("\nAI RESULT")
    print("-" * 60)

    print(
        f"Condition       : "
        f"{result['condition']}"
    )

    print(
        f"Condition Conf. : "
        f"{result['condition_confidence']:.2f}%"
    )

    print(
        f"Pump Action     : "
        f"{'ON' if result['pump_action'] == 1 else 'OFF'}"
    )

    print(
        f"Pump Conf.      : "
        f"{result['pump_confidence']:.2f}%"
    )

    advisory = get_advisory(
        result["condition"],
        result["pump_action"],
    )

    print(
        f"\nFarmer Advisory : "
        f"{advisory}"
    )

    print("=" * 60)


def main():
    print("=" * 60)
    print("SMART FARMING MANUAL PREDICTION")
    print("=" * 60)

    print("\nEnter sensor values.\n")

    crop_type = input(
        "Crop Type: "
    ).strip()

    soil_moisture = float(
        input("Soil Moisture: ")
    )

    soil_temperature = float(
        input("Soil Temperature: ")
    )

    ambient_temperature = float(
        input("Ambient Temperature: ")
    )

    ambient_humidity = float(
        input("Ambient Humidity: ")
    )

    rain_detected = int(
        input(
            "Rain Detected (0 = No, 1 = Yes): "
        )
    )

    nitrogen = float(
        input("Nitrogen: ")
    )

    phosphorus = float(
        input("Phosphorus: ")
    )

    potassium = float(
        input("Potassium: ")
    )

    light_lux = float(
        input("Light Lux: ")
    )

    input_data = {
        "Crop_Type": crop_type,
        "Soil_Moisture": soil_moisture,
        "Soil_Temperature": soil_temperature,
        "Ambient_Temperature": ambient_temperature,
        "Ambient_Humidity": ambient_humidity,
        "Rain_Detected": rain_detected,
        "Nitrogen": nitrogen,
        "Phosphorus": phosphorus,
        "Potassium": potassium,
        "Light_Lux": light_lux,
    }

    result = predict_farm_condition(
        input_data
    )

    display_result(
        input_data,
        result,
    )


if __name__ == "__main__":
    main()