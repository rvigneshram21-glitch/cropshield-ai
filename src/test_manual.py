from predict import (
    predict_farm_condition,
    display_result,
)


TEST_CASES = [
    {
        "name": "Dry Field",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 18.0,
            "Soil_Temperature": 30.0,
            "Ambient_Temperature": 35.0,
            "Ambient_Humidity": 42.0,
            "Rain_Detected": 0,
            "Nitrogen": 40.0,
            "Phosphorus": 35.0,
            "Potassium": 120.0,
            "Light_Lux": 70000.0,
        },
    },

    {
        "name": "Normal Field",
        "data": {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 60.0,
            "Soil_Temperature": 25.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 65.0,
            "Rain_Detected": 0,
            "Nitrogen": 70.0,
            "Phosphorus": 40.0,
            "Potassium": 150.0,
            "Light_Lux": 45000.0,
        },
    },

    {
        "name": "Rainy Field",
        "data": {
            "Crop_Type": "Rice",
            "Soil_Moisture": 90.0,
            "Soil_Temperature": 26.0,
            "Ambient_Temperature": 28.0,
            "Ambient_Humidity": 90.0,
            "Rain_Detected": 1,
            "Nitrogen": 70.0,
            "Phosphorus": 40.0,
            "Potassium": 150.0,
            "Light_Lux": 20000.0,
        },
    },

    {
        "name": "Hot Field",
        "data": {
            "Crop_Type": "Millet",
            "Soil_Moisture": 30.0,
            "Soil_Temperature": 35.0,
            "Ambient_Temperature": 41.0,
            "Ambient_Humidity": 25.0,
            "Rain_Detected": 0,
            "Nitrogen": 65.0,
            "Phosphorus": 40.0,
            "Potassium": 130.0,
            "Light_Lux": 90000.0,
        },
    },

    {
        "name": "Nutrient Deficiency",
        "data": {
            "Crop_Type": "Wheat",
            "Soil_Moisture": 55.0,
            "Soil_Temperature": 25.0,
            "Ambient_Temperature": 28.0,
            "Ambient_Humidity": 60.0,
            "Rain_Detected": 0,
            "Nitrogen": 10.0,
            "Phosphorus": 8.0,
            "Potassium": 20.0,
            "Light_Lux": 40000.0,
        },
    },
]


def main():
    print("\n")
    print("=" * 70)
    print("AUTOMATED SMART FARMING MODEL TEST")
    print("=" * 70)

    for test_case in TEST_CASES:
        print(
            f"\n\nTEST CASE: {test_case['name']}"
        )

        result = predict_farm_condition(
            test_case["data"]
        )

        display_result(
            test_case["data"],
            result,
        )


if __name__ == "__main__":
    main()