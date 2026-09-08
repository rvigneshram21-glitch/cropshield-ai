"""Unit and boundary tests for Smart Farming ML model predictions."""

import unittest
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from src.config import (
    CONDITION_MODEL_PATH,
    FEATURE_COLUMNS,
    PUMP_MODEL_PATH,
)
from src.predict import predict_sensor_data


class TestSmartFarmingPredictions(unittest.TestCase):

    def setUp(self):
        self.base_telemetry = {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 55.0,
            "Soil_Temperature": 25.0,
            "Ambient_Temperature": 27.0,
            "Ambient_Humidity": 65.0,
            "Rain_Detected": 0,
            "Nitrogen": 50.0,
            "Phosphorus": 35.0,
            "Potassium": 140.0,
            "Light_Lux": 50000.0,
        }

    # 1. Predefined Scenarios
    def test_scenario_water_stress(self):
        """Low moisture and high temperatures should identify Water_Stress and activate

        pump.
        """
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 14.0
        data["Ambient_Temperature"] = 37.0
        data["Ambient_Humidity"] = 35.0
        data["Rain_Detected"] = 0

        res = predict_sensor_data(data)
        self.assertIn(res["condition"], ["Water_Stress", "Heat_Stress"])
        self.assertEqual(res["pump_action"], "ON")
        self.assertEqual(res["numeric_pump_action"], 1)

    def test_scenario_normal_condition(self):
        """Optimal telemetry should predict Normal condition and pump OFF."""
        res = predict_sensor_data(self.base_telemetry)
        self.assertEqual(res["condition"], "Normal")
        self.assertEqual(res["pump_action"], "OFF")

    def test_scenario_saturated_condition(self):
        """High moisture should predict Saturated and enforce pump OFF."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 92.0
        data["Ambient_Humidity"] = 90.0

        res = predict_sensor_data(data)
        self.assertEqual(res["condition"], "Saturated")
        self.assertEqual(res["pump_action"], "OFF")

    def test_scenario_heat_stress(self):
        """High ambient and soil temperature should predict Heat_Stress."""
        data = self.base_telemetry.copy()
        data["Soil_Temperature"] = 40.0
        data["Ambient_Temperature"] = 44.0
        data["Ambient_Humidity"] = 22.0
        data["Soil_Moisture"] = 35.0
        data["Rain_Detected"] = 0

        res = predict_sensor_data(data)
        self.assertIn(res["condition"], ["Heat_Stress", "Water_Stress"])
        self.assertEqual(res["pump_action"], "ON")

    def test_scenario_nutrient_deficiency(self):
        """Extremely depleted NPK should detect Nutrient_Deficiency."""
        data = self.base_telemetry.copy()
        data["Nitrogen"] = 8.0
        data["Phosphorus"] = 6.0
        data["Potassium"] = 22.0

        res = predict_sensor_data(data)
        self.assertEqual(res["condition"], "Nutrient_Deficiency")
        self.assertEqual(res["pump_action"], "OFF")

    # 2. Borderline / Boundary Cases
    def test_borderline_moisture_with_rain_override(self):
        """When water stress occurs but rain is actively detected, pump MUST remain

        OFF.
        """
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 15.0
        data["Ambient_Temperature"] = 35.0
        data["Rain_Detected"] = 1  # Active rain

        res = predict_sensor_data(data)
        self.assertEqual(
            res["pump_action"],
            "OFF",
            "Rain detected must override pump activation even during stress.",
        )

    def test_borderline_moisture_saturation_safety_cutoff(self):
        """When moisture is >= 85%, safety layer must suppress pump regardless of

        condition.
        """
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 88.0

        res = predict_sensor_data(data)
        self.assertEqual(res["pump_action"], "OFF")

    # 3. Robustness & Preprocessing Edge Cases
    def test_missing_value_imputation(self):
        """Model must safely handle NaN/None sensor readings via median imputer."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = np.nan
        data["Nitrogen"] = None

        res = predict_sensor_data(data)
        self.assertIn("condition", res)
        self.assertIn(res["pump_action"], ["ON", "OFF"])

    def test_unseen_crop_category(self):
        """Unseen crop category must not crash the pipeline (handle_unknown='ignore')."""
        data = self.base_telemetry.copy()
        data["Crop_Type"] = "Exotic_Avocado_Hybrid"

        res = predict_sensor_data(data)
        self.assertIn("condition", res)
        self.assertIn(res["pump_action"], ["ON", "OFF"])

    # 4. Model Consistency
    def test_model_consistency(self):
        """Saved production model must produce deterministic output for identical

        inputs.
        """
        res1 = predict_sensor_data(self.base_telemetry)
        res2 = predict_sensor_data(self.base_telemetry)
        self.assertEqual(res1["condition"], res2["condition"])
        self.assertEqual(res1["pump_action"], res2["pump_action"])


if __name__ == "__main__":
    unittest.main()
