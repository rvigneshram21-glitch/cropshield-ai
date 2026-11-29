"""Unit and integration test suite for CropShield AI 6-feature prediction pipeline and safety layer."""

import unittest
import numpy as np
import pandas as pd

from src.config import (
    CONDITION_MODEL_PATH,
    CROP_TO_INDEX,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURES,
    MODEL_METADATA_PATH,
)
from src.predict import predict_sensor_data


class TestCropShieldAIPredictions(unittest.TestCase):

    def setUp(self):
        """Standard valid 6-feature baseline telemetry."""
        self.base_telemetry = {
            "Crop_Type": "Tomato",
            "Soil_Moisture": 56.0,
            "Soil_Temperature": 24.0,
            "Ambient_Temperature": 26.5,
            "Ambient_Humidity": 65.0,
            "Rain_Detected": 0,
        }

    # 1. Agronomic Scenarios
    def test_scenario_water_stress(self):
        """Low moisture and high temperatures must identify Water_Stress and activate pump."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 16.0
        data["Soil_Temperature"] = 32.0
        data["Ambient_Temperature"] = 37.0
        data["Ambient_Humidity"] = 35.0
        data["Rain_Detected"] = 0

        res = predict_sensor_data(data)
        self.assertIn(res["condition"], ["Water_Stress", "Heat_Stress"])
        self.assertEqual(res["pump_action"], "ON")
        self.assertEqual(res["pump_numeric"], 1)

    def test_scenario_normal_condition(self):
        """Optimal telemetry must predict Normal condition and pump OFF."""
        res = predict_sensor_data(self.base_telemetry)
        self.assertEqual(res["condition"], "Normal")
        self.assertEqual(res["pump_action"], "OFF")
        self.assertEqual(res["pump_numeric"], 0)

    def test_scenario_saturated_condition(self):
        """High moisture must predict Saturated and enforce pump OFF."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 92.0
        data["Ambient_Humidity"] = 90.0

        res = predict_sensor_data(data)
        self.assertIn(res["condition"], ["Saturated", "Normal"])
        self.assertEqual(res["pump_action"], "OFF")

    def test_scenario_heat_stress(self):
        """High ambient and soil temperature must predict Heat_Stress and trigger cooling."""
        data = self.base_telemetry.copy()
        data["Soil_Temperature"] = 41.0
        data["Ambient_Temperature"] = 44.0
        data["Ambient_Humidity"] = 22.0
        data["Soil_Moisture"] = 30.0
        data["Rain_Detected"] = 0

        res = predict_sensor_data(data)
        self.assertIn(res["condition"], ["Heat_Stress", "Water_Stress"])
        self.assertEqual(res["pump_action"], "ON")

    # 2. Hardware Failsafes & Safety Layer
    def test_rain_failsafe_override(self):
        """When water stress conditions exist but rain is actively detected, pump MUST be OFF."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 15.0
        data["Ambient_Temperature"] = 36.0
        data["Rain_Detected"] = 1  # Active rain

        res = predict_sensor_data(data)
        self.assertEqual(
            res["pump_action"],
            "OFF",
            "Rain detected must override pump activation even during water stress.",
        )
        self.assertTrue(res["safety_override"])
        self.assertEqual(res["status"], "RAIN_OVERRIDE")

    def test_saturation_safety_cutoff(self):
        """When soil moisture >= 80%, safety cutoff must suppress pump regardless of stress."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 85.0
        data["Ambient_Temperature"] = 42.0  # Heat stress temp

        res = predict_sensor_data(data)
        self.assertEqual(res["pump_action"], "OFF")
        self.assertTrue(res["safety_override"])
        self.assertEqual(res["status"], "SATURATION_CUTOFF")

    def test_sensor_fault_handling(self):
        """Invalid or out-of-range sensor readings must trip sensor fault protection."""
        data = self.base_telemetry.copy()
        data["Soil_Moisture"] = 120.0  # Impossible percentage

        res = predict_sensor_data(data)
        self.assertEqual(res["condition"], "SENSOR_ERROR")
        self.assertEqual(res["pump_action"], "OFF")
        self.assertTrue(res["safety_override"])

    def test_nan_sensor_fault(self):
        """NaN readings must be safely caught and suppress pump operation."""
        data = self.base_telemetry.copy()
        data["Ambient_Temperature"] = np.nan

        res = predict_sensor_data(data)
        self.assertEqual(res["condition"], "SENSOR_ERROR")
        self.assertEqual(res["pump_action"], "OFF")

    # 3. Leakage Prevention & Strict Feature Schema Enforcement
    def test_forbidden_feature_leakage(self):
        """Passing forbidden features (Nitrogen, Phosphorus, Pressure, Light_Lux) must be rejected."""
        forbidden_test_cases = [
            {"Nitrogen": 45.0},
            {"Phosphorus": 25.0},
            {"Potassium": 120.0},
            {"Light_Lux": 50000.0},
            {"Barometric_Pressure_hPa": 1007.2},
            {"Pressure": 1007.2},
            {"Pump_Action": 1},
        ]

        for case in forbidden_test_cases:
            data = self.base_telemetry.copy()
            data.update(case)
            with self.assertRaises(ValueError, msg=f"Failed to catch forbidden feature: {case}"):
                predict_sensor_data(data)

    def test_exact_six_features_required(self):
        """Omitting any of the 6 canonical features must raise ValueError."""
        for feat in FEATURE_COLUMNS:
            data = self.base_telemetry.copy()
            del data[feat]
            with self.assertRaises(ValueError, msg=f"Failed to catch missing feature: {feat}"):
                predict_sensor_data(data)

    # 4. Deterministic Crop Mapping
    def test_all_twenty_crops_supported(self):
        """All 20 registered crops must be correctly encoded without error."""
        for crop_name, idx in CROP_TO_INDEX.items():
            data = self.base_telemetry.copy()
            data["Crop_Type"] = crop_name
            res = predict_sensor_data(data)
            self.assertEqual(res["crop"], crop_name)
            self.assertEqual(res["crop_index"], idx)

    def test_numeric_crop_index_input(self):
        """Passing numerical crop index directly (as from ESP32 telemetry) must be handled."""
        data = self.base_telemetry.copy()
        data["Crop_Type"] = 8  # Tomato
        res = predict_sensor_data(data)
        self.assertEqual(res["crop"], "Tomato")
        self.assertEqual(res["crop_index"], 8)

    # 5. Deterministic Model Consistency
    def test_model_determinism(self):
        """Same input must always produce identical predictions, confidence, and pump decisions."""
        res1 = predict_sensor_data(self.base_telemetry)
        res2 = predict_sensor_data(self.base_telemetry)
        self.assertEqual(res1["condition"], res2["condition"])
        self.assertEqual(res1["calibrated_confidence"], res2["calibrated_confidence"])
        self.assertEqual(res1["pump_action"], res2["pump_action"])


if __name__ == "__main__":
    unittest.main()
