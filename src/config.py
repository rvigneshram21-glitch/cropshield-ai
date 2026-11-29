"""Central configuration for CropShield AI Machine Learning Pipeline.

Enforces strict 6-feature TinyML schema, deterministic crop encoding,
and hardware safety parameters.
"""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories and file paths
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
CANDIDATE_MODEL_DIR = MODEL_DIR / "candidate_models"
REPORT_DIR = BASE_DIR / "reports"
SCRIPTS_DIR = BASE_DIR / "scripts"

# Dataset file paths
# Primary 10k dataset with 20 crops and 4 core environmental conditions
ORIGINAL_DATA_PATH = DATA_DIR / "11zon_Optimized_EdgeAI_Farming_Dataset_10k.csv"
ORIGINAL_DATA_XLSX = DATA_DIR / "Optimized_EdgeAI_Farming_Dataset_10k.xlsx"
AUGMENTED_DATA_PATH = DATA_DIR / "augmented_smart_farming_dataset.csv"
TEST_DATA_PATH = DATA_DIR / "test_dataset.csv"
TEST_DATA_XLSX = DATA_DIR / "test_dataset.xlsx"

# Active training dataset
DATA_PATH = AUGMENTED_DATA_PATH

# Production model artifacts
CONDITION_MODEL_PATH = MODEL_DIR / "condition_model.joblib"
PUMP_MODEL_PATH = MODEL_DIR / "pump_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Create directories automatically
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CANDIDATE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# STRICT 6-FEATURE ML INPUT SPECIFICATION
# CANONICAL ORDER:
# 1. Crop_Type
# 2. Soil_Moisture
# 3. Soil_Temperature
# 4. Ambient_Temperature
# 5. Ambient_Humidity
# 6. Rain_Detected
# ==============================================================================
FEATURE_COLUMNS = [
    "Crop_Type",
    "Soil_Moisture",
    "Soil_Temperature",
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Rain_Detected",
]

CATEGORICAL_FEATURES = ["Crop_Type"]
NUMERIC_FEATURES = [
    "Soil_Moisture",
    "Soil_Temperature",
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Rain_Detected",
]

# Explicitly forbidden from ML feature vectors
FORBIDDEN_FEATURES = [
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Light_Lux",
    "Barometric_Pressure_hPa",
    "Pressure",
    "Atmospheric_Pressure",
    "Condition_Label",
    "Pump_Action",
]

# Targets
CONDITION_TARGET = "Condition_Label"
PUMP_TARGET = "Pump_Action"

# Metadata / Tracking columns
TRACKING_COLUMNS = ["Data_Source", "Synthetic_Record_ID", "Field_ID"]

# ==============================================================================
# DETERMINISTIC 20-CROP INDEX MAPPING (EXACT MATCH WITH ESP32-S3 FIRMWARE)
# ==============================================================================
CROP_TO_INDEX = {
    "Rice": 0,
    "Maize": 1,
    "Groundnut": 2,
    "Wheat": 3,
    "Sugarcane": 4,
    "Soybean": 5,
    "Cotton": 6,
    "Barley": 7,
    "Tomato": 8,
    "Potato": 9,
    "Banana": 10,
    "Mango": 11,
    "Apple": 12,
    "Grapes": 13,
    "Orange": 14,
    "Coffee": 15,
    "Tea": 16,
    "Papaya": 17,
    "Coconut": 18,
    "Rubber": 19,
}

INDEX_TO_CROP = {v: k for k, v in CROP_TO_INDEX.items()}

# Model Versioning
MODEL_VERSION = "CropShield-TinyML-v1.0"

# Hyperparameters & Validation
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Confidence & Calibration thresholds
UNCERTAINTY_THRESHOLD = 60.0  # If max calibrated probability < 60%, output UNCERTAIN
MAX_SOIL_MOISTURE_PUMP_CUTOFF = 80.0  # Above 80% soil moisture, pump must be OFF

# Agronomic physical sensor validation bounds
SENSOR_BOUNDS = {
    "Soil_Moisture": (0.0, 100.0),
    "Soil_Temperature": (-10.0, 60.0),
    "Ambient_Temperature": (-10.0, 60.0),
    "Ambient_Humidity": (0.0, 100.0),
    "Rain_Detected": (0, 1),
}

# Farmer Advisory Mappings
ADVISORY_MAP = {
    "Water_Stress": "IRRIGATE NOW — Moisture levels critically depleted.",
    "Heat_Stress": "HEAT STRESS WARNING — Elevated temperature. Cool crop or pulse irrigate.",
    "Saturated": "EXCESS WATER — DO NOT IRRIGATE. Ensure adequate field drainage.",
    "Normal": "NO IMMEDIATE ACTION REQUIRED — Environmental parameters are optimal.",
    "Nutrient_Deficiency": "NUTRIENT DEFICIENCY DETECTED — Soil fertilization recommended.",
    "UNCERTAIN": "CHECK FIELD CONDITIONS — AI confidence below safety threshold.",
    "SENSOR_ERROR": "SENSOR FAULT — Inspect physical sensor connections immediately.",
}