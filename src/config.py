from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories and file paths
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
CANDIDATE_MODEL_DIR = MODEL_DIR / "candidate_models"
REPORT_DIR = BASE_DIR / "reports"

# Datasets
ORIGINAL_DATA_PATH = DATA_DIR / "multi_crop_smart_farming_10k.xlsx"
AUGMENTED_DATA_PATH = DATA_DIR / "augmented_smart_farming_dataset.xlsx"
TEST_DATA_PATH = DATA_DIR / "test_dataset.xlsx"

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

# Complete 10-feature agricultural sensor suite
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

CATEGORICAL_FEATURES = ["Crop_Type"]
NUMERIC_FEATURES = [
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

# Targets
CONDITION_TARGET = "Condition_Label"
PUMP_TARGET = "Pump_Action"

# Metadata / Tracking columns
TRACKING_COLUMNS = ["Data_Source", "Synthetic_Record_ID", "Field_ID"]

# Modeling hyper-parameters & CV settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Farmer Advisory Mappings
ADVISORY_MAP = {
    "Water_Stress": "IRRIGATE NOW — Moisture levels critically depleted.",
    "Heat_Stress": "HEAT STRESS WARNING — Soil/ambient temp elevated. Irrigate or mist to cool crop.",
    "Nutrient_Deficiency": "NUTRIENT DEFICIENCY DETECTED — NPK levels below optimal threshold. Soil fertilization recommended.",
    "Saturated": "EXCESS WATER — DO NOT IRRIGATE. Ensure adequate field drainage.",
    "Normal": "NO IMMEDIATE ACTION REQUIRED — Environmental and soil telemetry are optimal.",
}