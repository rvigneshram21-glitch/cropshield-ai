from pathlib import Path


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Source datasets
ORIGINAL_DATA_PATH = BASE_DIR / "data" / "multi_crop_smart_farming_10k.xlsx"
AUGMENTED_DATA_PATH = BASE_DIR / "data" / "extended_smart_farming_dataset.xlsx"
AUGMENTED_CSV_PATH = BASE_DIR / "data" / "extended_smart_farming_dataset.csv"

# Active training dataset for the project
DATA_PATH = AUGMENTED_DATA_PATH

# Model output directory
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Create directories automatically
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Input features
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

# Targets
CONDITION_TARGET = "Condition_Label"
PUMP_TARGET = "Pump_Action"