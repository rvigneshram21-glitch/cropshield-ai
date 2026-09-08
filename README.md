# Edge AI + TinyML Smart Farming Assistant for Indian Agriculture

A production-grade, micro-irrigation and crop condition monitoring Machine Learning system engineered for edge deployment on **Raspberry Pi 5** and **ESP32-S3**.

---

## 1. Project Overview & Problem Statement

Indian agriculture faces critical challenges with irregular rainfall, groundwater depletion, and acute soil nutrient variability. Smallholder farmers often suffer from either delayed irrigation (causing water and heat stress) or over-irrigation (causing nutrient leaching, root asphyxiation, and energy waste).

This project provides an **Edge AI + TinyML Smart Farming Assistant** that ingests real-time field telemetry and outputs:
1. **Crop / Environmental Condition Label** (`Normal`, `Water_Stress`, `Heat_Stress`, `Nutrient_Deficiency`, `Saturated`)
2. **Irrigation Pump Control Decision** (`ON` / `OFF`)
3. **Calibrated AI Confidence Score**
4. **Actionable Farmer Advisory**

The system operates **100% offline** on edge hardware (Raspberry Pi 5 + ESP32-S3), ensuring continuous operation without internet connectivity.

---

## 2. System Architecture

```text
               ESP32-S3 SENSOR TELEMETRY
         (Moisture, Soil Temp, Ambient Temp,
          Humidity, Rain, N, P, K, Light Lux)
                         │
                         ▼
                ┌─────────────────┐
                │ Preprocessing & │
                │ Median Imputer  │
                └────────┬────────┘
                         │
                         ▼
             Candidate ML Ensembles
        (Random Forest, XGBoost, HistGB,
         Extra Trees, LogisticRegression)
                         │
                         ▼
               Condition Model (Best)
                         │
                         ▼
                  Condition_Label
                         │
                         ▼
              Agronomic Safety Layer
          ┌──────────────┴──────────────┐
          │ - Rain precipitation guard  │
          │ - 85% moisture cutoff       │
          │ - Sensor anomaly trap       │
          └──────────────┬──────────────┘
                         │
                         ▼
                    Pump_Action
                    (ON / OFF)
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
         Display                   Relay /
      OLED / Terminal             Water Pump
```

---

## 3. Dataset & Realistic Synthetic Augmentation

### Base Dataset
The initial foundation is `data/multi_crop_smart_farming_10k.xlsx`, consisting of 10,000 agricultural sensor observations across 20 Indian crop types (`Tomato`, `Rice`, `Wheat`, `Coffee`, `Cotton`, `Sugarcane`, etc.).

### Strict Leakage-Free Train/Test Partitioning
```text
Original 10,000 Dataset
           │
           ▼
 Stratified 80/20 Split
   ├── 80% Training Data (8,000 rows) ──► Augmented with Synthetic Data ──► Model Training
   │
   └── 20% Test Data (2,000 rows)     ──► SAVED UNTOUCHED (data/test_dataset.xlsx) ──► Final Evaluation Only
```

### Realistic Synthetic Augmentation Methodology
Augmentation is applied **strictly to the 80% training partition**. The untouched test set is never seen by the synthetic generator:
* **Sensor-Specific Noise Models**: Realistic variance tuned to probe physics (capacitive $\pm 1.2\%$, DS18B20 $\pm 0.6^\circ\text{C}$, DHT22 temp $\pm 0.7^\circ\text{C}$, DHT22 humidity $\pm 1.5\%$, NPK $\pm 1.2 - 3.0\,\text{mg/kg}$, photodiode $\pm 850\,\text{lux}$).
* **Sensor Calibration Drift**: Virtual field micro-climate offsets simulated across 5 plots (`Field_A` to `Field_E`).
* **Missing Sensor Telemetry**: Controlled $1.5\%$ missing values injected into training rows to train a resilient imputer (`SimpleImputer`).
* **Plausible Anomalies (Outliers)**: $0.8\%$ sensor spikes to teach models boundary robustness without absurd values.
* **Cluster Preservation**: Generated around empirical $(Crop, Condition)$ centroids to preserve physiological correlations (e.g., high temp + low humidity + low moisture $\to$ water stress).
* **Zero Label Fabrications**: Target conditions are preserved from empirical parent clusters; pump action obeys deterministic agronomic logic.
* **Data Provenance**: Explicitly tracked via `Data_Source` (`Original` vs `Synthetic`), `Synthetic_Record_ID`, and `Field_ID`.

---

## 4. Multi-Model Benchmark & Selection

All candidate models are evaluated via **5-fold Stratified Cross-Validation** on the augmented training set and finally tested on the untouched test partition:

| Model | CV Accuracy Mean | CV Macro F1 Mean | CV Balanced Acc | Test Accuracy | Test Macro F1 | Inference Latency | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Selected)* | **88.99%** | **81.62%** | **81.54%** | **87.15%** | **77.89%** | **0.009 ms / sample** | **1.74 MB** |
| Random Forest | 88.07% | 77.94% | 79.43% | 88.15% | 77.87% | 0.028 ms / sample | 7.01 MB |
| XGBoost | 88.02% | 77.91% | 79.49% | 87.80% | 77.64% | 0.004 ms / sample | 0.90 MB |
| Decision Tree | 87.76% | 78.74% | 79.68% | 87.20% | 78.04% | 0.001 ms / sample | 34 KB |
| Logistic Regression | 86.82% | 75.66% | 77.23% | 86.85% | 75.60% | 0.002 ms / sample | 4.7 KB |
| Extra Trees | 86.06% | 75.69% | 74.55% | 84.40% | 72.40% | 0.016 ms / sample | 16.25 MB |

*Full comparative report saved to `reports/model_comparison.csv`.*

---

## 5. Decision Engine & Hardware Safety Layer

Physical pump actuation should never blindly rely on raw ML outputs. The **Agronomic Safety Layer** in `src/decision_engine.py` enforces three critical hardware interlocks:
1. **Rain Override Gatekeeper**: If `Rain_Detected == 1`, pump activation is suppressed even during active stress conditions to prevent water waste and root drowning.
2. **Critical Saturation Upper Bound**: If `Soil_Moisture >= 85.0%`, pump activation is hard-overridden to `OFF` regardless of model classification.
3. **Out-of-Bounds Sensor Fault Protection**: Traps physically impossible telemetry (e.g. moisture $< 0\%$ or temperatures $> 55^\circ\text{C}$) to flag maintenance alerts rather than triggering improper actuation.

---

## 6. Project Roadmap

```text
Phase 1: Existing Dataset Inspection & Schema Grounding (Completed)
Phase 2: Statistically Constrained Synthetic Augmentation & Imputation (Completed)
Phase 3: Multi-Model Ensembles, Safety Layer & Edge Profiling (Completed)
Phase 4: Hardware Sensor Interfacing (ESP32-S3 telemetry over I2C/SPI/UART to Pi 5)
Phase 5: Real Field Pilot Trials on Physical Plots & In-Situ Sensor Calibration
Phase 6: Multi-Modal Fusion (Integrating Camera-Based Crop Disease Classifier)
```

---

## 7. Synthetic Data Disclosure & Limitation

> [!IMPORTANT]
> **Synthetic Data Disclosure**: Synthetic observations were generated using empirical cluster statistics to enhance model generalizability and test imputer robustness during development.
>
> **Field Validation Disclaimer**: This software has been validated against held-out dataset partitions. Real-world agricultural deployment must undergo physical field trials across crop growth cycles before commercial or production reliance.

---

## 8. Directory Structure

```text
smart_farming_ml/
│
├── data/
│   ├── multi_crop_smart_farming_10k.xlsx     # Original base dataset (10k rows)
│   ├── augmented_smart_farming_dataset.xlsx  # Augmented training dataset
│   └── test_dataset.xlsx                     # Untouched test partition (2,000 rows)
│
├── models/
│   ├── condition_model.joblib                # Production condition classifier
│   ├── pump_model.joblib                     # Direct pump classifier (Strategy B)
│   ├── model_metadata.json                   # Hyperparameter specs & edge metrics
│   └── candidate_models/                     # Trained candidate pipelines
│
├── reports/
│   ├── eda_report.html                       # Comprehensive EDA report
│   ├── augmentation_report.txt               # Synthetic data generation report
│   ├── model_comparison.csv                  # Multi-model benchmarking table
│   ├── condition_report.txt                  # Per-class classification report
│   ├── pump_report.txt                       # Strategy A vs B comparative analysis
│   ├── feature_importance.png                # Top 10 feature importance rankings
│   └── confusion_matrix_condition.png        # Production model confusion matrix
│
├── src/
│   ├── __init__.py
│   ├── config.py                             # Configuration, paths, feature lists
│   ├── data_loader.py                        # Dataset loading, splitting, isolation
│   ├── eda.py                                # Exploratory data analysis module
│   ├── augmentation.py                       # Sensor noise, drift & augmentation
│   ├── preprocessing.py                      # SimpleImputer, OneHotEncoder
│   ├── train.py                              # Master training orchestrator
│   ├── evaluate.py                           # Confusion matrix & feature importance
│   ├── model_comparison.py                   # 5-fold CV & candidate benchmarks
│   ├── predict.py                            # Hardware-ready prediction API
│   ├── decision_engine.py                    # Safety layer & agronomic decision logic
│   └── test_manual.py                        # Interactive & batch terminal testing
│
├── tests/
│   ├── __init__.py
│   └── test_predictions.py                   # Automated scenario & boundary test suite
│
├── requirements.txt
├── README.md
├── .gitignore
└── run_pipeline.py                           # Single-command pipeline runner
```

---

## 9. Installation & Usage

### 1. Setup Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate on Windows PowerShell:
.venv\Scripts\Activate.ps1
# Or Windows CMD:
.venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt
```

### 2. Execute Complete Pipeline
Runs EDA, train-only augmentation, 5-fold cross-validation, model comparison, safety benchmarking, and saves all models:
```powershell
python run_pipeline.py
```

### 3. Manual Interactive Testing
Prompts for sensor telemetry in the terminal:
```powershell
python -m src.test_manual
```
Or run automated field scenario verification:
```powershell
python -m src.test_manual --batch
```

### 4. Run Automated Unit & Boundary Tests
```powershell
python -m unittest discover -s tests -v
```

### 5. Programmatic API Usage
```python
from src.predict import predict_sensor_data

telemetry = {
    "Crop_Type": "Tomato",
    "Soil_Moisture": 18.5,
    "Soil_Temperature": 31.2,
    "Ambient_Temperature": 36.4,
    "Ambient_Humidity": 41.8,
    "Rain_Detected": 0,
    "Nitrogen": 42.0,
    "Phosphorus": 31.0,
    "Potassium": 117.0,
    "Light_Lux": 68000.0,
}

result = predict_sensor_data(telemetry)
print(result["condition"])       # e.g. "Water_Stress"
print(result["pump_action"])     # e.g. "ON"
print(result["advisory"])        # e.g. "IRRIGATE NOW"
```
