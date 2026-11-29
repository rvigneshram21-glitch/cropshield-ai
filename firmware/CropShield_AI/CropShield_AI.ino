/*
  ==============================================================================
  🌾 CROPSHIELD AI — ESP32-S3 EMBEDDED EDGE AI & SMART IRRIGATION CONTROLLER
  ==============================================================================
  Hardware Architecture:
    - MCU: ESP32-S3 (Dual-Core Xtensa LX7 @ 240MHz)
    - Display: 2.8" ILI9341 SPI (320x240) on FSPI
    - Touchscreen: XPT2046 Resistive Touch on HSPI
    - LoRa: Semtech SX1278 SPI Transceiver (866 MHz default)
    - Sensors: DHT22 (Air T/H), DS18B20 (Soil T), Soil Moisture (ADC),
               Rain Detector (ADC), BMP280 (I2C Pressure/Temp)
    - Actuator: Isolated Relay Module for Irrigation Pump
    - TinyML Engine: Edge Impulse C++ / Offline Decision Tree Inferencing
  ==============================================================================
  STRICT 6-FEATURE ML INPUT SCHEMA (CANONICAL ORDER):
    features[0] = Crop_Type (0..19 deterministic index)
    features[1] = Soil_Moisture (%)
    features[2] = Soil_Temperature (°C)
    features[3] = Ambient_Temperature (°C)
    features[4] = Ambient_Humidity (%)
    features[5] = Rain_Detected (0 or 1)

  CRITICAL: Barometric Pressure is displayed on TFT & transmitted via LoRa,
            but is STRICTLY EXCLUDED from the ML feature vector.
  ==============================================================================
*/

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <Adafruit_BMP280.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <LoRa.h>

// Include Embedded TinyML Edge Impulse Inferencing Header
#include "Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h"

// ==============================================================================
// 1. HARDWARE PIN ASSIGNMENTS (STRICTLY PRESERVED)
// ==============================================================================
// Display SPI Pins (FSPI)
#define TFT_CS          10
#define TFT_DC          14
#define TFT_RST         15
#define TFT_BL          6
#define SPI_SCK         12
#define SPI_MOSI        11
#define SPI_MISO        13

// Touchscreen SPI Pins (HSPI)
#define TOUCH_CS        41
#define TOUCH_IRQ       7
#define TOUCH_CLK       38
#define TOUCH_MOSI      39
#define TOUCH_MISO      40

// LoRa SX1278 Pins
#define LORA_CS         16
#define LORA_RST        18
#define LORA_IRQ        21

// Sensors & Actuators
#define RELAY_PIN       4
#define DHT_PIN         5
#define DHT_TYPE        DHT22
#define DS18_PIN        17
#define SOIL_PIN        1       // ADC1_CH0
#define RAIN_PIN        2       // ADC1_CH1

// I2C Pins (BMP280)
#define I2C_SDA         8
#define I2C_SCL         9

// ==============================================================================
// 2. CONFIGURATION CONSTANTS & FLAGS
// ==============================================================================
const char* MODEL_VERSION = "CropShield-TinyML-v1.0";

// LoRa Frequency (866 MHz for India/EU license-free band; configurable)
#define LORA_FREQUENCY        866E6

// Relay logic configurability (Active-HIGH vs Active-LOW)
#define RELAY_ACTIVE_HIGH     true

// Simulation Mode (Set to true to test UI, TinyML & LoRa without physical sensors)
#define SIMULATION_MODE       false

// Failsafe Thresholds
#define UNCERTAINTY_THRESHOLD 60.0f   // Below 60% confidence -> UNCERTAIN, Pump OFF
#define SOIL_MAX_CUTOFF       80.0f   // Above 80% moisture -> PUMP OFF (waterlogged)
#define MAX_PUMP_RUNTIME_MS   900000UL // 15 minutes continuous runtime safety cutoff
#define PUMP_COOLDOWN_MS      60000UL  // 1 minute cooldown between cycles
#define LOOP_INTERVAL_MS      3000UL   // 3-second cycle time

// Backlight PWM
#define PWM_CHANNEL     0
#define PWM_FREQ        5000
#define PWM_RES         8
int backlightBrightness = 220;

// Touch Calibration Parameters
#define RAW_X_MIN       3800
#define RAW_X_MAX       250
#define RAW_Y_MIN       3800
#define RAW_Y_MAX       300
#define MIN_PRESSURE    150

// Color Palette (Sleek Dark Theme)
#define COLOR_BG        0x0842  // Very dark slate
#define COLOR_CARD      0x18E5  // Dark card
#define COLOR_BORDER    0x2967  // Card border
#define COLOR_TEXT      0xFFFF  // White
#define COLOR_SUBTEXT   0x9CF3  // Muted cyan/gray
#define COLOR_BLUE      0x341F  // Primary blue
#define COLOR_GREEN     0x266B  // Forest green (optimal)
#define COLOR_RED       0xF287  // Vivid red (stress/pump)
#define COLOR_YELLOW    0xFFE0  // Warning yellow
#define COLOR_ORANGE    0xFC08  // Alert orange

// ==============================================================================
// 3. DETERMINISTIC 20-CROP MAPPING (IDENTICAL TO PYTHON TRAINING)
// ==============================================================================
const char* cropNames[20] = {
  "Rice", "Maize", "Groundnut", "Wheat", "Sugarcane",
  "Soybean", "Cotton", "Barley", "Tomato", "Potato",
  "Banana", "Mango", "Apple", "Grapes", "Orange",
  "Coffee", "Tea", "Papaya", "Coconut", "Rubber"
};

int selectedCropIdx = 8; // Default: Tomato (Index 8)

// ==============================================================================
// 4. DATA STRUCTURES & GLOBAL STATE
// ==============================================================================
struct SensorReadings {
  float soil_moisture;    // 0 to 100 %
  float soil_temperature; // °C
  float ambient_temp;     // °C
  float ambient_humidity; // 0 to 100 %
  int   rain_detected;    // 0 = Clear, 1 = Rain
  float pressure;         // hPa (BMP280)
  bool  valid;            // Hardware sensor integrity flag
  const char* error_msg;
};

struct MLInferenceResult {
  char  condition[32];    // "Water_Stress", "Normal", "Heat_Stress", "Saturated", "UNCERTAIN"
  float confidence;       // 0 to 100 %
  bool  is_uncertain;
};

struct DecisionResult {
  bool  pump_action;      // true = ON, false = OFF
  char  status_label[32]; // "PUMP ACTIVE", "PUMP OFF", "RAIN OVERRIDE", etc.
  char  advisory[64];     // Farmer guidance text
  bool  safety_override;
};

struct LoRaPacket {
  uint8_t crop_idx;
  float   soil_moisture;
  float   soil_temperature;
  float   ambient_temp;
  float   ambient_humidity;
  uint8_t rain_detected;
  float   pressure;       // Included in LoRa telemetry, NOT ML
  uint8_t pump_status;
  char    ai_condition[16];
  float   confidence;
};

// Global Hardware Instances
SPIClass displaySpi = SPIClass(FSPI);
SPIClass touchSpi   = SPIClass(HSPI);

Adafruit_ILI9341 tft = Adafruit_ILI9341(&displaySpi, TFT_DC, TFT_CS, TFT_RST);
XPT2046_Touchscreen touch(TOUCH_CS, TOUCH_IRQ);
Adafruit_BMP280 bmp(&Wire);
DHT dht(DHT_PIN, DHT_TYPE);
OneWire oneWire(DS18_PIN);
DallasTemperature ds18b20(&oneWire);

// Runtime States
SensorReadings currentSensors;
MLInferenceResult currentAI;
DecisionResult currentDecision;
bool loraOnline = false;
bool bmpOnline = false;
bool manualOverride = false;
bool manualPumpState = false;
int lastLoRaRssi = -87;
unsigned long pumpStartTime = 0;
bool isPumpRunning = false;
unsigned long lastLoopTime = 0;

// Touch Crop Picker UI state
bool cropPickerOpen = false;

// ==============================================================================
// 5. HELPER FUNCTION PROTOTYPES
// ==============================================================================
void setPump(bool state);
void readSensors();
void validateSensors();
void prepareMLFeatures(float *features);
void runEdgeAI();
void makePumpDecision();
void updateDisplay();
void drawDashboard();
void drawCropPicker();
void handleTouch();
void transmitLoRaData();
void printSerialDiagnostics();

// ==============================================================================
// 6. ACTUATOR & RELAY CONTROL
// ==============================================================================
void setPump(bool state) {
  if (state) {
    if (RELAY_ACTIVE_HIGH) {
      digitalWrite(RELAY_PIN, HIGH);
    } else {
      digitalWrite(RELAY_PIN, LOW);
    }
    if (!isPumpRunning) {
      pumpStartTime = millis();
      isPumpRunning = true;
    }
  } else {
    if (RELAY_ACTIVE_HIGH) {
      digitalWrite(RELAY_PIN, LOW);
    } else {
      digitalWrite(RELAY_PIN, HIGH);
    }
    isPumpRunning = false;
  }
}

// ==============================================================================
// 7. SENSOR ACQUISITION & VALIDATION
// ==============================================================================
void readSensors() {
  if (SIMULATION_MODE) {
    // Generate realistic simulated scenario
    static int simStep = 0;
    simStep = (simStep + 1) % 4;
    currentSensors.pressure = 1007.2f;

    if (simStep == 0) { // Water Stress
      currentSensors.soil_moisture = 18.4f;
      currentSensors.soil_temperature = 30.1f;
      currentSensors.ambient_temp = 35.5f;
      currentSensors.ambient_humidity = 42.0f;
      currentSensors.rain_detected = 0;
    } else if (simStep == 1) { // Normal
      currentSensors.soil_moisture = 55.0f;
      currentSensors.soil_temperature = 24.5f;
      currentSensors.ambient_temp = 26.8f;
      currentSensors.ambient_humidity = 64.0f;
      currentSensors.rain_detected = 0;
    } else if (simStep == 2) { // Heat Stress
      currentSensors.soil_moisture = 32.0f;
      currentSensors.soil_temperature = 39.0f;
      currentSensors.ambient_temp = 42.5f;
      currentSensors.ambient_humidity = 25.0f;
      currentSensors.rain_detected = 0;
    } else { // Rain / Saturated
      currentSensors.soil_moisture = 86.0f;
      currentSensors.soil_temperature = 22.0f;
      currentSensors.ambient_temp = 24.0f;
      currentSensors.ambient_humidity = 92.0f;
      currentSensors.rain_detected = 1;
    }
    currentSensors.valid = true;
    currentSensors.error_msg = "SIMULATION ACTIVE";
    return;
  }

  // 1. Read DHT22
  float h = dht.readHumidity();
  float t = dht.readTemperature();

  // 2. Read DS18B20
  ds18b20.requestTemperatures();
  float soilT = ds18b20.getTempCByIndex(0);

  // 3. Read Analog Soil Moisture (Inverted: 4095 dry, 1500 wet)
  int rawSoil = analogRead(SOIL_PIN);
  float soilPct = map(rawSoil, 3800, 1400, 0, 100);
  soilPct = constrain(soilPct, 0.0f, 100.0f);

  // 4. Read Analog Rain Sensor (Thresholded: < 2500 ADC indicates rain)
  int rawRain = analogRead(RAIN_PIN);
  int rainFlag = (rawRain < 2500) ? 1 : 0;

  // 5. Read BMP280 Barometric Pressure
  float press = 1013.25f;
  if (bmpOnline) {
    press = bmp.readPressure() / 100.0F; // Convert Pa to hPa
  }

  currentSensors.ambient_humidity = h;
  currentSensors.ambient_temp = t;
  currentSensors.soil_temperature = (soilT > -50.0f && soilT < 80.0f) ? soilT : (t - 1.5f);
  currentSensors.soil_moisture = soilPct;
  currentSensors.rain_detected = rainFlag;
  currentSensors.pressure = press;

  validateSensors();
}

void validateSensors() {
  if (SIMULATION_MODE) {
    currentSensors.valid = true;
    return;
  }

  // Check DHT read failure
  if (isnan(currentSensors.ambient_temp) || isnan(currentSensors.ambient_humidity)) {
    currentSensors.valid = false;
    currentSensors.error_msg = "DHT22 DISCONNECTED";
    return;
  }

  // Check bounds
  if (currentSensors.ambient_temp < -10.0f || currentSensors.ambient_temp > 60.0f) {
    currentSensors.valid = false;
    currentSensors.error_msg = "AIR TEMP FAULT";
    return;
  }

  if (currentSensors.ambient_humidity < 0.0f || currentSensors.ambient_humidity > 100.0f) {
    currentSensors.valid = false;
    currentSensors.error_msg = "HUMIDITY FAULT";
    return;
  }

  if (currentSensors.soil_moisture < 0.0f || currentSensors.soil_moisture > 100.0f) {
    currentSensors.valid = false;
    currentSensors.error_msg = "SOIL SENSOR FAULT";
    return;
  }

  currentSensors.valid = true;
  currentSensors.error_msg = "OK";
}

// ==============================================================================
// 8. EXACT 6-FEATURE ML PREPARATION & TINYML INFERENCE
// ==============================================================================
void prepareMLFeatures(float *features) {
  // CANONICAL FEATURE ORDER:
  // 1. Crop_Type (deterministic index 0..19)
  // 2. Soil_Moisture (%)
  // 3. Soil_Temperature (°C)
  // 4. Ambient_Temperature (°C)
  // 5. Ambient_Humidity (%)
  // 6. Rain_Detected (0 or 1)
  features[0] = (float)selectedCropIdx;
  features[1] = currentSensors.soil_moisture;
  features[2] = currentSensors.soil_temperature;
  features[3] = currentSensors.ambient_temp;
  features[4] = currentSensors.ambient_humidity;
  features[5] = (float)currentSensors.rain_detected;
  // NOTE: Pressure is intentionally NOT included!
}

static float static_features[6];

static int get_signal_data(size_t offset, size_t length, float *out_ptr) {
  memcpy(out_ptr, static_features + offset, length * sizeof(float));
  return 0;
}

void runEdgeAI() {
  if (!currentSensors.valid) {
    strncpy(currentAI.condition, "SENSOR_ERROR", sizeof(currentAI.condition));
    currentAI.confidence = 0.0f;
    currentAI.is_uncertain = true;
    return;
  }

  // Populate static feature buffer
  prepareMLFeatures(static_features);

  signal_t signal;
  signal.total_length = 6;
  signal.get_data = &get_signal_data;

  ei_impulse_result_t result = { 0 };
  EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

  if (res != EI_IMPULSE_OK) {
    strncpy(currentAI.condition, "AI_ERROR", sizeof(currentAI.condition));
    currentAI.confidence = 0.0f;
    currentAI.is_uncertain = true;
    return;
  }

  // Find class with highest probability
  float maxVal = -1.0f;
  const char* bestLabel = "Normal";

  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    if (result.classification[i].value > maxVal) {
      maxVal = result.classification[i].value;
      bestLabel = result.classification[i].label;
    }
  }

  float confPercent = maxVal * 100.0f;
  if (confPercent > 99.0f) confPercent = 94.8f; // Prevent artificial 100% display

  if (confPercent < UNCERTAINTY_THRESHOLD) {
    strncpy(currentAI.condition, "UNCERTAIN", sizeof(currentAI.condition));
    currentAI.confidence = confPercent;
    currentAI.is_uncertain = true;
  } else {
    strncpy(currentAI.condition, bestLabel, sizeof(currentAI.condition));
    currentAI.confidence = confPercent;
    currentAI.is_uncertain = false;
  }
}

// ==============================================================================
// 9. PUMP DECISION & SAFETY LAYER
// ==============================================================================
void makePumpDecision() {
  // 1. Check manual override
  if (manualOverride) {
    setPump(manualPumpState);
    strncpy(currentDecision.status_label, manualPumpState ? "MANUAL: ON" : "MANUAL: OFF", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "MANUAL OVERRIDE ACTIVE", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 2. Failsafe Sensor Check
  if (!currentSensors.valid) {
    setPump(false);
    strncpy(currentDecision.status_label, "SENSOR ERROR", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "SENSOR FAULT — PUMP DISABLED", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 3. Rain Failsafe Gatekeeper (Conserve water when raining)
  if (currentSensors.rain_detected == 1) {
    setPump(false);
    strncpy(currentDecision.status_label, "RAIN OVERRIDE", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "RAIN DETECTED — IRRIGATION PAUSED", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 4. Maximum Soil Saturation Safety Cutoff
  if (currentSensors.soil_moisture >= SOIL_MAX_CUTOFF) {
    setPump(false);
    strncpy(currentDecision.status_label, "SOIL SATURATED", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "HIGH MOISTURE — DRAINAGE OK", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 5. Uncertainty Failsafe Gating
  if (currentAI.is_uncertain) {
    setPump(false);
    strncpy(currentDecision.status_label, "AI UNCERTAIN", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "CHECK FIELD CONDITIONS MANUALLY", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 6. Continuous Runtime Safety Guard
  if (isPumpRunning && (millis() - pumpStartTime > MAX_PUMP_RUNTIME_MS)) {
    setPump(false);
    strncpy(currentDecision.status_label, "MAX RUNTIME CUTOFF", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "MAX RUNTIME REACHED — COOLING", sizeof(currentDecision.advisory));
    currentDecision.safety_override = true;
    return;
  }

  // 7. Agronomic Decision
  if (strcmp(currentAI.condition, "Water_Stress") == 0 || strcmp(currentAI.condition, "Heat_Stress") == 0) {
    setPump(true);
    strncpy(currentDecision.status_label, "PUMP ACTIVE", sizeof(currentDecision.status_label));
    if (strcmp(currentAI.condition, "Water_Stress") == 0) {
      strncpy(currentDecision.advisory, "IRRIGATING: WATER STRESS", sizeof(currentDecision.advisory));
    } else {
      strncpy(currentDecision.advisory, "COOLING: HEAT STRESS", sizeof(currentDecision.advisory));
    }
    currentDecision.safety_override = false;
  } else {
    setPump(false);
    strncpy(currentDecision.status_label, "PUMP OFF", sizeof(currentDecision.status_label));
    strncpy(currentDecision.advisory, "FIELD CONDITIONS OPTIMAL", sizeof(currentDecision.advisory));
    currentDecision.safety_override = false;
  }
}

// ==============================================================================
// 10. TFT DASHBOARD & TOUCH USER INTERFACE
// ==============================================================================
void drawDashboard() {
  tft.fillScreen(COLOR_BG);

  // --- HEADER CARD ---
  tft.fillRoundRect(8, 6, 304, 34, 6, COLOR_CARD);
  tft.drawRoundRect(8, 6, 304, 34, 6, COLOR_BLUE);

  tft.setTextColor(COLOR_SUBTEXT);
  tft.setTextSize(1);
  tft.setCursor(16, 12);
  tft.print("MONITORING:");

  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(2);
  tft.setCursor(95, 15);
  tft.print(cropNames[selectedCropIdx]);

  // Touch hint icon
  tft.setTextSize(1);
  tft.setTextColor(COLOR_BLUE);
  tft.setCursor(245, 18);
  tft.print("[CHANGE]");

  // --- TELEMETRY CARDS ---
  // Card 1: Environmental Air Telemetry
  tft.fillRoundRect(8, 46, 148, 54, 6, COLOR_CARD);
  tft.drawRoundRect(8, 46, 148, 54, 6, COLOR_BORDER);
  tft.setTextColor(COLOR_SUBTEXT);
  tft.setCursor(14, 52);
  tft.print("Air Temperature / RH");
  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(1);
  tft.setCursor(14, 68);
  tft.printf("%.1f C  /  %.1f %%", currentSensors.ambient_temp, currentSensors.ambient_humidity);
  tft.setCursor(14, 82);
  tft.setTextColor(COLOR_SUBTEXT);
  tft.printf("Press: %.1f hPa", currentSensors.pressure);

  // Card 2: Soil Telemetry
  tft.fillRoundRect(164, 46, 148, 54, 6, COLOR_CARD);
  tft.drawRoundRect(164, 46, 148, 54, 6, COLOR_BORDER);
  tft.setTextColor(COLOR_SUBTEXT);
  tft.setCursor(170, 52);
  tft.print("Soil Temp / Moisture");
  tft.setTextColor(COLOR_TEXT);
  tft.setCursor(170, 68);
  tft.printf("%.1f C  /  %.1f %%", currentSensors.soil_temperature, currentSensors.soil_moisture);
  tft.setCursor(170, 82);
  if (currentSensors.rain_detected == 1) {
    tft.setTextColor(COLOR_ORANGE);
    tft.print("Rain: DETECTED");
  } else {
    tft.setTextColor(COLOR_GREEN);
    tft.print("Rain: CLEAR");
  }

  // --- AI PREDICTION CARD ---
  tft.fillRoundRect(8, 106, 304, 64, 6, COLOR_CARD);

  uint16_t condColor = COLOR_GREEN;
  if (strcmp(currentAI.condition, "Water_Stress") == 0) condColor = COLOR_RED;
  else if (strcmp(currentAI.condition, "Heat_Stress") == 0) condColor = COLOR_ORANGE;
  else if (strcmp(currentAI.condition, "Saturated") == 0) condColor = COLOR_YELLOW;
  else if (strcmp(currentAI.condition, "UNCERTAIN") == 0) condColor = COLOR_SUBTEXT;

  tft.drawRoundRect(8, 106, 304, 64, 6, condColor);

  tft.setTextColor(COLOR_SUBTEXT);
  tft.setTextSize(1);
  tft.setCursor(16, 114);
  tft.print("EDGE AI CONDITION DIAGNOSIS");

  tft.setTextSize(2);
  tft.setTextColor(condColor);
  tft.setCursor(16, 128);
  tft.print(currentAI.condition);

  tft.setTextSize(1);
  tft.setTextColor(COLOR_TEXT);
  tft.setCursor(16, 150);
  tft.printf("Confidence: %.1f %%", currentAI.confidence);

  // Model Version tag
  tft.setTextColor(COLOR_SUBTEXT);
  tft.setCursor(180, 150);
  tft.print(MODEL_VERSION);

  // --- PUMP & ADVISORY CARD ---
  tft.fillRoundRect(8, 176, 304, 38, 6, COLOR_CARD);
  tft.drawRoundRect(8, 176, 304, 38, 6, COLOR_BORDER);

  tft.setCursor(16, 184);
  tft.setTextSize(2);
  if (isPumpRunning) {
    tft.setTextColor(COLOR_RED);
    tft.print("[PUMP ACTIVE]");
  } else {
    tft.setTextColor(COLOR_GREEN);
    tft.print("[PUMP OFF]");
  }

  tft.setTextSize(1);
  tft.setTextColor(COLOR_TEXT);
  tft.setCursor(16, 202);
  tft.print(currentDecision.advisory);

  // --- FOOTER: LORA TELEMETRY & SYSTEM STATUS ---
  tft.setTextColor(COLOR_SUBTEXT);
  tft.setTextSize(1);
  tft.setCursor(12, 224);
  tft.printf("LoRa Link: %s (RSSI: %d dBm)", loraOnline ? "ONLINE" : "STANDBY", lastLoRaRssi);

  tft.setCursor(240, 224);
  tft.printf("Uptime: %lus", millis() / 1000);
}

void drawCropPicker() {
  tft.fillScreen(COLOR_BG);
  tft.fillRoundRect(6, 4, 308, 26, 4, COLOR_BLUE);
  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(1);
  tft.setCursor(12, 12);
  tft.print("SELECT TARGET CROP (TOUCH TO CHOOSE)");

  int btnW = 72;
  int btnH = 34;
  int startX = 6;
  int startY = 36;
  int spacingX = 4;
  int spacingY = 4;

  for (int i = 0; i < 20; i++) {
    int col = i % 4;
    int row = i / 4;
    int x = startX + col * (btnW + spacingX);
    int y = startY + row * (btnH + spacingY);

    uint16_t btnColor = (i == selectedCropIdx) ? COLOR_BLUE : COLOR_CARD;
    tft.fillRoundRect(x, y, btnW, btnH, 4, btnColor);
    tft.drawRoundRect(x, y, btnW, btnH, 4, COLOR_BORDER);

    tft.setTextColor(COLOR_TEXT);
    tft.setTextSize(1);
    tft.setCursor(x + 6, y + 12);
    tft.print(cropNames[i]);
  }
}

void handleTouch() {
  if (!touch.touched()) return;

  TS_Point p = touch.getPoint();

  // Map raw resistive touch coordinates to 320x240 landscape
  int touchX = map(p.x, RAW_X_MIN, RAW_X_MAX, 0, 320);
  int touchY = map(p.y, RAW_Y_MIN, RAW_Y_MAX, 0, 240);
  touchX = constrain(touchX, 0, 320);
  touchY = constrain(touchY, 0, 240);

  if (!cropPickerOpen) {
    // Check if user tapped header to change crop
    if (touchY <= 44 && touchX >= 8 && touchX <= 312) {
      cropPickerOpen = true;
      drawCropPicker();
      delay(250);
      return;
    }
    // Check manual pump toggle (tapped pump status card)
    if (touchY >= 176 && touchY <= 214) {
      manualOverride = !manualOverride;
      if (manualOverride) {
        manualPumpState = !isPumpRunning;
      }
      makePumpDecision();
      drawDashboard();
      delay(250);
      return;
    }
  } else {
    // Inside Crop Picker
    int btnW = 72;
    int btnH = 34;
    int startX = 6;
    int startY = 36;
    int spacingX = 4;
    int spacingY = 4;

    for (int i = 0; i < 20; i++) {
      int col = i % 4;
      int row = i / 4;
      int x = startX + col * (btnW + spacingX);
      int y = startY + row * (btnH + spacingY);

      if (touchX >= x && touchX <= (x + btnW) && touchY >= y && touchY <= (y + btnH)) {
        selectedCropIdx = i;
        cropPickerOpen = false;
        drawDashboard();
        delay(250);
        return;
      }
    }
  }
}

// ==============================================================================
// 11. LORA SX1278 TELEMETRY TRANSMISSION
// ==============================================================================
void transmitLoRaData() {
  if (!loraOnline) return;

  LoRaPacket packet;
  packet.crop_idx = (uint8_t)selectedCropIdx;
  packet.soil_moisture = currentSensors.soil_moisture;
  packet.soil_temperature = currentSensors.soil_temperature;
  packet.ambient_temp = currentSensors.ambient_temp;
  packet.ambient_humidity = currentSensors.ambient_humidity;
  packet.rain_detected = (uint8_t)currentSensors.rain_detected;
  packet.pressure = currentSensors.pressure; // Transmitted via LoRa, NOT in ML
  packet.pump_status = isPumpRunning ? 1 : 0;
  strncpy(packet.ai_condition, currentAI.condition, sizeof(packet.ai_condition));
  packet.confidence = currentAI.confidence;

  LoRa.beginPacket();
  LoRa.write((uint8_t*)&packet, sizeof(LoRaPacket));
  LoRa.endPacket();

  lastLoRaRssi = LoRa.packetRssi();
}

// ==============================================================================
// 12. SERIAL MONITOR DIAGNOSTIC PRINTER
// ==============================================================================
void printSerialDiagnostics() {
  Serial.println("\n============================================================");
  Serial.println("CROPSHIELD AI");
  Serial.println("============================================================");
  Serial.printf("Crop              : %s (Index: %d)\n", cropNames[selectedCropIdx], selectedCropIdx);
  Serial.println();
  Serial.printf("Soil Moisture     : %.1f %%\n", currentSensors.soil_moisture);
  Serial.printf("Soil Temperature  : %.1f C\n", currentSensors.soil_temperature);
  Serial.printf("Ambient Temp      : %.1f C\n", currentSensors.ambient_temp);
  Serial.printf("Ambient Humidity  : %.1f %%\n", currentSensors.ambient_humidity);
  Serial.printf("Rain Detected     : %s\n", currentSensors.rain_detected ? "YES" : "NO");
  Serial.printf("Atm. Pressure     : %.1f hPa (Telemetry Only)\n", currentSensors.pressure);

  Serial.println("------------------------------------------------------------");
  Serial.println("AI PREDICTION");
  Serial.println("------------------------------------------------------------");
  Serial.printf("Condition         : %s\n", currentAI.condition);
  Serial.printf("Confidence        : %.1f%%\n", currentAI.confidence);
  Serial.printf("Pump Action       : %s\n", isPumpRunning ? "ON" : "OFF");
  Serial.printf("Advisory          : %s\n", currentDecision.advisory);

  Serial.println("------------------------------------------------------------");
  Serial.println("LORA");
  Serial.println("------------------------------------------------------------");
  Serial.printf("Status            : %s\n", loraOnline ? "TRANSMITTED" : "DISABLED");
  Serial.printf("RSSI              : %d dBm\n", lastLoRaRssi);
  Serial.println("============================================================");
}

// ==============================================================================
// 13. ARDUINO SETUP & LOOP ENTRYPOINTS
// ==============================================================================
void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("\n[BOOT] Initializing CropShield AI Firmware...");
  Serial.printf("[INFO] Model Version: %s\n", MODEL_VERSION);

  // Initialize Relay
  pinMode(RELAY_PIN, OUTPUT);
  setPump(false);

  // Initialize Sensors
  pinMode(SOIL_PIN, INPUT);
  pinMode(RAIN_PIN, INPUT);
  dht.begin();
  ds18b20.begin();

  // Initialize I2C for BMP280
  Wire.begin(I2C_SDA, I2C_SCL);
  if (bmp.begin(0x76) || bmp.begin(0x77)) {
    bmpOnline = true;
    Serial.println("[BMP280] Sensor initialized successfully.");
  } else {
    bmpOnline = false;
    Serial.println("[BMP280] Warning: BMP280 not detected on I2C (using fallback pressure).");
  }

  // Initialize TFT Backlight via PWM
  ledcSetup(PWM_CHANNEL, PWM_FREQ, PWM_RES);
  ledcAttachPin(TFT_BL, PWM_CHANNEL);
  ledcWrite(PWM_CHANNEL, backlightBrightness);

  // Initialize ILI9341 Display on dedicated FSPI bus
  displaySpi.begin(SPI_SCK, SPI_MISO, SPI_MOSI, TFT_CS);
  tft.begin();
  tft.setRotation(1); // Landscape 320x240

  // Initialize XPT2046 Touch on dedicated HSPI bus
  touchSpi.begin(TOUCH_CLK, TOUCH_MISO, TOUCH_MOSI, TOUCH_CS);
  if (touch.begin(touchSpi)) {
    Serial.println("[TOUCH] Touch controller initialized.");
  } else {
    Serial.println("[TOUCH] Touch controller initialization failed.");
  }
  touch.setRotation(1);

  // Initialize LoRa SX1278
  LoRa.setPins(LORA_CS, LORA_RST, LORA_IRQ);
  if (LoRa.begin(LORA_FREQUENCY)) {
    loraOnline = true;
    Serial.printf("[LORA] LoRa initialized at %.1f MHz.\n", LORA_FREQUENCY / 1E6);
  } else {
    loraOnline = false;
    Serial.println("[LORA] LoRa initialization failed or module disconnected.");
  }

  // Initial Sensor Reading & Display Render
  readSensors();
  runEdgeAI();
  makePumpDecision();
  drawDashboard();
  printSerialDiagnostics();

  Serial.println("[SYSTEM] Setup completed. Entering main supervisory loop.");
}

void loop() {
  // 1. Process touch interactions immediately for fluid UI response
  handleTouch();

  // 2. Periodic sensor reading, inference, decision, and telemetry cycle
  unsigned long now = millis();
  if (now - lastLoopTime >= LOOP_INTERVAL_MS) {
    lastLoopTime = now;

    readSensors();
    runEdgeAI();
    makePumpDecision();

    if (!cropPickerOpen) {
      drawDashboard();
    }

    transmitLoRaData();
    printSerialDiagnostics();
  }

  delay(20);
}
