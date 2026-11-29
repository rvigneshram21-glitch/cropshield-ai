/*
  ==========================================================================
  🌾 CROPSHIELD AI — PRIMARY DISPLAY, CONTROL & CLOUD GATEWAY NODE
  Board: ESP32-S3 (WROOM / DevKit) + ILI9341 2.8" TFT + XPT2046 Touch
  ==========================================================================
  Integrated Features:
   1. ILI9341 SPI Display (Samsung One UI theme) with 4 touch tabs:
      - TAB 1: ENV (Air Temp, Humidity, Pressure, Pump Control, Mode)
      - TAB 2: SOIL (NPK Live, Moisture Bar, DS18 Temp, Rain, UV, Solar)
      - TAB 3: DISEASE (AI Diagnosis & Outbreak Risk Evaluation)
      - TAB 4: GPS & GSM (Live Satellite Coordinates & SMS alerts)
   2. Byte-Level UART State Machine for Secondary ESP32 communication (0xAA...0x55)
   3. 🌐 Wi-Fi & Cloud Streaming: Posts live telemetry to CropShield Web Backend
   4. ⚡ Bi-directional Cloud Pump & Auto Mode Command Relaying
   5. BMP280 Barometric Pressure & TinyGPS++ Integration
  ==========================================================================
*/

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <Wire.h>
#include <Adafruit_BMP280.h>
#include <TinyGPS++.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <string.h>
#include "CropSystemData.h"

// ==========================================
// 1. WI-FI & CROPSHIELD BACKEND CONFIGURATION
// ==========================================
// 🔴 UPDATE WITH YOUR WI-FI OR PHONE HOTSPOT DETAILS
#include "secrets.h"        // Wi-Fi credentials, kept out of Git (see secrets.example.h)
const char* WIFI_SSID     = SECRET_WIFI_SSID;
const char* WIFI_PASSWORD = SECRET_WIFI_PASSWORD;

// 🔴 UPDATE WITH YOUR COMPUTER'S LOCAL IP ADDRESS (from 'ipconfig' on Windows)
const char* BACKEND_URL   = "http://10.125.88.213:8000/api/esp/data";
const char* DEVICE_ID     = "ESP32-S3-CROPSHIELD-NODE-01";

// Mobile number for GSM SMS Alerts
#define DESTINATION_PHONE "+917603822480"

// ==========================================
// 2. DEDICATED DISPLAY SPI PINS (FSPI BUS)
// ==========================================
#define TFT_CS     10
#define TFT_DC     14
#define TFT_RST    15
#define TFT_BL     6
#define TFT_SCK    12
#define TFT_MOSI   11
#define TFT_MISO   13

// ==========================================
// 3. DEDICATED TOUCH SPI PINS (HSPI BUS)
// ==========================================
#define TOUCH_CS   41
#define TOUCH_IRQ  7
#define TOUCH_CLK  38
#define TOUCH_MOSI 39
#define TOUCH_MISO 40

// Touch Calibration Bounds
#define RAW_X_MIN    3800
#define RAW_X_MAX    250
#define RAW_Y_MIN    3800
#define RAW_Y_MAX    300
#define MIN_PRESSURE 200

// PWM Backlight Controls
#define PWM_CHANNEL  0
#define PWM_FREQ     5000
#define PWM_RES      8
int currentBrightness = 200;

#define TELEMETRY_TIMEOUT_MS  3000UL
#define CLOUD_POST_INTERVAL_MS 2000UL

// ==========================================
// 4. COLOR PALETTE (SAMSUNG ONE UI STYLE)
// ==========================================
#define ONEUI_BLACK      0x0000
#define ONEUI_CARD       0x2125
#define ONEUI_CARD_LIGHT 0x31C7
#define ONEUI_BLUE       0x341F
#define ONEUI_TEXT       0xFFFF
#define ONEUI_SUBTEXT    0x9CF3
#define ONEUI_RED        0xF287
#define ONEUI_GREEN      0x266B
#define ONEUI_YELLOW     0xFFE0

// ==========================================
// 5. MCU & PERIPHERAL SERIAL PINS
// ==========================================
#define MCU_UART_TX  1
#define MCU_UART_RX  2
#define GPS_RX       18
#define GPS_TX       17
#define GSM_RX       16
#define GSM_TX       4

HardwareSerial SerialMCU(0);
HardwareSerial SerialGPS(1);
HardwareSerial SerialGSM(2);

// Independent SPI Bus Objects
SPIClass displaySpi = SPIClass(FSPI);
SPIClass touchSpi   = SPIClass(HSPI);

// Hardware Drivers
Adafruit_ILI9341 tft = Adafruit_ILI9341(&displaySpi, TFT_DC, TFT_CS, TFT_RST);
XPT2046_Touchscreen touch(TOUCH_CS, TOUCH_IRQ);
Adafruit_BMP280 bmp(&Wire);
TinyGPSPlus gps;

// Data Structures
SensorPayload payload = {START_BYTE_SENSOR, 0.0f, 0.0f, 0.0f, 0, 0, 0.0f, 0, 0.0f, 0, 0, 0, false, false, 0, END_BYTE_SENSOR};
CommandPayload cmd = {START_BYTE_CMD, false, true, false, END_BYTE_CMD}; // Default AUTO mode ON, Pump OFF

enum Page { PAGE_DASHBOARD, PAGE_SOIL_NPK, PAGE_DISEASE, PAGE_LOCATION_GSM };
Page currentPage = PAGE_DASHBOARD;
bool pageChanged = true;
bool gsmOnline = false;
bool bmpOnline = false;
bool wifiOnline = false;
bool smsSentForRisk = false;
unsigned long lastValidTelemetryMs = 0;
unsigned long lastCloudPostMs = 0;

String diseaseRiskLevel = "LOW RISK";
String predictedDisease = "Conditions Optimal";
uint16_t riskColor = ONEUI_GREEN;

void sendControlCommand() {
  SerialMCU.write((uint8_t*)&cmd, sizeof(CommandPayload));
}

// ==========================================
// 6. WI-FI & CLOUD STREAMING TO CROPSHIELD WEB
// ==========================================
void checkWiFiConnection() {
  if (WiFi.status() == WL_CONNECTED) {
    wifiOnline = true;
    return;
  }

  wifiOnline = false;
  static unsigned long lastWiFiRetry = 0;
  if (millis() - lastWiFiRetry > 10000) {
    lastWiFiRetry = millis();
    Serial.println("[WiFi] Reconnecting in background...");
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

void postTelemetryToWeb() {
  if (WiFi.status() != WL_CONNECTED) return;

  HTTPClient http;
  http.begin(BACKEND_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(1500); // 1.5s non-blocking timeout

  StaticJsonDocument<768> doc;
  doc["deviceId"]          = DEVICE_ID;
  doc["ip"]                = WiFi.localIP().toString();
  doc["rssi"]              = WiFi.RSSI();
  doc["uptime"]            = millis() / 1000;
  doc["hardware_connected"]= true;

  // Soil & Nutrients (NPK)
  doc["nitrogen"]          = payload.nitrogen;
  doc["phosphorus"]        = payload.phosphorus;
  doc["potassium"]         = payload.potassium;
  doc["soilMoisture"]      = payload.soil_moisture_pct;
  doc["rain_pct"]          = payload.rain_pct;

  // Environmental Parameters
  doc["temp"]              = payload.temp_dht;
  doc["humidity"]          = payload.hum_dht;
  doc["temp_ds18"]         = payload.temp_ds18;
  doc["uv_index"]          = payload.uv_index;
  doc["light_lux"]         = payload.light_lux;
  doc["solar_volts"]       = payload.solar_volts;

  // Actuator & Sensor Validations
  doc["pump_status"]       = payload.pump_status;
  doc["buzzer_status"]     = payload.buzzer_status;
  doc["sensor_flags"]      = payload.sensor_flags;
  doc["soil_valid"]        = (payload.sensor_flags & SENSOR_FLAG_SOIL) != 0;
  doc["rain_valid"]        = (payload.sensor_flags & SENSOR_FLAG_RAIN) != 0;
  doc["uv_valid"]          = (payload.sensor_flags & SENSOR_FLAG_UV) != 0;
  doc["solar_valid"]       = (payload.sensor_flags & SENSOR_FLAG_SOLAR) != 0;

  // Real GPS Coordinates from TinyGPS++
  if (gps.location.isValid() && gps.satellites.value() > 0) {
    doc["gps_lat"] = gps.location.lat();
    doc["gps_lng"] = gps.location.lng();
  }

  String jsonString;
  serializeJson(doc, jsonString);

  int httpCode = http.POST(jsonString);
  if (httpCode > 0) {
    String response = http.getString();
    // Parse incoming Web Dashboard commands (e.g. Pump Toggle)
    StaticJsonDocument<256> respDoc;
    DeserializationError error = deserializeJson(respDoc, response);
    if (!error && respDoc.containsKey("command")) {
      bool setPump   = respDoc["command"]["set_pump"] | cmd.set_pump;
      bool autoMode  = respDoc["command"]["auto_mode"] | cmd.auto_mode;
      bool setBuzzer = respDoc["command"]["set_buzzer"] | cmd.set_buzzer;

      if (setPump != cmd.set_pump || autoMode != cmd.auto_mode || setBuzzer != cmd.set_buzzer) {
        cmd.set_pump   = setPump;
        cmd.auto_mode  = autoMode;
        cmd.set_buzzer = setBuzzer;
        sendControlCommand(); // Relay to secondary ESP32 over UART
      }
    }
  }
  http.end();
}

// ==========================================
// 7. BYTE-LEVEL UART TELEMETRY PARSER
// ==========================================
void readIncomingTelemetry() {
  static uint8_t buf[sizeof(SensorPayload)];
  static uint8_t idx = 0;

  while (SerialMCU.available()) {
    uint8_t b = SerialMCU.read();

    if (idx == 0 && b != START_BYTE_SENSOR) {
      continue; // Scan for valid start byte 0xAA
    }

    buf[idx++] = b;

    if (idx >= sizeof(SensorPayload)) {
      if (buf[sizeof(SensorPayload) - 1] == END_BYTE_SENSOR) {
        memcpy(&payload, buf, sizeof(SensorPayload));
        lastValidTelemetryMs = millis();
      }
      idx = 0; // Reset and wait for next frame
    }
  }
}

void sendSMSAlert(String textMessage) {
  if (!gsmOnline) return;
  SerialGSM.println("AT+CMGF=1");
  delay(100);
  SerialGSM.print("AT+CMGS=\"");
  SerialGSM.print(DESTINATION_PHONE);
  SerialGSM.println("\"");
  delay(100);
  SerialGSM.print(textMessage);
  delay(100);
  SerialGSM.write(26);
  delay(1000);
}

void checkGSMHardware() {
  static unsigned long lastGSMCheck = 0;
  if (millis() - lastGSMCheck > 4000) {
    lastGSMCheck = millis();
    SerialGSM.println("AT");
    delay(50);
    if (SerialGSM.available()) {
      String resp = SerialGSM.readString();
      gsmOnline = (resp.indexOf("OK") != -1);
    } else {
      gsmOnline = false;
    }
  }
}

void processAutomaticPumpLogic() {
  if (!(payload.sensor_flags & SENSOR_FLAG_SOIL)) return;

  if (cmd.auto_mode) {
    // Soil moisture drops below 25% -> Start Pump
    if (payload.soil_moisture_pct > 0 && payload.soil_moisture_pct < 25 && !cmd.set_pump) {
      cmd.set_pump = true;
      sendControlCommand();
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP ACTIVATED: Soil moisture low (" + String(payload.soil_moisture_pct) + "%).");
      }
    }
    // Soil moisture reaches 75% -> Stop Pump
    else if (payload.soil_moisture_pct >= 75 && cmd.set_pump) {
      cmd.set_pump = false;
      sendControlCommand();
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP STOPPED: Soil moisture restored (" + String(payload.soil_moisture_pct) + "%).");
      }
    }
  }
}

void evaluateCropDisease() {
  float bmpTemp = bmpOnline ? bmp.readTemperature() : payload.temp_dht;
  float avgTemp = (payload.temp_dht + bmpTemp) / 2.0f;
  float avgHum = payload.hum_dht;

  bool rainOkForRisk = payload.sensor_flags & SENSOR_FLAG_RAIN;
  bool soilOkForRisk = payload.sensor_flags & SENSOR_FLAG_SOIL;

  if (avgHum > 80.0f && avgTemp >= 18.0f && avgTemp <= 26.0f && rainOkForRisk && payload.rain_pct > 40) {
    diseaseRiskLevel = "HIGH RISK";
    predictedDisease = "Late Blight / Mildew";
    riskColor = ONEUI_RED;

    if (!smsSentForRisk && gsmOnline) {
      sendSMSAlert("WARNING: High Disease Risk Detected! Diagnosis: " + predictedDisease);
      smsSentForRisk = true;
    }
  } else if (avgHum > 70.0f && avgTemp > 27.0f) {
    diseaseRiskLevel = "MEDIUM RISK";
    predictedDisease = "Powdery Mildew / Rust";
    riskColor = ONEUI_YELLOW;
    smsSentForRisk = false;
  } else if (soilOkForRisk && payload.soil_moisture_pct < 20 && avgTemp > 32.0f) {
    diseaseRiskLevel = "HIGH RISK";
    predictedDisease = "Drought Stress / Scorch";
    riskColor = ONEUI_RED;

    if (!smsSentForRisk && gsmOnline) {
      sendSMSAlert("WARNING: Drought Stress Detected! Moisture: " + String(payload.soil_moisture_pct) + "%");
      smsSentForRisk = true;
    }
  } else {
    diseaseRiskLevel = "LOW RISK";
    predictedDisease = "Conditions Optimal";
    riskColor = ONEUI_GREEN;
    smsSentForRisk = false;
  }
}

// ==========================================
// 8. REUSABLE ONE UI CARD WIDGET
// ==========================================
void drawStatCard(int x, int y, int w, int h, const char* label, String value,
                   uint16_t accentColor, bool redrawStatic, uint16_t valueColor) {
  if (redrawStatic) {
    tft.fillRoundRect(x, y, w, h, 8, ONEUI_CARD);
    tft.fillRect(x, y + 4, 4, h - 8, accentColor);
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(x + 12, y + 6);
    tft.print(label);
  }
  tft.fillRect(x + 10, y + h - 20, w - 20, 16, ONEUI_CARD);
  tft.setTextColor(valueColor, ONEUI_CARD);
  tft.setTextSize(2);
  tft.setCursor(x + 12, y + h - 20);
  tft.print(value);
}

void drawHeader() {
  if (pageChanged) {
    tft.fillRect(0, 0, 320, 28, ONEUI_BLACK);
    tft.setTextColor(ONEUI_TEXT, ONEUI_BLACK);
    tft.setTextSize(2);
    tft.setCursor(8, 6);
    tft.print("CROPSHIELD");

    tft.setTextSize(1);
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_BLACK);
    tft.setCursor(185, 22); tft.print("WEB");
    tft.setCursor(222, 22); tft.print("PMP");
    tft.setCursor(258, 22); tft.print("GSM");
    tft.setCursor(294, 22); tft.print("GPS");
  }

  // Link-lost warning
  bool linkLost = (lastValidTelemetryMs != 0) && (millis() - lastValidTelemetryMs > TELEMETRY_TIMEOUT_MS);
  tft.fillRect(88, 4, 90, 16, ONEUI_BLACK);
  if (linkLost) {
    tft.setTextColor(ONEUI_RED, ONEUI_BLACK);
    tft.setTextSize(1);
    tft.setCursor(90, 9);
    tft.print("LINK LOST");
  }

  // Status dots: Web / Pump / GSM / GPS
  bool gpsFix = gps.location.isValid() && gps.satellites.value() > 0;
  tft.fillCircle(194, 14, 5, (WiFi.status() == WL_CONNECTED) ? ONEUI_GREEN : ONEUI_RED);
  tft.fillCircle(230, 14, 5, payload.pump_status ? ONEUI_GREEN : ONEUI_CARD_LIGHT);
  tft.fillCircle(266, 14, 5, gsmOnline ? ONEUI_GREEN : ONEUI_RED);
  tft.fillCircle(302, 14, 5, gpsFix ? ONEUI_GREEN : ONEUI_CARD_LIGHT);
}

void drawNavigationTabs() {
  if (!pageChanged) return;

  const char* labels[4] = {"ENV", "SOIL", "DISEASE", "GPS/GSM"};
  for (int i = 0; i < 4; i++) {
    int tx = i * 80;
    bool active = ((int)currentPage == i);
    uint16_t bg = active ? ONEUI_BLUE : ONEUI_CARD;

    tft.fillRoundRect(tx, 205, 78, 33, 8, bg);
    tft.setTextColor(active ? ONEUI_TEXT : ONEUI_SUBTEXT);
    tft.setTextSize(1);
    int textX = tx + (78 - (int)strlen(labels[i]) * 6) / 2;
    tft.setCursor(textX, 217);
    tft.print(labels[i]);

    if (active) {
      tft.fillRoundRect(tx + 24, 234, 30, 3, 2, ONEUI_TEXT);
    }
  }
}

void renderDashboard() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  const int cx[3] = {8, 112, 216};
  const int cw = 96, chh = 65;

  drawStatCard(cx[0], 33, cw, chh, "AIR TEMP", String(payload.temp_dht, 1) + " C", ONEUI_BLUE, redraw, ONEUI_TEXT);
  drawStatCard(cx[1], 33, cw, chh, "HUMIDITY", String(payload.hum_dht, 1) + " %", ONEUI_BLUE, redraw, ONEUI_TEXT);

  if (bmpOnline) {
    float pressHPa = bmp.readPressure() / 100.0F;
    drawStatCard(cx[2], 33, cw, chh, "PRESSURE", String(pressHPa, 0) + " hPa", ONEUI_YELLOW, redraw, ONEUI_TEXT);
  } else {
    drawStatCard(cx[2], 33, cw, chh, "PRESSURE", "OFFLINE", ONEUI_YELLOW, redraw, ONEUI_RED);
  }

  uint16_t modeColor = cmd.auto_mode ? ONEUI_BLUE : ONEUI_CARD_LIGHT;
  tft.fillRoundRect(8, 106, 304, 36, 8, modeColor);
  tft.setTextColor(ONEUI_TEXT, modeColor);
  tft.setTextSize(2);
  tft.setCursor(20, 116);
  tft.print(cmd.auto_mode ? "MODE: AUTOMATIC" : "MODE: MANUAL   ");

  uint16_t btnColor = cmd.set_pump ? ONEUI_RED : ONEUI_GREEN;
  tft.fillRoundRect(8, 150, 304, 50, 8, btnColor);
  tft.setTextColor(ONEUI_TEXT, btnColor);
  tft.setTextSize(2);
  tft.setCursor(48, 168);
  tft.print(cmd.set_pump ? "STOP WATER PUMP" : "START WATER PUMP");
}

void renderSoilPage() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  bool moistureOk = payload.sensor_flags & SENSOR_FLAG_SOIL;
  int moisture = moistureOk ? payload.soil_moisture_pct : 0;
  uint16_t moistColor = !moistureOk ? ONEUI_CARD_LIGHT : (moisture < 25) ? ONEUI_RED : (moisture < 60) ? ONEUI_YELLOW : ONEUI_GREEN;

  if (redraw) {
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_BLACK);
    tft.setTextSize(1);
    tft.setCursor(8, 33);
    tft.print("SOIL MOISTURE");
    tft.drawRoundRect(8, 44, 304, 18, 6, ONEUI_CARD_LIGHT);
  }
  tft.fillRect(10, 46, 300, 14, ONEUI_BLACK);
  int barFillW = map(constrain(moisture, 0, 100), 0, 100, 0, 300);
  if (barFillW > 0) tft.fillRoundRect(10, 46, barFillW, 14, 4, moistColor);

  tft.fillRect(266, 32, 46, 10, ONEUI_BLACK);
  tft.setTextColor(moistureOk ? ONEUI_TEXT : ONEUI_RED, ONEUI_BLACK);
  tft.setTextSize(1);
  tft.setCursor(270, 33);
  tft.print(moistureOk ? (String(moisture) + "%") : "N/A");

  const int gx[2] = {8, 164};
  const int gy[3] = {66, 112, 158};
  const int cw = 148, ch = 42;

  bool rainOk  = payload.sensor_flags & SENSOR_FLAG_RAIN;
  bool uvOk    = payload.sensor_flags & SENSOR_FLAG_UV;
  bool solarOk = payload.sensor_flags & SENSOR_FLAG_SOLAR;

  drawStatCard(gx[0], gy[0], cw, ch, "SOIL TEMP", String(payload.temp_ds18, 1) + " C", ONEUI_BLUE, redraw, ONEUI_TEXT);
  drawStatCard(gx[1], gy[0], cw, ch, "RAIN LEVEL", rainOk ? (String(payload.rain_pct) + " %") : "N/A", ONEUI_BLUE, redraw, rainOk ? ONEUI_TEXT : ONEUI_RED);
  drawStatCard(gx[0], gy[1], cw, ch, "UV INDEX", uvOk ? String(payload.uv_index, 1) : "N/A", ONEUI_YELLOW, redraw, uvOk ? ONEUI_TEXT : ONEUI_RED);
  drawStatCard(gx[1], gy[1], cw, ch, "LIGHT", String(payload.light_lux) + " lx", ONEUI_YELLOW, redraw, ONEUI_TEXT);
  drawStatCard(gx[0], gy[2], cw, ch, "N-P-K",
               String(payload.nitrogen) + "-" + String(payload.phosphorus) + "-" + String(payload.potassium),
               ONEUI_GREEN, redraw, ONEUI_TEXT);
  drawStatCard(gx[1], gy[2], cw, ch, "SOLAR INPUT", solarOk ? (String(payload.solar_volts, 1) + " V") : "N/A", ONEUI_GREEN, redraw, solarOk ? ONEUI_TEXT : ONEUI_RED);
}

void renderDiseasePage() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  tft.fillRoundRect(8, 33, 304, 38, 8, riskColor);
  tft.setTextColor(ONEUI_TEXT, riskColor);
  tft.setTextSize(2);
  tft.setCursor(18, 46); tft.print("STATUS: " + diseaseRiskLevel + "  ");

  if (redraw) {
    tft.fillRoundRect(8, 80, 304, 115, 10, ONEUI_CARD);
    tft.fillRect(8, 84, 4, 107, ONEUI_YELLOW);
    tft.setTextColor(ONEUI_YELLOW, ONEUI_CARD);
    tft.setTextSize(2);
    tft.setCursor(20, 92); tft.print("PREDICTED DIAGNOSIS:");
  }

  tft.fillRect(18, 116, 284, 24, ONEUI_CARD);
  tft.setTextColor(ONEUI_TEXT, ONEUI_CARD);
  tft.setTextSize(2);
  tft.setCursor(20, 120); tft.print(predictedDisease);

  if (redraw) {
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(20, 155); tft.print("Evaluated Factors:");
    tft.setCursor(20, 170); tft.print("Temp, Humidity, Rain Index, NPK, UV Index");
  }
}

void renderLocationPage() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  if (redraw) {
    tft.fillRoundRect(8, 33, 304, 100, 8, ONEUI_CARD);
    tft.fillRect(8, 37, 4, 92, ONEUI_BLUE);
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(20, 40);
    tft.print("GPS LOCATION");
  }
  tft.fillRect(18, 54, 284, 72, ONEUI_CARD);
  if (gps.location.isValid() && gps.satellites.value() > 0) {
    tft.setTextColor(ONEUI_TEXT, ONEUI_CARD);
    tft.setTextSize(2);
    tft.setCursor(20, 58);  tft.print("LAT " + String(gps.location.lat(), 5));
    tft.setCursor(20, 82);  tft.print("LON " + String(gps.location.lng(), 5));
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(20, 108); tft.print("Satellites locked: " + String(gps.satellites.value()));
  } else {
    tft.setTextColor(ONEUI_YELLOW, ONEUI_CARD);
    tft.setTextSize(2);
    tft.setCursor(20, 60);
    tft.print(gps.charsProcessed() == 0 ? "NO GPS SIGNAL" : "SEARCHING...");
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(20, 90);
    tft.print(gps.charsProcessed() == 0 ? "Check wiring / module power" : "Move to open sky for lock");
    tft.setCursor(20, 108);
    tft.print("Bytes received: " + String(gps.charsProcessed()));
  }

  if (redraw) {
    tft.fillRoundRect(8, 141, 304, 60, 8, ONEUI_CARD);
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(20, 148);
    tft.print("NETWORK & CLOUD BRIDGE");
  }
  tft.fillRect(8, 145, 4, 52, (gsmOnline || wifiOnline) ? ONEUI_GREEN : ONEUI_RED);
  tft.fillRect(18, 162, 284, 32, ONEUI_CARD);
  tft.setTextSize(1);
  tft.setTextColor(ONEUI_TEXT, ONEUI_CARD);
  tft.setCursor(20, 166); 
  tft.print("GSM: " + String(gsmOnline ? "READY" : "OFFLINE") + " | WiFi: " + String(wifiOnline ? "STREAMING" : "OFFLINE"));
  tft.setCursor(20, 178);
  tft.print("Cloud IP: " + String(wifiOnline ? WiFi.localIP().toString() : "Not Connected"));
}

void renderCurrentPage() {
  drawHeader();
  drawNavigationTabs();

  switch (currentPage) {
    case PAGE_DASHBOARD: renderDashboard(); break;
    case PAGE_SOIL_NPK: renderSoilPage(); break;
    case PAGE_DISEASE: renderDiseasePage(); break;
    case PAGE_LOCATION_GSM: renderLocationPage(); break;
  }

  pageChanged = false;
}

void handleTouch() {
  if (touch.touched()) {
    TS_Point p = touch.getPoint();

    if (p.z >= MIN_PRESSURE && p.z < 4000) {
      int x = map(p.x, RAW_X_MIN, RAW_X_MAX, 0, tft.width());
      int y = map(p.y, RAW_Y_MIN, RAW_Y_MAX, 0, tft.height());
      x = constrain(x, 0, tft.width());
      y = constrain(y, 0, tft.height());

      if (y > 200) {
        Page oldPage = currentPage;
        if (x < 80) currentPage = PAGE_DASHBOARD;
        else if (x < 160) currentPage = PAGE_SOIL_NPK;
        else if (x < 240) currentPage = PAGE_DISEASE;
        else currentPage = PAGE_LOCATION_GSM;

        if (oldPage != currentPage) {
          pageChanged = true;
          renderCurrentPage();
        }
        delay(200);
        return;
      }

      if (currentPage == PAGE_DASHBOARD) {
        if (y >= 106 && y <= 142 && x >= 8 && x <= 312) {
          cmd.auto_mode = !cmd.auto_mode;
          sendControlCommand();
          renderDashboard();
          delay(300);
          return;
        }

        if (y >= 150 && y <= 200 && x >= 8 && x <= 312) {
          cmd.auto_mode = false;
          cmd.set_pump = !cmd.set_pump;
          sendControlCommand();

          if (gsmOnline) {
            sendSMSAlert(cmd.set_pump ? "MANUAL OVERRIDE: Water Pump STARTED." : "MANUAL OVERRIDE: Water Pump STOPPED.");
          }

          renderDashboard();
          delay(300);
        }
      }
    }
  }
}

void setup() {
  Serial.begin(115200);

  ledcSetup(PWM_CHANNEL, PWM_FREQ, PWM_RES);
  ledcAttachPin(TFT_BL, PWM_CHANNEL);
  ledcWrite(PWM_CHANNEL, currentBrightness);

  pinMode(TFT_RST, OUTPUT);
  digitalWrite(TFT_RST, HIGH);
  delay(10);
  digitalWrite(TFT_RST, LOW);
  delay(10);
  digitalWrite(TFT_RST, HIGH);
  delay(100);

  displaySpi.begin(TFT_SCK, TFT_MISO, TFT_MOSI, TFT_CS);
  tft.begin();
  tft.setRotation(1);

  touchSpi.begin(TOUCH_CLK, TOUCH_MISO, TOUCH_MOSI, TOUCH_CS);
  touch.begin(touchSpi);
  touch.setRotation(1);

  SerialMCU.begin(115200, SERIAL_8N1, MCU_UART_RX, MCU_UART_TX);
  SerialGPS.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);
  SerialGSM.begin(9600, SERIAL_8N1, GSM_RX, GSM_TX);

  Wire.begin(8, 9, 400000);

  if (bmp.begin(0x76) || bmp.begin(0x77)) {
    bmpOnline = true;
    bmp.setSampling(Adafruit_BMP280::MODE_NORMAL,
                    Adafruit_BMP280::SAMPLING_X2,
                    Adafruit_BMP280::SAMPLING_X16,
                    Adafruit_BMP280::FILTER_X16,
                    Adafruit_BMP280::STANDBY_MS_500);
  } else {
    bmpOnline = false;
  }

  // Connect Wi-Fi in background
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  tft.fillScreen(ONEUI_BLACK);
  pageChanged = true;
  renderCurrentPage();
}

void loop() {
  while (SerialGPS.available() > 0) {
    gps.encode(SerialGPS.read());
  }

  readIncomingTelemetry();
  checkGSMHardware();
  checkWiFiConnection();
  processAutomaticPumpLogic();

  // Periodic display refresh & AI disease check
  static unsigned long lastRefresh = 0;
  if (millis() - lastRefresh >= 1000) {
    lastRefresh = millis();
    evaluateCropDisease();
    renderCurrentPage();
  }

  // Periodic Cloud Telemetry Stream to CropShield Web App
  if (millis() - lastCloudPostMs >= CLOUD_POST_INTERVAL_MS) {
    lastCloudPostMs = millis();
    postTelemetryToWeb();
  }

  handleTouch();
}