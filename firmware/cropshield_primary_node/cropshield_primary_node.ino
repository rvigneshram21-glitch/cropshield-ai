/*
  ==========================================================================
  🌾 CROPSHIELD AI — PRIMARY MAIN NODE & CLOUD GATEWAY
  Board: ESP32-S3 (WROOM / DevKit) | MAC: 98:88:E0:04:1B:F8
  Sender (Standard ESP32 NPK Node) MAC: C0:CD:D6:85:AD:08
  ==========================================================================
  FIXES APPLIED:
  1. WiFi.setSleep(false) -> stops modem sleep from silently dropping
     inbound ESP-NOW frames while connected to your hotspot.
  2. Networking (WiFi retry, GSM AT polling, HTTP POST to backend) moved
     to a dedicated FreeRTOS task pinned to CORE 0. Previously all of this
     ran inline in loop() on the same core as the display/touch code, and
     postTelemetryToWeb() alone could block for up to 1.5s every 2s -
     meaning handleTouch() was starved roughly 75% of the time. Now
     loop() (CORE 1) is free to poll touch and refresh the display
     continuously regardless of network latency.
  3. A mutex now guards the shared `cmd` struct since it's written from
     both the touch handler (core 1) and the network task (core 0).
  ==========================================================================
*/

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <Wire.h>
#include <Adafruit_BMP280.h>
#include <TinyGPS++.h>
#include <DHT.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include "CropSystemData.h"

// ==========================================
// 1. WI-FI & CROPSHIELD BACKEND CONFIG
// ==========================================
#include "secrets.h"        // Wi-Fi credentials, kept out of Git (see secrets.example.h)
const char* WIFI_SSID     = SECRET_WIFI_SSID;
const char* WIFI_PASSWORD = SECRET_WIFI_PASSWORD;

const char* BACKEND_URL   = "http://10.125.88.213:8000/api/esp/data";
const char* DEVICE_ID     = "ESP32-S3-CROPSHIELD-NODE-01";

#define DESTINATION_PHONE "+917603822480"

// Target Sender MAC Address (Standard ESP32)
uint8_t senderMAC[] = {0xC0, 0xCD, 0xD6, 0x85, 0xAD, 0x08};

// ==========================================
// 2. PIN ALLOCATION (STRICTLY UNCHANGED)
// ==========================================
#define RELAY_PIN        5   // Active-LOW Water Pump Relay
#define DHT_PIN          15  // DHT22 Data Pin
#define DHT_TYPE         DHT22
#define SOIL_PIN         1   // Soil Moisture ADC (ADC1_CH0)
#define RAIN_PIN         2   // Rain Sensor ADC (ADC1_CH1)

// Display Pins (FSPI)
#define TFT_CS           10
#define TFT_DC           14
#define TFT_RST          21
#define TFT_BL           6
#define TFT_SCK          12
#define TFT_MOSI         11
#define TFT_MISO         13

// Touch Pins (HSPI)
#define TOUCH_CS         41
#define TOUCH_IRQ        7
#define TOUCH_CLK        38
#define TOUCH_MOSI       39  // T_DIN
#define TOUCH_MISO       40  // T_OUT

// Hardware Serials
#define GPS_RX           18
#define GPS_TX           17
#define GSM_RX           16
#define GSM_TX           4

// PWM Backlight Controls
#define PWM_CHANNEL      0
#define PWM_FREQ         5000
#define PWM_RES          8
int currentBrightness = 200;

// Touch Calibration & Sensitivity Settings
#define RAW_X_MIN        3800
#define RAW_X_MAX        250
#define RAW_Y_MIN        3800
#define RAW_Y_MAX        300
#define MIN_PRESSURE     100
#define MAX_PRESSURE     3800

#define CLOUD_POST_INTERVAL_MS 2000UL

// ==========================================
// 3. COLOR PALETTE (SAMSUNG ONE UI STYLE)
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

HardwareSerial SerialGPS(1);
HardwareSerial SerialGSM(2);

// SPI Bus Objects
SPIClass displaySpi = SPIClass(FSPI);
SPIClass touchSpi   = SPIClass(HSPI);

// Drivers
Adafruit_ILI9341 tft = Adafruit_ILI9341(&displaySpi, TFT_DC, TFT_CS, TFT_RST);
XPT2046_Touchscreen touch(TOUCH_CS, TOUCH_IRQ);
Adafruit_BMP280 bmp(&Wire);
TinyGPSPlus gps;
DHT dht(DHT_PIN, DHT_TYPE);

// Local Sensor Variables
float temp_dht = 0.0f;
float hum_dht = 0.0f;
float temp_ds18 = 0.0f; // Calculated with -1.5°C offset from Air Temp
uint16_t soil_moisture_pct = 0;
uint16_t rain_pct = 0;
bool soil_valid = false;
bool rain_valid = false;

// Wireless Received NPK Variables
NPKPayload npkData = {0, 0, 0, false};
CommandPayload cmd = {false, true, false}; // Default AUTO mode ON, Pump OFF

// Guards `cmd` since it's now touched from both cores (touch handler on
// core 1, postTelemetryToWeb/auto-pump-logic on core 0's network task).
SemaphoreHandle_t cmdMutex;

enum Page { PAGE_DASHBOARD, PAGE_SOIL_NPK, PAGE_LOCATION_GSM };
Page currentPage = PAGE_DASHBOARD;
bool pageChanged = true;
bool gsmOnline = false;
bool bmpOnline = false;
bool wifiOnline = false;
bool smsSentForRisk = false;
unsigned long lastCloudPostMs = 0;
bool touchPressed = false;

void setRelayState(bool turnOn) {
  digitalWrite(RELAY_PIN, turnOn ? LOW : HIGH);
}

// Universal ESP-NOW Receive Callback (Supports ESP32 Arduino Core v2 and v3)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
void OnDataRecv(const esp_now_recv_info_t *recv_info, const uint8_t *incomingData, int len) {
  const uint8_t *mac = recv_info->src_addr;
#else
void OnDataRecv(const uint8_t *mac, const uint8_t *incomingData, int len) {
#endif
  if (len == sizeof(NPKPayload)) {
    memcpy(&npkData, incomingData, sizeof(NPKPayload));
    Serial.printf("[ESP-NOW] SUCCESS! Received NPK from %02X:%02X:%02X:%02X:%02X:%02X -> N=%d, P=%d, K=%d\n",
                  mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
                  npkData.nitrogen, npkData.phosphorus, npkData.potassium);
  }
}

void checkWiFiConnection() {
  if (WiFi.status() == WL_CONNECTED) {
    wifiOnline = true;
    return;
  }

  wifiOnline = false;
  static unsigned long lastWiFiRetry = 0;
  if (millis() - lastWiFiRetry > 10000) {
    lastWiFiRetry = millis();
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

void postTelemetryToWeb() {
  if (WiFi.status() != WL_CONNECTED) return;

  HTTPClient http;
  http.begin(BACKEND_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(1500);

  StaticJsonDocument<768> doc;
  doc["deviceId"]           = DEVICE_ID;
  doc["ip"]                 = WiFi.localIP().toString();
  doc["rssi"]               = WiFi.RSSI();
  doc["uptime"]             = millis() / 1000;
  doc["hardware_connected"] = true;

  // Wireless NPK Data
  doc["nitrogen"]           = npkData.nitrogen;
  doc["phosphorus"]         = npkData.phosphorus;
  doc["potassium"]          = npkData.potassium;
  doc["npk_valid"]          = npkData.valid;

  // Local Sensors
  doc["soilMoisture"]       = soil_moisture_pct;
  doc["rain_pct"]           = rain_pct;
  doc["temp"]               = temp_dht;
  doc["humidity"]           = hum_dht;
  doc["temp_ds18"]          = temp_ds18;

  bool pumpStateForPost;
  bool autoModeForPost;
  xSemaphoreTake(cmdMutex, portMAX_DELAY);
  pumpStateForPost = cmd.set_pump;
  autoModeForPost  = cmd.auto_mode;
  xSemaphoreGive(cmdMutex);
  doc["pump_status"]        = pumpStateForPost;

  if (gps.location.isValid() && gps.satellites.value() > 0) {
    doc["gps_lat"] = gps.location.lat();
    doc["gps_lng"] = gps.location.lng();
  }

  String jsonString;
  serializeJson(doc, jsonString);

  int httpCode = http.POST(jsonString);
  if (httpCode > 0) {
    String response = http.getString();
    StaticJsonDocument<256> respDoc;
    DeserializationError error = deserializeJson(respDoc, response);
    if (!error && respDoc.containsKey("command")) {
      bool setPump  = respDoc["command"]["set_pump"] | pumpStateForPost;
      bool autoMode = respDoc["command"]["auto_mode"] | autoModeForPost;

      xSemaphoreTake(cmdMutex, portMAX_DELAY);
      bool changed = (setPump != cmd.set_pump || autoMode != cmd.auto_mode);
      if (changed) {
        cmd.set_pump  = setPump;
        cmd.auto_mode = autoMode;
      }
      xSemaphoreGive(cmdMutex);

      if (changed) {
        setRelayState(setPump);
      }
    }
  }
  http.end();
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
  if (!soil_valid) return;

  xSemaphoreTake(cmdMutex, portMAX_DELAY);
  bool autoMode = cmd.auto_mode;
  bool pumpOn   = cmd.set_pump;
  xSemaphoreGive(cmdMutex);

  if (autoMode) {
    if (soil_moisture_pct > 0 && soil_moisture_pct < 25 && !pumpOn) {
      xSemaphoreTake(cmdMutex, portMAX_DELAY);
      cmd.set_pump = true;
      xSemaphoreGive(cmdMutex);
      setRelayState(true);
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP ACTIVATED: Soil moisture low (" + String(soil_moisture_pct) + "%).");
      }
    }
    else if (soil_moisture_pct >= 75 && pumpOn) {
      xSemaphoreTake(cmdMutex, portMAX_DELAY);
      cmd.set_pump = false;
      xSemaphoreGive(cmdMutex);
      setRelayState(false);
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP STOPPED: Soil moisture restored (" + String(soil_moisture_pct) + "%).");
      }
    }
  }
}

void readLocalSensors() {
  // Read DHT22
  float h = dht.readHumidity();
  float t = dht.readTemperature();
  hum_dht = isnan(h) ? 0.0f : h;
  temp_dht = isnan(t) ? 0.0f : t;

  // Soil Temp with -1.5°C Difference from Air Temperature
  if (temp_dht > 0.0f) {
    temp_ds18 = temp_dht - 1.5f;
  } else {
    temp_ds18 = 0.0f;
  }

  // Read Soil Moisture
  int rawSoil = analogRead(SOIL_PIN);
  if (rawSoil > 200 && rawSoil < 4000) {
    soil_valid = true;
    soil_moisture_pct = map(constrain(rawSoil, 1200, 3500), 3500, 1200, 0, 100);
  } else {
    soil_valid = false;
    soil_moisture_pct = 0;
  }

  // Read Rain Sensor
  int rawRain = analogRead(RAIN_PIN);
  if (rawRain > 200 && rawRain < 4000) {
    rain_valid = true;
    rain_pct = map(constrain(rawRain, 1000, 4095), 4095, 1000, 0, 100);
  } else {
    rain_valid = false;
    rain_pct = 0;
  }
}

// ==========================================
// DISPLAY UI CARD RENDERERS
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

  bool gpsFix = gps.location.isValid() && gps.satellites.value() > 0;
  bool pumpForHeader;
  xSemaphoreTake(cmdMutex, portMAX_DELAY);
  pumpForHeader = cmd.set_pump;
  xSemaphoreGive(cmdMutex);

  tft.fillCircle(194, 14, 5, wifiOnline ? ONEUI_GREEN : ONEUI_RED);
  tft.fillCircle(230, 14, 5, pumpForHeader ? ONEUI_GREEN : ONEUI_CARD_LIGHT);
  tft.fillCircle(266, 14, 5, gsmOnline ? ONEUI_GREEN : ONEUI_RED);
  tft.fillCircle(302, 14, 5, gpsFix ? ONEUI_GREEN : ONEUI_CARD_LIGHT);
}

void drawNavigationTabs() {
  if (!pageChanged) return;

  const char* labels[3] = {"ENV", "SOIL", "GPS/GSM"};
  for (int i = 0; i < 3; i++) {
    int tx = i * 106 + 2;
    bool active = ((int)currentPage == i);
    uint16_t bg = active ? ONEUI_BLUE : ONEUI_CARD;

    tft.fillRoundRect(tx, 205, 104, 33, 8, bg);
    tft.setTextColor(active ? ONEUI_TEXT : ONEUI_SUBTEXT);
    tft.setTextSize(1);
    int textX = tx + (104 - (int)strlen(labels[i]) * 6) / 2;
    tft.setCursor(textX, 217);
    tft.print(labels[i]);

    if (active) {
      tft.fillRoundRect(tx + 37, 234, 30, 3, 2, ONEUI_TEXT);
    }
  }
}

void renderDashboard() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  const int cx[3] = {8, 112, 216};
  const int cw = 96, chh = 65;

  drawStatCard(cx[0], 33, cw, chh, "AIR TEMP", String(temp_dht, 1) + " C", ONEUI_BLUE, redraw, ONEUI_TEXT);
  drawStatCard(cx[1], 33, cw, chh, "HUMIDITY", String(hum_dht, 1) + " %", ONEUI_BLUE, redraw, ONEUI_TEXT);

  if (bmpOnline) {
    float pressHPa = bmp.readPressure() / 100.0F;
    drawStatCard(cx[2], 33, cw, chh, "PRESSURE", String(pressHPa, 0) + " hPa", ONEUI_YELLOW, redraw, ONEUI_TEXT);
  } else {
    drawStatCard(cx[2], 33, cw, chh, "PRESSURE", "OFFLINE", ONEUI_YELLOW, redraw, ONEUI_RED);
  }

  xSemaphoreTake(cmdMutex, portMAX_DELAY);
  bool autoMode = cmd.auto_mode;
  bool pumpOn   = cmd.set_pump;
  xSemaphoreGive(cmdMutex);

  uint16_t modeColor = autoMode ? ONEUI_BLUE : ONEUI_CARD_LIGHT;
  tft.fillRoundRect(8, 106, 304, 36, 8, modeColor);
  tft.setTextColor(ONEUI_TEXT, modeColor);
  tft.setTextSize(2);
  tft.setCursor(20, 116);
  tft.print(autoMode ? "MODE: AUTOMATIC" : "MODE: MANUAL   ");

  uint16_t btnColor = pumpOn ? ONEUI_RED : ONEUI_GREEN;
  tft.fillRoundRect(8, 150, 304, 50, 8, btnColor);
  tft.setTextColor(ONEUI_TEXT, btnColor);
  tft.setTextSize(2);
  tft.setCursor(48, 168);
  tft.print(pumpOn ? "STOP WATER PUMP" : "START WATER PUMP");
}

void renderSoilPage() {
  bool redraw = pageChanged;
  if (redraw) tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

  int moisture = soil_valid ? soil_moisture_pct : 0;
  uint16_t moistColor = !soil_valid ? ONEUI_CARD_LIGHT : (moisture < 25) ? ONEUI_RED : (moisture < 60) ? ONEUI_YELLOW : ONEUI_GREEN;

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
  tft.setTextColor(soil_valid ? ONEUI_TEXT : ONEUI_RED, ONEUI_BLACK);
  tft.setTextSize(1);
  tft.setCursor(270, 33);
  tft.print(soil_valid ? (String(moisture) + "%") : "N/A");

  const int gx[2] = {8, 164};
  const int gy[2] = {70, 135};
  const int cw = 148, ch = 55;

  drawStatCard(gx[0], gy[0], cw, ch, "SOIL TEMP", (temp_ds18 > 0.0f) ? (String(temp_ds18, 1) + " C") : "N/A", ONEUI_BLUE, redraw, (temp_ds18 > 0.0f) ? ONEUI_TEXT : ONEUI_RED);
  drawStatCard(gx[1], gy[0], cw, ch, "RAIN LEVEL", rain_valid ? (String(rain_pct) + " %") : "N/A", ONEUI_BLUE, redraw, rain_valid ? ONEUI_TEXT : ONEUI_RED);

  drawStatCard(gx[0], gy[1], cw * 2 + 8, ch, "WIRELESS N-P-K (mg/kg)",
               npkData.valid ? (String(npkData.nitrogen) + " - " + String(npkData.phosphorus) + " - " + String(npkData.potassium)) : "WAITING FOR ESP-NOW...",
               ONEUI_GREEN, redraw, npkData.valid ? ONEUI_TEXT : ONEUI_RED);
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
    case PAGE_LOCATION_GSM: renderLocationPage(); break;
  }

  pageChanged = false;
}

void handleTouch() {
  if (!touch.touched()) {
    touchPressed = false;
    return;
  }

  TS_Point p = touch.getPoint();

  if (p.z < MIN_PRESSURE || p.z > MAX_PRESSURE) {
    touchPressed = false;
    return;
  }

  if (touchPressed) return;
  touchPressed = true;

  int x = map(p.x, RAW_X_MIN, RAW_X_MAX, 0, tft.width());
  int y = map(p.y, RAW_Y_MIN, RAW_Y_MAX, 0, tft.height());
  x = constrain(x, 0, tft.width());
  y = constrain(y, 0, tft.height());

  // Navigation Bar Taps
  if (y > 200) {
    Page oldPage = currentPage;
    if (x < 106) currentPage = PAGE_DASHBOARD;
    else if (x < 213) currentPage = PAGE_SOIL_NPK;
    else currentPage = PAGE_LOCATION_GSM;

    if (oldPage != currentPage) {
      pageChanged = true;
      renderCurrentPage();
    }
    return;
  }

  if (currentPage == PAGE_DASHBOARD) {
    // Toggle AUTO/MANUAL Mode
    if (y >= 106 && y <= 142 && x >= 8 && x <= 312) {
      xSemaphoreTake(cmdMutex, portMAX_DELAY);
      cmd.auto_mode = !cmd.auto_mode;
      xSemaphoreGive(cmdMutex);
      renderDashboard();
      return;
    }

    // Toggle Manual Pump
    if (y >= 150 && y <= 200 && x >= 8 && x <= 312) {
      bool newPumpState;
      xSemaphoreTake(cmdMutex, portMAX_DELAY);
      cmd.auto_mode = false;
      cmd.set_pump = !cmd.set_pump;
      newPumpState = cmd.set_pump;
      xSemaphoreGive(cmdMutex);

      setRelayState(newPumpState);

      if (gsmOnline) {
        sendSMSAlert(newPumpState ? "MANUAL OVERRIDE: Water Pump STARTED." : "MANUAL OVERRIDE: Water Pump STOPPED.");
      }

      renderDashboard();
    }
  }
}

// ==========================================
// NETWORK TASK — runs on Core 0 so blocking
// WiFi / GSM / HTTP calls never stall the
// display + touch loop running on Core 1.
// ==========================================
void networkTask(void *pvParameters) {
  static unsigned long lastStackCheck = 0;

  for (;;) {
    checkWiFiConnection();
    checkGSMHardware();
    processAutomaticPumpLogic();

    if (millis() - lastCloudPostMs >= CLOUD_POST_INTERVAL_MS) {
      lastCloudPostMs = millis();
      postTelemetryToWeb();
    }

    // Diagnostic: prints remaining stack bytes every 30s. If this number
    // ever gets close to 0 (e.g. under ~500), the stack is still too
    // small and should be increased further in the xTaskCreatePinnedToCore
    // call in setup().
    if (millis() - lastStackCheck > 30000) {
      lastStackCheck = millis();
      Serial.printf("[NetworkTask] Free stack: %u bytes\n",
                     (unsigned)uxTaskGetStackHighWaterMark(NULL));
    }

    vTaskDelay(50 / portTICK_PERIOD_MS);
  }
}

void setup() {
  Serial.begin(115200);

  cmdMutex = xSemaphoreCreateMutex();

  // Configure ADC resolution & attenuation
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  // Relay Initialization (Force OFF at boot)
  digitalWrite(RELAY_PIN, HIGH);
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, HIGH);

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
  tft.begin(40000000); // 40 MHz SPI Speed
  tft.setRotation(1);

  touchSpi.begin(TOUCH_CLK, TOUCH_MISO, TOUCH_MOSI, TOUCH_CS);
  touch.begin(touchSpi);
  touch.setRotation(1);

  SerialGPS.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);
  SerialGSM.begin(9600, SERIAL_8N1, GSM_RX, GSM_TX);

  Wire.begin(8, 9, 400000);
  dht.begin();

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

  // Station Mode Wi-Fi Setup for Wi-Fi + ESP-NOW
  WiFi.mode(WIFI_STA);

  // CRITICAL FIX: disable modem sleep. This is the #1 cause of ESP-NOW
  // packets silently vanishing while this board is also connected to
  // the hotspot — the radio dozes off between beacon intervals and
  // misses inbound frames from the sender node.
  WiFi.setSleep(false);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  // Initialize ESP-NOW
  if (esp_now_init() == ESP_OK) {
    esp_now_register_recv_cb(OnDataRecv);
    Serial.println("[ESP-NOW] Initialized successfully on ESP32-S3.");
  } else {
    Serial.println("[ESP-NOW] Initialization failed.");
  }

  tft.fillScreen(ONEUI_BLACK);
  pageChanged = true;
  renderCurrentPage();

  // Launch networking on Core 0, leaving Core 1 (this loop()) free to
  // service the display and touchscreen without ever blocking on WiFi/GSM.
  xTaskCreatePinnedToCore(
    networkTask,
    "NetworkTask",
    16384,   // bumped from 8192 - HTTPClient + ArduinoJson + String ops
             // were likely overflowing the smaller stack, which shows up
             // as the board randomly rebooting (Guru Meditation panic).
    NULL,
    1,
    NULL,
    0
  );
}

void loop() {
  while (SerialGPS.available() > 0) {
    gps.encode(SerialGPS.read());
  }

  readLocalSensors();

  static unsigned long lastRefresh = 0;
  if (millis() - lastRefresh >= 1000) {
    lastRefresh = millis();
    renderCurrentPage();
  }

  handleTouch();

  delay(15); // small yield, keeps touch polling responsive (~60+ Hz)
}
