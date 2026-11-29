#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <Wire.h>
#include <Adafruit_BMP280.h>
#include <TinyGPS++.h>
#include "CropSystemData.h"

// ==========================================
// TARGET MOBILE NUMBER FOR GSM ALERTS
// ==========================================
#define DESTINATION_PHONE "+919876543210"

// ==========================================
// DEDICATED DISPLAY SPI PINS (FSPI BUS)
// ==========================================
#define TFT_CS     10
#define TFT_DC     14
#define TFT_RST    15
#define TFT_BL     6
#define TFT_SCK    12
#define TFT_MOSI   11
#define TFT_MISO   13

// ==========================================
// DEDICATED TOUCH SPI PINS (HSPI BUS)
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

// ==========================================
// COLOR PALETTE (SAMSUNG ONE UI STYLE)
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
// MCU & PERIPHERAL SERIAL PINS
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
CommandPayload cmd = {START_BYTE_CMD, false, true, false, 0, END_BYTE_CMD}; // Default to AUTO mode, Pump OFF

enum Page { PAGE_DASHBOARD, PAGE_SOIL_NPK, PAGE_DISEASE, PAGE_LOCATION_GSM };
Page currentPage = PAGE_DASHBOARD;
bool pageChanged = true;
bool gsmOnline = false;
bool bmpOnline = false;
bool smsSentForRisk = false;

// ==========================================
// MCU LINK HEALTH (drives the status dot + offline banner)
// ==========================================
uint8_t sensorBuf[sizeof(SensorPayload)];
uint8_t sensorBufLen = 0;
unsigned long lastTelemetryTime = 0;
bool mcuLinkOnline = false;
bool lastDrawnLinkState = true; // force first draw to differ

String diseaseRiskLevel = "LOW RISK";
String predictedDisease = "Conditions Optimal";
uint16_t riskColor = ONEUI_GREEN;

// Sends the current command state. Called both on state changes (for
// instant feedback) AND on a fixed heartbeat interval (see loop()).
// The heartbeat is the key fix: if a single packet is lost/corrupted,
// the secondary board self-corrects within CMD_HEARTBEAT_MS instead of
// leaving the pump stuck in whatever state it last validated.
void sendControlCommand() {
  cmd.checksum = computeCommandChecksum(cmd);
  SerialMCU.write((uint8_t*)&cmd, sizeof(CommandPayload));
}

// Byte-by-byte parser with checksum validation and automatic resync.
void readIncomingTelemetry() {
  while (SerialMCU.available()) {
    uint8_t b = SerialMCU.read();

    if (sensorBufLen == 0 && b != START_BYTE_SENSOR) {
      continue;
    }

    sensorBuf[sensorBufLen++] = b;

    if (sensorBufLen == sizeof(SensorPayload)) {
      SensorPayload incoming;
      memcpy(&incoming, sensorBuf, sizeof(SensorPayload));

      bool valid = (incoming.start_marker == START_BYTE_SENSOR) &&
                   (incoming.end_marker == END_BYTE_SENSOR) &&
                   (incoming.checksum == computeSensorChecksum(incoming));

      if (valid) {
        payload = incoming;
        lastTelemetryTime = millis();
        mcuLinkOnline = true;
        sensorBufLen = 0;
      } else {
        memmove(sensorBuf, sensorBuf + 1, sensorBufLen - 1);
        sensorBufLen--;
      }
    }
  }

  if (mcuLinkOnline && millis() - lastTelemetryTime > LINK_TIMEOUT_MS) {
    mcuLinkOnline = false;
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

// AUTOMATIC PUMP LOGIC BASED ON SOIL MOISTURE
void processAutomaticPumpLogic() {
  // Don't make automatic decisions on stale/absent sensor data.
  if (!mcuLinkOnline) return;

  if (cmd.auto_mode) {
    if (payload.soil_moisture_pct > 0 && payload.soil_moisture_pct < 25 && !cmd.set_pump) {
      cmd.set_pump = true;
      sendControlCommand();
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP ACTIVATED: Soil moisture critical (" + String(payload.soil_moisture_pct) + "%).");
      }
    } else if (payload.soil_moisture_pct >= 75 && cmd.set_pump) {
      cmd.set_pump = false;
      sendControlCommand();
      if (gsmOnline) {
        sendSMSAlert("AUTO PUMP STOPPED: Soil moisture optimal (" + String(payload.soil_moisture_pct) + "%).");
      }
    }
  }
}

void evaluateCropDisease() {
  if (!mcuLinkOnline) return; // don't diagnose off stale data

  float bmpTemp = bmpOnline ? bmp.readTemperature() : payload.temp_dht;
  float avgTemp = (payload.temp_dht + bmpTemp) / 2.0f;
  float avgHum = payload.hum_dht;

  if (avgHum > 80.0f && avgTemp >= 18.0f && avgTemp <= 26.0f && payload.rain_pct > 40) {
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
  } else if (payload.soil_moisture_pct < 20 && avgTemp > 32.0f) {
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

void drawHeader() {
  if (pageChanged) {
    tft.fillRect(0, 0, 320, 28, ONEUI_BLACK);
    tft.setTextColor(ONEUI_TEXT, ONEUI_BLACK);
    tft.setTextSize(2);
    tft.setCursor(10, 6);
    tft.print("CROP AI MONITOR");
  }
  // Pump status dot
  tft.fillCircle(300, 14, 6, payload.pump_status ? ONEUI_GREEN : ONEUI_CARD_LIGHT);
  // MCU link status dot (the thing that was invisible before this fix -
  // now you can SEE when the two boards lose sync instead of guessing)
  tft.fillCircle(278, 14, 6, mcuLinkOnline ? ONEUI_GREEN : ONEUI_RED);
}

void drawNavigationTabs() {
  if (!pageChanged) return;

  uint16_t c1 = (currentPage == PAGE_DASHBOARD) ? ONEUI_BLUE : ONEUI_CARD;
  uint16_t c2 = (currentPage == PAGE_SOIL_NPK) ? ONEUI_BLUE : ONEUI_CARD;
  uint16_t c3 = (currentPage == PAGE_DISEASE) ? ONEUI_BLUE : ONEUI_CARD;
  uint16_t c4 = (currentPage == PAGE_LOCATION_GSM) ? ONEUI_BLUE : ONEUI_CARD;

  tft.fillRoundRect(0, 205, 78, 33, 8, c1);
  tft.fillRoundRect(80, 205, 78, 33, 8, c2);
  tft.fillRoundRect(160, 205, 78, 33, 8, c3);
  tft.fillRoundRect(240, 205, 78, 33, 8, c4);

  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(26, 217); tft.print("ENV");
  tft.setCursor(104, 217); tft.print("SOIL");
  tft.setCursor(176, 217); tft.print("DISEASE");
  tft.setCursor(256, 217); tft.print("GPS/GSM");
}

// Thin banner shown under the header whenever the secondary board's
// telemetry is stale/absent, so readings are never trusted silently.
void drawLinkBanner() {
  if (mcuLinkOnline == lastDrawnLinkState && !pageChanged) return;
  lastDrawnLinkState = mcuLinkOnline;

  if (!mcuLinkOnline) {
    tft.fillRect(0, 29, 320, 16, ONEUI_RED);
    tft.setTextColor(ONEUI_TEXT, ONEUI_RED);
    tft.setTextSize(1);
    tft.setCursor(8, 34);
    tft.print("NO SIGNAL FROM SENSOR BOARD - READINGS MAY BE STALE");
  } else if (pageChanged) {
    tft.fillRect(0, 29, 320, 16, ONEUI_BLACK);
  }
}

void renderDashboard() {
  int top = mcuLinkOnline ? 29 : 45;
  int bannerHeight = mcuLinkOnline ? 0 : 16;

  if (pageChanged) {
    tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);

    tft.fillRoundRect(8, top + 4, 148, 65, 10, ONEUI_CARD);
    tft.setTextColor(ONEUI_BLUE, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(16, top + 11); tft.print("AIR TEMP & HUM");

    tft.fillRoundRect(164, top + 4, 148, 65, 10, ONEUI_CARD);
    tft.setTextColor(ONEUI_YELLOW, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(172, top + 11); tft.print("BARO PRESSURE");
  }

  tft.setTextSize(2);
  tft.setTextColor(ONEUI_TEXT, ONEUI_CARD);
  tft.setCursor(16, top + 25); tft.print(String(payload.temp_dht, 1) + " C   ");
  tft.setCursor(16, top + 45); tft.print(String(payload.hum_dht, 1) + " %   ");

  tft.setCursor(172, top + 31);
  if (bmpOnline) {
    float pressHPa = bmp.readPressure() / 100.0F;
    tft.print(String(pressHPa, 1) + " hPa ");
  } else {
    tft.setTextColor(ONEUI_RED, ONEUI_CARD);
    tft.print("ERR/OFF");
  }

  // AUTO / MANUAL MODE BUTTON
  uint16_t modeColor = cmd.auto_mode ? ONEUI_BLUE : ONEUI_CARD_LIGHT;
  tft.fillRoundRect(8, top + 74, 304, 40, 8, modeColor);
  tft.setTextColor(ONEUI_TEXT, modeColor);
  tft.setTextSize(2);
  tft.setCursor(20, top + 86);
  tft.print(cmd.auto_mode ? "MODE: AUTOMATIC (MOISTURE)" : "MODE: MANUAL OVERRIDE");

  // PUMP CONTROL BUTTON
  uint16_t btnColor = cmd.set_pump ? ONEUI_RED : ONEUI_GREEN;
  tft.fillRoundRect(8, top + 119, 304, 52, 8, btnColor);
  tft.setTextColor(ONEUI_TEXT, btnColor);
  tft.setTextSize(2);
  tft.setCursor(45, top + 136);
  tft.print(cmd.set_pump ? "STOP WATER PUMP " : "START WATER PUMP");
}

void renderSoilPage() {
  if (pageChanged) {
    tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);
    tft.setTextColor(ONEUI_GREEN, ONEUI_BLACK);
    tft.setTextSize(2);
    tft.setCursor(10, 35); tft.print("SOIL & ENVIRONMENT");
  }

  tft.setTextColor(ONEUI_TEXT, ONEUI_BLACK);
  tft.setTextSize(2);
  tft.setCursor(10, 60);  tft.print("Moisture: " + String(payload.soil_moisture_pct) + "%   ");
  tft.setCursor(10, 82);  tft.print("Soil Temp: " + String(payload.temp_ds18, 1) + " C   ");
  tft.setCursor(10, 104); tft.print("Rain Level: " + String(payload.rain_pct) + "%   ");
  tft.setCursor(10, 126); tft.print("UV Index: " + String(payload.uv_index, 1) + " (" + String(payload.light_lux) + " lx) ");
  tft.setCursor(10, 148); tft.print("N:" + String(payload.nitrogen) + " P:" + String(payload.phosphorus) + " K:" + String(payload.potassium) + "  ");
  tft.setCursor(10, 170); tft.print("Solar Input: " + String(payload.solar_volts, 1) + " V   ");
}

void renderDiseasePage() {
  if (pageChanged) {
    tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);
  }

  tft.fillRoundRect(8, 35, 304, 38, 8, riskColor);
  tft.setTextColor(ONEUI_TEXT, riskColor);
  tft.setTextSize(2);
  tft.setCursor(18, 46); tft.print("STATUS: " + diseaseRiskLevel + "  ");

  if (pageChanged) {
    tft.fillRoundRect(8, 80, 304, 115, 10, ONEUI_CARD);
    tft.setTextColor(ONEUI_YELLOW, ONEUI_CARD);
    tft.setTextSize(2);
    tft.setCursor(18, 92); tft.print("PREDICTED DIAGNOSIS:");
  }

  tft.setTextColor(ONEUI_TEXT, ONEUI_CARD);
  tft.setTextSize(2);
  tft.setCursor(18, 120); tft.print(predictedDisease + "    ");

  if (pageChanged) {
    tft.setTextColor(ONEUI_SUBTEXT, ONEUI_CARD);
    tft.setTextSize(1);
    tft.setCursor(18, 155); tft.print("Evaluated Factors:");
    tft.setCursor(18, 170); tft.print("Temp, Humidity, Rain Index, NPK, UV Index");
  }
}

void renderLocationPage() {
  if (pageChanged) {
    tft.fillRect(0, 29, 320, 174, ONEUI_BLACK);
    tft.setTextColor(ONEUI_BLUE, ONEUI_BLACK);
    tft.setTextSize(2);
    tft.setCursor(10, 38); tft.print("GPS LOCATION & COMM");
  }

  tft.setTextSize(2);
  if (gps.location.isValid() && gps.satellites.value() > 0) {
    tft.setTextColor(ONEUI_TEXT, ONEUI_BLACK);
    tft.setCursor(10, 72);  tft.print("LAT: " + String(gps.location.lat(), 6) + "  ");
    tft.setCursor(10, 102); tft.print("LON: " + String(gps.location.lng(), 6) + "  ");
    tft.setCursor(10, 132); tft.print("SATS: " + String(gps.satellites.value()) + "  ");
  } else {
    tft.setTextColor(ONEUI_YELLOW, ONEUI_BLACK);
    if (gps.charsProcessed() == 0) {
      tft.setCursor(10, 72);  tft.print("GPS HW: NO SERIAL   ");
      tft.setCursor(10, 102); tft.print("Check TX/RX Wiring  ");
      tft.setCursor(10, 132); tft.print("Chars: 0            ");
    } else {
      tft.setCursor(10, 72);  tft.print("SEARCHING SKY...    ");
      tft.setCursor(10, 102); tft.print("Sats: 0 (Go Outdoors)");
      tft.setCursor(10, 132); tft.print("Chars: " + String(gps.charsProcessed()) + "  ");
    }
  }

  tft.setTextColor(mcuLinkOnline ? ONEUI_GREEN : ONEUI_RED, ONEUI_BLACK);
  tft.setCursor(10, 150); tft.print(mcuLinkOnline ? "MCU LINK: ONLINE          " : "MCU LINK: OFFLINE         ");

  if (gsmOnline) {
    tft.setTextColor(ONEUI_GREEN, ONEUI_BLACK);
    tft.setCursor(10, 172); tft.print("GSM Network: ONLINE      ");
  } else {
    tft.setTextColor(ONEUI_RED, ONEUI_BLACK);
    tft.setCursor(10, 172); tft.print("GSM: OFFLINE/DISCONNECTED");
  }
}

void renderCurrentPage() {
  drawHeader();
  drawNavigationTabs();

  if (currentPage == PAGE_DASHBOARD) drawLinkBanner();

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

      // Navigation Bar Selection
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
        int top = mcuLinkOnline ? 29 : 45;

        // Toggle AUTO / MANUAL Mode
        if (y >= top + 74 && y <= top + 114 && x >= 8 && x <= 312) {
          cmd.auto_mode = !cmd.auto_mode;
          sendControlCommand();
          pageChanged = true;
          renderDashboard();
          delay(300);
          return;
        }

        // Toggle Manual Pump State (Forces Mode to MANUAL when tapped)
        if (y >= top + 119 && y <= top + 171 && x >= 8 && x <= 312) {
          cmd.auto_mode = false; // Switch to Manual override
          cmd.set_pump = !cmd.set_pump;
          sendControlCommand();

          if (gsmOnline) {
            sendSMSAlert(cmd.set_pump ? "MANUAL OVERRIDE: Water Pump STARTED." : "MANUAL OVERRIDE: Water Pump STOPPED.");
          }

          pageChanged = true;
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

  tft.fillScreen(ONEUI_BLACK);
  pageChanged = true;
  renderCurrentPage();

  // Send our current command state immediately on boot so the secondary
  // board doesn't sit on its own default for a full heartbeat interval.
  sendControlCommand();
}

void loop() {
  while (SerialGPS.available() > 0) {
    gps.encode(SerialGPS.read());
  }

  readIncomingTelemetry();
  checkGSMHardware();
  processAutomaticPumpLogic();

  // Command heartbeat: resend current state every CMD_HEARTBEAT_MS,
  // regardless of whether it changed. This is what prevents the relay
  // from getting stuck if a single command packet is ever lost.
  static unsigned long lastCmdSend = 0;
  if (millis() - lastCmdSend >= CMD_HEARTBEAT_MS) {
    lastCmdSend = millis();
    sendControlCommand();
  }

  // Only force a full layout redraw when the link status actually flips
  // (banner appearing/disappearing shifts the dashboard cards). Otherwise
  // we do cheap partial updates, so the UI doesn't flicker every second.
  static bool uiLinkState = true;
  if (mcuLinkOnline != uiLinkState) {
    uiLinkState = mcuLinkOnline;
    if (currentPage == PAGE_DASHBOARD) pageChanged = true;
  }

  static unsigned long lastRefresh = 0;
  if (millis() - lastRefresh >= 1000) {
    lastRefresh = millis();
    evaluateCropDisease();
    renderCurrentPage();
  }

  handleTouch();
}
