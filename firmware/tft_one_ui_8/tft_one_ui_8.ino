#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <WiFi.h>
#include <time.h>

// ==========================================
// PIN DEFINITIONS
// ==========================================
#define TFT_CS   5
#define TFT_DC   21   
#define TFT_RST  4
#define TFT_BL   32   

#define TOUCH_CS   15
#define TOUCH_IRQ  27
#define TOUCH_CLK  14
#define TOUCH_MISO 12
#define TOUCH_MOSI 13

// ==========================================
// TOUCH CALIBRATION
// ==========================================
#define RAW_X_MIN 3800 
#define RAW_X_MAX 250  
#define RAW_Y_MIN 3800 
#define RAW_Y_MAX 300  
#define MIN_PRESSURE 200 

// ==========================================
// SAMSUNG ONE UI 8 COLOR PALETTE
// ==========================================
#define ONEUI_BLACK      0x0000 
#define ONEUI_CARD       0x2125 
#define ONEUI_CARD_LIGHT 0x31C7 
#define ONEUI_BLUE       0x341F 
#define ONEUI_TEXT       0xFFFF 
#define ONEUI_SUBTEXT    0x9CF3 
#define ONEUI_RED        0xF287 
#define ONEUI_GREEN      0x266B 

// Drawing Swatches
#define PAL_YELLOW  0xFFE0
#define PAL_BLUE    0x341F
#define PAL_GREEN   0x266B
#define PAL_MAGENTA 0xF81F
#define PAL_WHITE   0xFFFF

// PWM Backlight
#define PWM_CHANNEL 0
#define PWM_FREQ 5000
#define PWM_RES 8
int currentBrightness = 200; 

// ==========================================
// APP STATE MACHINE & VARIABLES
// ==========================================
enum AppState { STATE_MAIN, STATE_QUICK_PANEL, STATE_WIFI_LIST, STATE_KEYBOARD };
AppState currentState = STATE_MAIN;

char selectedSSID[33] = "";
char enteredPassword[64] = "";
int scannedNetworkCount = 0;

// Keyboard State Flags
bool isUppercase = false;
bool isSymbols = false;
bool showPassword = true;

// NTP Settings
const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = 19800;   // UTC+5:30 (IST)
const int   daylightOffset_sec = 0;

// Objects
Adafruit_ILI9341 tft = Adafruit_ILI9341(TFT_CS, TFT_DC, TFT_RST);
SPIClass touchSpi = SPIClass(HSPI);
XPT2046_Touchscreen touch(TOUCH_CS, TOUCH_IRQ);

int prevX = -1;
int prevY = -1;
bool wifiEnabled = true;
uint16_t currentColor = PAL_BLUE;
unsigned long lastClockUpdate = 0;

// Keyboard Layouts
const char keysLowerRow0[10] = {'1','2','3','4','5','6','7','8','9','0'};
const char keysLowerRow1[10] = {'q','w','e','r','t','y','u','i','o','p'};
const char keysLowerRow2[10] = {'a','s','d','f','g','h','j','k','l','<'};
const char keysLowerRow3[7]  = {'z','x','c','v','b','n','m'};

const char keysUpperRow1[10] = {'Q','W','E','R','T','Y','U','I','O','P'};
const char keysUpperRow2[10] = {'A','S','D','F','G','H','J','K','L','<'};
const char keysUpperRow3[7]  = {'Z','X','C','V','B','N','M'};

const char keysSymRow0[10]   = {'!','@','#','$','%','^','&','*','(',')'};
const char keysSymRow1[10]   = {'-','_','+','=','{','}','[',']','|','\\'};
const char keysSymRow2[10]   = {':',';','"','\'','<','>',',','.','?','<'};

// Function Prototypes
void drawUI();
void drawQuickPanel();
void drawWifiListUI();
void drawKeyboardUI();
void updateClock();
void drawColorPalette();
void scanNetworks();
void connectToSelectedWifi();
void appendChar(char c);
void backspaceChar();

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

  tft.begin();
  tft.setRotation(1);

  touchSpi.begin(TOUCH_CLK, TOUCH_MISO, TOUCH_MOSI, TOUCH_CS);
  touch.begin(touchSpi);
  touch.setRotation(1); 

  WiFi.mode(WIFI_STA);
  drawUI();
}

void loop() {
  if (millis() - lastClockUpdate >= 1000) {
    lastClockUpdate = millis();
    if (currentState == STATE_MAIN) {
      updateClock();
    }
  }

  if (touch.touched()) {
    TS_Point p = touch.getPoint();

    if (p.z >= MIN_PRESSURE && p.z < 4000) {
      int x = map(p.x, RAW_X_MIN, RAW_X_MAX, 0, tft.width());  
      int y = map(p.y, RAW_Y_MIN, RAW_Y_MAX, 0, tft.height()); 
      x = constrain(x, 0, tft.width());
      y = constrain(y, 0, tft.height());

      // ==========================================
      // STATE 1: MAIN CANVAS & DASHBOARD
      // ==========================================
      if (currentState == STATE_MAIN) {
        if (y <= 28) {
          currentState = STATE_QUICK_PANEL;
          drawQuickPanel();
          delay(150);
          return;
        }

        if (y > 28 && y <= 65) {
          if (x >= 15 && x < 50)   currentColor = PAL_BLUE;
          if (x >= 55 && x < 90)   currentColor = PAL_GREEN;
          if (x >= 95 && x < 130)  currentColor = PAL_YELLOW;
          if (x >= 135 && x < 170) currentColor = PAL_MAGENTA;
          if (x >= 175 && x < 210) currentColor = PAL_WHITE;
          
          if (x >= 230 && x <= 310) {
            tft.fillRect(4, 68, 312, 142, ONEUI_BLACK);
            prevX = -1; prevY = -1;
          }
          drawColorPalette(); 
          delay(150);
          return;
        }

        if (y >= 68 && y < 210) {
          if (prevX > 0 && prevY > 0) {
            if (abs(x - prevX) < 40 && abs(y - prevY) < 40) {
              tft.drawLine(prevX, prevY, x, y, currentColor);
              tft.drawLine(prevX + 1, prevY, x + 1, y, currentColor);
              tft.drawLine(prevX, prevY + 1, x, y + 1, currentColor);
            }
          } else {
            tft.fillCircle(x, y, 2, currentColor);
          }
          prevX = x; prevY = y;
        }
      }

      // ==========================================
      // STATE 2: ONE UI QUICK PANEL
      // ==========================================
      else if (currentState == STATE_QUICK_PANEL) {
        if (y > 175) {
          currentState = STATE_MAIN;
          drawUI();
          delay(150);
          return;
        }

        if (y >= 45 && y <= 85 && x >= 15 && x <= 80) {
          wifiEnabled = !wifiEnabled;
          if (!wifiEnabled) WiFi.disconnect(true);
          drawQuickPanel();
          delay(200);
          return;
        }

        if (y >= 45 && y <= 85 && x >= 85 && x <= 155) {
          currentState = STATE_WIFI_LIST;
          scanNetworks();
          delay(200);
          return;
        }

        if (y >= 95 && y <= 135 && x >= 15 && x <= 305) {
          int slideX = constrain(x, 15, 305);
          currentBrightness = map(slideX, 15, 305, 15, 255);
          ledcWrite(PWM_CHANNEL, currentBrightness);
          drawQuickPanel();
          return;
        }
      }

      // ==========================================
      // STATE 3: WI-FI NETWORK SCANNER LIST
      // ==========================================
      else if (currentState == STATE_WIFI_LIST) {
        if (x <= 60 && y <= 35) {
          currentState = STATE_QUICK_PANEL;
          drawQuickPanel();
          delay(150);
          return;
        }

        if (x >= 240 && y <= 35) {
          scanNetworks();
          delay(150);
          return;
        }

        for (int i = 0; i < min(scannedNetworkCount, 4); i++) {
          int cardY = 45 + (i * 40);
          if (y >= cardY && y <= (cardY + 35)) {
            String ssidName = WiFi.SSID(i);
            ssidName.toCharArray(selectedSSID, sizeof(selectedSSID));
            enteredPassword[0] = '\0'; 
            currentState = STATE_KEYBOARD;
            drawKeyboardUI();
            delay(200);
            return;
          }
        }
      }

      // ==========================================
      // STATE 4: TOUCH KEYBOARD (ENHANCED)
      // ==========================================
      else if (currentState == STATE_KEYBOARD) {
        if (x >= 260 && y <= 25) {
          currentState = STATE_WIFI_LIST;
          drawWifiListUI();
          delay(150);
          return;
        }

        // Show/Hide Password Toggle
        if (x >= 240 && x < 310 && y >= 28 && y <= 58) {
          showPassword = !showPassword;
          drawKeyboardUI();
          delay(150);
          return;
        }

        // Row 0 (1-0 / !-)) Y: 62 - 92
        if (y >= 62 && y <= 92) {
          int keyIdx = (x - 6) / 31;
          if (keyIdx >= 0 && keyIdx < 10) {
            appendChar(isSymbols ? keysSymRow0[keyIdx] : keysLowerRow0[keyIdx]);
            drawKeyboardUI();
            delay(120);
          }
        }
        // Row 1 (QWERTY) Y: 97 - 127
        else if (y >= 97 && y <= 127) {
          int keyIdx = (x - 6) / 31;
          if (keyIdx >= 0 && keyIdx < 10) {
            char c = isSymbols ? keysSymRow1[keyIdx] : (isUppercase ? keysUpperRow1[keyIdx] : keysLowerRow1[keyIdx]);
            appendChar(c);
            drawKeyboardUI();
            delay(120);
          }
        }
        // Row 2 (ASDFGHJKL <) Y: 132 - 162
        else if (y >= 132 && y <= 162) {
          int keyIdx = (x - 6) / 31;
          if (keyIdx >= 0 && keyIdx < 9) {
            char c = isSymbols ? keysSymRow2[keyIdx] : (isUppercase ? keysUpperRow2[keyIdx] : keysLowerRow2[keyIdx]);
            appendChar(c);
            drawKeyboardUI();
            delay(120);
          } else if (keyIdx == 9) { // Backspace
            backspaceChar();
            drawKeyboardUI();
            delay(120);
          }
        }
        // Row 3 (Shift/Mode, ZXCVBNM, Connect) Y: 167 - 197
        else if (y >= 167 && y <= 197) {
          int keyIdx = (x - 6) / 31;
          
          // Key 0: Shift / Lowercase / Uppercase Toggle
          if (keyIdx == 0) {
            isUppercase = !isUppercase;
            isSymbols = false;
            drawKeyboardUI();
            delay(150);
          } 
          // Keys 1 to 7: Letters Z-M
          else if (keyIdx >= 1 && keyIdx <= 7) {
            char c = isUppercase ? keysUpperRow3[keyIdx - 1] : keysLowerRow3[keyIdx - 1];
            appendChar(c);
            drawKeyboardUI();
            delay(120);
          }
          // Keys 8 & 9: Symbols Mode Toggle (?123)
          else if (keyIdx >= 8) {
            isSymbols = !isSymbols;
            drawKeyboardUI();
            delay(150);
          }
        }
        // Row 4 (SPACE & CONNECT) Y: 202 - 232
        else if (y >= 202 && y <= 232) {
          // SPACE Bar (X: 6 to 180)
          if (x >= 6 && x <= 180) {
            appendChar(' ');
            drawKeyboardUI();
            delay(120);
          } 
          // CONNECT Button (X: 190 to 310)
          else if (x >= 190 && x <= 310) {
            connectToSelectedWifi();
            return;
          }
        }
      }

    }
  } else {
    prevX = -1;
    prevY = -1;
  }

  delay(1); 
}

// Helper Functions for Password Construction
void appendChar(char c) {
  int len = strlen(enteredPassword);
  if (len < 63) {
    enteredPassword[len] = c;
    enteredPassword[len + 1] = '\0';
  }
}

void backspaceChar() {
  int len = strlen(enteredPassword);
  if (len > 0) {
    enteredPassword[len - 1] = '\0';
  }
}

// ==========================================
// WI-FI SCANNER & CLEAN CONNECTION HANDLER
// ==========================================

void scanNetworks() {
  tft.fillScreen(ONEUI_BLACK);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(2);
  tft.setCursor(20, 20);
  tft.print("Scanning...");

  scannedNetworkCount = WiFi.scanNetworks();
  drawWifiListUI();
}

void connectToSelectedWifi() {
  tft.fillScreen(ONEUI_BLACK);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(2);
  tft.setCursor(20, 40);
  tft.print("Connecting to:");
  tft.setCursor(20, 70);
  tft.setTextColor(ONEUI_BLUE);
  tft.print(selectedSSID);

  // CRITICAL FIX: Delete scan memory & disconnect previous STA state
  WiFi.scanDelete();
  WiFi.disconnect(true);
  delay(200);

  // Set STA mode & disable Wi-Fi sleep mode to prevent brownout timeouts
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  WiFi.begin(selectedSSID, enteredPassword);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) { // 15 Second Timeout
    delay(500);
    tft.setCursor(20 + ((attempts % 15) * 15), 110);
    tft.print(".");
    attempts++;
  }

  uint8_t status = WiFi.status();

  if (status == WL_CONNECTED) {
    configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
    wifiEnabled = true;
    tft.fillScreen(ONEUI_BLACK);
    tft.setTextColor(ONEUI_GREEN);
    tft.setTextSize(2);
    tft.setCursor(20, 100);
    tft.print("Connected!");
    delay(1200);
    currentState = STATE_MAIN;
    drawUI();
  } else {
    // Show exact failure diagnostic on screen
    tft.fillScreen(ONEUI_BLACK);
    tft.setTextColor(ONEUI_RED);
    tft.setTextSize(2);
    tft.setCursor(20, 40);
    tft.print("Failed to Connect!");

    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(20, 80);
    
    if (status == WL_CONNECT_FAILED) {
      tft.print("Reason: Wrong Password / Auth Error");
    } else if (status == WL_NO_SSID_AVAIL) {
      tft.print("Reason: Network Out of Range");
    } else {
      tft.print("Reason: Connection Timeout");
    }

    tft.setCursor(20, 120);
    tft.setTextColor(ONEUI_SUBTEXT);
    tft.print("Tap anywhere to try again...");

    // Debounce wait for tap to retry
    while (!touch.touched()) { delay(50); }
    while (touch.touched()) { delay(50); }
    
    currentState = STATE_KEYBOARD;
    drawKeyboardUI();
  }
}

// ==========================================
// ONE UI 8 RENDERING ENGINE
// ==========================================

void drawUI() {
  tft.fillScreen(ONEUI_BLACK);
  updateClock();

  tft.fillRoundRect(8, 30, 304, 34, 12, ONEUI_CARD);
  drawColorPalette();

  tft.fillRoundRect(235, 34, 70, 26, 13, ONEUI_RED);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(255, 43);
  tft.print("CLEAR");

  tft.drawRoundRect(2, 66, 316, 146, 10, ONEUI_CARD);

  tft.fillRect(0, 214, 320, 26, ONEUI_BLACK);
  tft.fillRoundRect(120, 226, 80, 4, 2, ONEUI_CARD_LIGHT);
}

void drawColorPalette() {
  uint16_t colors[5] = {PAL_BLUE, PAL_GREEN, PAL_YELLOW, PAL_MAGENTA, PAL_WHITE};
  int xPos[5] = {28, 68, 108, 148, 188};

  for (int i = 0; i < 5; i++) {
    tft.fillCircle(xPos[i], 47, 8, colors[i]);
    if (currentColor == colors[i]) {
      tft.drawCircle(xPos[i], 47, 11, ONEUI_TEXT);
      tft.drawCircle(xPos[i], 47, 12, ONEUI_BLUE);
    } else {
      tft.drawCircle(xPos[i], 47, 11, ONEUI_CARD);
      tft.drawCircle(xPos[i], 47, 12, ONEUI_CARD);
    }
  }
}

void updateClock() {
  tft.fillRect(0, 0, 320, 28, ONEUI_BLACK);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);

  struct tm timeinfo;
  if (wifiEnabled && getLocalTime(&timeinfo, 0)) {
    char timeStr[10];
    strftime(timeStr, sizeof(timeStr), "%H:%M", &timeinfo);
    tft.setCursor(14, 10);
    tft.print(timeStr);
  } else {
    tft.setCursor(14, 10);
    tft.setTextColor(wifiEnabled ? ONEUI_BLUE : ONEUI_RED);
    tft.print(wifiEnabled ? "Syncing..." : "Offline");
  }

  tft.fillRoundRect(140, 10, 40, 4, 2, ONEUI_CARD_LIGHT);

  tft.setCursor(240, 10);
  tft.setTextColor(WiFi.status() == WL_CONNECTED ? ONEUI_GREEN : ONEUI_SUBTEXT);
  tft.print(WiFi.status() == WL_CONNECTED ? "Wi-Fi 6" : "No Net");
}

void drawQuickPanel() {
  tft.fillRoundRect(6, 4, 308, 170, 16, ONEUI_CARD);

  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(2);
  tft.setCursor(20, 16);
  tft.print("Control Center");

  uint16_t wifiTileBg = wifiEnabled ? ONEUI_BLUE : ONEUI_CARD_LIGHT;
  tft.fillRoundRect(15, 45, 140, 40, 14, wifiTileBg);
  
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(25, 61);
  tft.print(wifiEnabled ? "ON" : "OFF");

  tft.fillRoundRect(85, 50, 62, 30, 10, ONEUI_CARD);
  tft.setCursor(92, 61);
  tft.print("Networks");

  tft.fillRoundRect(165, 45, 140, 40, 14, ONEUI_CARD_LIGHT);
  tft.setTextColor(ONEUI_SUBTEXT);
  tft.setCursor(180, 61);
  tft.print("Bluetooth");

  tft.setCursor(20, 95);
  tft.print("Display Brightness");

  tft.fillRoundRect(15, 110, 290, 28, 14, ONEUI_CARD_LIGHT);
  int fillWidth = map(currentBrightness, 15, 255, 20, 290);
  tft.fillRoundRect(15, 110, fillWidth, 28, 14, ONEUI_BLUE);

  tft.setTextColor(ONEUI_TEXT);
  tft.setCursor(25, 120);
  tft.print("Brightness");

  tft.fillRoundRect(135, 160, 50, 4, 2, ONEUI_SUBTEXT);
}

void drawWifiListUI() {
  tft.fillScreen(ONEUI_BLACK);

  tft.setTextColor(ONEUI_BLUE);
  tft.setTextSize(2);
  tft.setCursor(10, 10);
  tft.print("< Back");

  tft.setTextColor(ONEUI_TEXT);
  tft.setCursor(100, 10);
  tft.print("Select Wi-Fi");

  tft.setTextColor(ONEUI_BLUE);
  tft.setCursor(240, 10);
  tft.print("Scan");

  if (scannedNetworkCount == 0) {
    tft.setCursor(20, 80);
    tft.setTextColor(ONEUI_SUBTEXT);
    tft.setTextSize(1);
    tft.print("No Wi-Fi Networks Found.");
    return;
  }

  for (int i = 0; i < min(scannedNetworkCount, 4); i++) {
    int cardY = 45 + (i * 40);
    tft.fillRoundRect(10, cardY, 300, 35, 10, ONEUI_CARD);

    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(20, cardY + 12);
    tft.print(WiFi.SSID(i).substring(0, 22));

    tft.setTextColor(ONEUI_SUBTEXT);
    tft.setCursor(250, cardY + 12);
    tft.print(WiFi.RSSI(i));
    tft.print("dBm");
  }
}

void drawKeyboardUI() {
  tft.fillScreen(ONEUI_BLACK);

  tft.setTextColor(ONEUI_SUBTEXT);
  tft.setTextSize(1);
  tft.setCursor(10, 8);
  tft.print("Connect:");
  
  tft.setTextColor(ONEUI_BLUE);
  tft.setCursor(65, 8);
  tft.print(selectedSSID);

  tft.setTextColor(ONEUI_RED);
  tft.setCursor(260, 8);
  tft.print("Cancel");

  // Password Input Field
  tft.fillRoundRect(6, 25, 225, 30, 8, ONEUI_CARD);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(2);
  tft.setCursor(12, 32);

  // Render Password or Masked Asterisks
  if (showPassword) {
    tft.print(enteredPassword);
  } else {
    int len = strlen(enteredPassword);
    for (int i = 0; i < len; i++) tft.print("*");
  }
  tft.print("|"); 

  // Show/Hide Toggle Button
  tft.fillRoundRect(240, 25, 70, 30, 8, ONEUI_CARD_LIGHT);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(252, 36);
  tft.print(showPassword ? "HIDE" : "SHOW");

  // Row 0: Numbers or Symbols (Y: 62)
  for (int i = 0; i < 10; i++) {
    int x = 6 + (i * 31);
    tft.fillRoundRect(x, 62, 28, 28, 6, ONEUI_CARD_LIGHT);
    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(x + 10, 72);
    tft.print(isSymbols ? keysSymRow0[i] : keysLowerRow0[i]);
  }

  // Row 1: QWERTY (Y: 97)
  for (int i = 0; i < 10; i++) {
    int x = 6 + (i * 31);
    tft.fillRoundRect(x, 97, 28, 28, 6, ONEUI_CARD_LIGHT);
    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(x + 10, 107);
    char c = isSymbols ? keysSymRow1[i] : (isUppercase ? keysUpperRow1[i] : keysLowerRow1[i]);
    tft.print(c);
  }

  // Row 2: ASDFGHJKL < (Y: 132)
  for (int i = 0; i < 10; i++) {
    int x = 6 + (i * 31);
    uint16_t keyBg = (i == 9) ? ONEUI_RED : ONEUI_CARD_LIGHT;
    tft.fillRoundRect(x, 132, 28, 28, 6, keyBg);
    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(x + 10, 142);
    char c = isSymbols ? keysSymRow2[i] : (isUppercase ? keysUpperRow2[i] : keysLowerRow2[i]);
    tft.print(c);
  }

  // Row 3: Shift, ZXCVBNM, Symbols (Y: 167)
  // Shift Key (a/A)
  tft.fillRoundRect(6, 167, 28, 28, 6, isUppercase ? ONEUI_BLUE : ONEUI_CARD_LIGHT);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(12, 177);
  tft.print(isUppercase ? "A" : "a");

  // Letters Z-M
  for (int i = 0; i < 7; i++) {
    int x = 37 + (i * 31);
    tft.fillRoundRect(x, 167, 28, 28, 6, ONEUI_CARD_LIGHT);
    tft.setTextColor(ONEUI_TEXT);
    tft.setTextSize(1);
    tft.setCursor(x + 10, 177);
    char c = isUppercase ? keysUpperRow3[i] : keysLowerRow3[i];
    tft.print(c);
  }

  // Symbol Toggle Key (?123)
  tft.fillRoundRect(254, 167, 59, 28, 6, isSymbols ? ONEUI_BLUE : ONEUI_CARD_LIGHT);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(266, 177);
  tft.print("?123");

  // Row 4: Space Bar & Connect Button (Y: 202)
  tft.fillRoundRect(6, 202, 175, 28, 6, ONEUI_CARD_LIGHT);
  tft.setTextColor(ONEUI_SUBTEXT);
  tft.setTextSize(1);
  tft.setCursor(75, 212);
  tft.print("SPACE");

  tft.fillRoundRect(190, 202, 123, 28, 6, ONEUI_GREEN);
  tft.setTextColor(ONEUI_TEXT);
  tft.setTextSize(1);
  tft.setCursor(225, 212);
  tft.print("CONNECT");
}