#include <Arduino.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "CropSystemData.h"

// ==========================================
// PIN DEFINITIONS (Standard ESP32)
// ==========================================
#define DHT_PIN          15
#define DHT_TYPE         DHT22
#define ONE_WIRE_BUS     5
#define SOIL_PIN         34  // ADC1
#define RAIN_PIN         35  // ADC1
#define LIGHT_PIN        32  // ADC1
#define SOLAR_PIN        33  // ADC1
#define RELAY_PIN        23
#define BUZZER_PIN       18
#define LED_PIN          19

// Inter-MCU UART Pins (UART1)
#define MCU_UART_RX      22  // Connects to ESP32-S3 TX (GPIO 1)
#define MCU_UART_TX      21  // Connects to ESP32-S3 RX (GPIO 2)

// RS485 NPK Sensor Pins (UART2)
#define RS485_RX         16  // Connects to MAX485 RO
#define RS485_TX         17  // Connects to MAX485 DI
#define RS485_DE_RE      4   // Connects to MAX485 DE & RE

// ==========================================
// HARDWARE DRIVERS & SERIAL OBJECTS
// ==========================================
DHT dht(DHT_PIN, DHT_TYPE);
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature ds18b20(&oneWire);

HardwareSerial SerialMCU(1); // Inter-board link to ESP32-S3
HardwareSerial NPKSerial(2);  // RS485 Modbus link to NPK Sensor

// Payload Buffers
SensorPayload sensorData = {START_BYTE_SENSOR, 0.0f, 0.0f, 0.0f, 0, 0, 0, 0.0f, 0, 0, 0, false, false, END_BYTE_SENSOR};
CommandPayload commandData = {START_BYTE_CMD, false, false, END_BYTE_CMD};

// RS485 NPK Modbus Query Frame
const byte npkQueryFrame[] = {0x01, 0x03, 0x00, 0x1E, 0x00, 0x03, 0x65, 0xCD};
byte npkBuffer[11];

void readNPKSensor(uint16_t &n, uint16_t &p, uint16_t &k) {
  digitalWrite(RS485_DE_RE, HIGH); // Enable RS485 TX
  delay(10);
  NPKSerial.write(npkQueryFrame, sizeof(npkQueryFrame));
  NPKSerial.flush();
  digitalWrite(RS485_DE_RE, LOW);  // Enable RS485 RX

  delay(100);

  if (NPKSerial.available() >= 11) {
    for (int i = 0; i < 11; i++) {
      npkBuffer[i] = NPKSerial.read();
    }
    n = (npkBuffer[3] << 8) | npkBuffer[4];
    p = (npkBuffer[5] << 8) | npkBuffer[6];
    k = (npkBuffer[7] << 8) | npkBuffer[8];
  } else {
    // Default values if physical NPK sensor is disconnected
    n = 45; p = 25; k = 35;
  }
}

void processIncomingCommands() {
  while (SerialMCU.available() >= sizeof(CommandPayload)) {
    if (SerialMCU.peek() == START_BYTE_CMD) {
      SerialMCU.readBytes((uint8_t*)&commandData, sizeof(CommandPayload));
      if (commandData.end_marker == END_BYTE_CMD) {
        sensorData.pump_status = commandData.set_pump;
        sensorData.buzzer_status = commandData.set_buzzer;

        digitalWrite(RELAY_PIN, commandData.set_pump ? HIGH : LOW);
        digitalWrite(BUZZER_PIN, commandData.set_buzzer ? HIGH : LOW);
      }
    } else {
      SerialMCU.read(); // Clear invalid byte
    }
  }
}

// ==========================================
// ARDUINO SETUP FUNCTION
// ==========================================
void setup() {
  Serial.begin(115200); // Debugger Serial
  
  // Initialize Hardware Communication Ports
  SerialMCU.begin(115200, SERIAL_8N1, MCU_UART_RX, MCU_UART_TX);
  NPKSerial.begin(9600, SERIAL_8N1, RS485_RX, RS485_TX);

  pinMode(RS485_DE_RE, OUTPUT);
  digitalWrite(RS485_DE_RE, LOW);

  pinMode(RELAY_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);

  digitalWrite(RELAY_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(LED_PIN, HIGH); // Indicator LED ON

  dht.begin();
  ds18b20.begin();

  Serial.println("Secondary Standard ESP32 Sensor Node Active.");
}

// ==========================================
// ARDUINO MAIN LOOP
// ==========================================
void loop() {
  // 1. Process Relay/Buzzer Commands from ESP32-S3
  processIncomingCommands();

  // 2. Sample Sensors and Send Data Every 500ms
  static unsigned long lastSensorRead = 0;
  if (millis() - lastSensorRead >= 500) {
    lastSensorRead = millis();

    // Air Temperature & Humidity (DHT22)
    float h = dht.readHumidity();
    float t = dht.readTemperature();
    sensorData.hum_dht = isnan(h) ? 0.0f : h;
    sensorData.temp_dht = isnan(t) ? 0.0f : t;

    // Soil Probe Temperature (DS18B20)
    ds18b20.requestTemperatures();
    float dsTemp = ds18b20.getTempCByIndex(0);
    sensorData.temp_ds18 = (dsTemp == DEVICE_DISCONNECTED_C) ? 0.0f : dsTemp;

    // Soil Moisture
    int rawSoil = analogRead(SOIL_PIN);
    sensorData.soil_moisture_pct = map(constrain(rawSoil, 1200, 3500), 3500, 1200, 0, 100);

    // Rain Level
    int rawRain = analogRead(RAIN_PIN);
    sensorData.rain_pct = map(constrain(rawRain, 1000, 4095), 4095, 1000, 0, 100);

    // Light Intensity (HW-837)
    int rawLight = analogRead(LIGHT_PIN);
    sensorData.light_lux = map(rawLight, 0, 4095, 0, 10000);

    // Solar Voltage Sense
    int rawSolar = analogRead(SOLAR_PIN);
    sensorData.solar_volts = (rawSolar / 4095.0f) * 3.3f * 5.7f;

    // RS485 NPK Sensor (Uses local variables to avoid packed struct reference errors)
    uint16_t n = 0, p = 0, k = 0;
    readNPKSensor(n, p, k);
    sensorData.nitrogen = n;
    sensorData.phosphorus = p;
    sensorData.potassium = k;

    // Send Telemetry Frame to ESP32-S3
    SerialMCU.write((uint8_t*)&sensorData, sizeof(SensorPayload));
  }
}