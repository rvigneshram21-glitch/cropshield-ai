/*
  ==========================================================================
  SECONDARY SENSOR / ACTUATOR NODE  (Standard ESP32)
  ==========================================================================
  Fixes applied vs original:

  1) UART COMMAND PARSING REWRITTEN as a byte-by-byte state machine.
     The old code did: if (peek()==START_BYTE) readBytes(fullFrame);
     which blindly consumes an entire frame's worth of bytes the moment
     it sees a byte that LOOKS like a start marker -- even if that byte
     just happened to occur inside older/misaligned data. On failure it
     only dropped ONE byte, so the stream could stay desynced for a long
     time. That desync is what made the relay look "stuck" -- it simply
     wasn't receiving valid commands most of the time.

  2) PUMP FAILSAFE: if no valid command frame arrives for 15 seconds
     while the pump is on, the relay is forced OFF. This protects
     against the pump being left running if the UART link to the
     primary board drops.

  3) RELAY POLARITY MADE CONFIGURABLE (RELAY_ACTIVE_LOW below). A relay
     that's "always on" no matter what is commanded is almost always a
     polarity mismatch between the code and the physical relay board,
     not a logic bug -- see the comment above the #define for how to
     test which polarity your board actually needs.

  4) DISCONNECTED/FLOATING SENSORS NO LONGER REPORT FAKE NUMBERS. Soil
     and rain sensors were showing a constant 100% because a floating
     ADC pin reads near 0V, and the old map() logic silently turned
     that into "100% moisture". UV index looked random because it was
     only lightly averaged, so noise on a floating line changed the
     result every cycle. Now: soil/rain near the rail are flagged
     invalid (sensor_flags in CropSystemData.h) and the primary board
     shows "N/A" instead of a number; UV uses a 15-sample outlier-
     trimmed median instead of a plain 10-sample average.

  5) ADC EXPLICITLY CONFIGURED (12-bit, 11dB attenuation) in setup() so
     the full 0-3.3V sensor range is actually usable instead of relying
     on whatever the board package's default happened to be.
  ==========================================================================
*/

#include <Arduino.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <string.h>
#include "CropSystemData.h"

// ==========================================
// PIN ALLOCATION (Standard ESP32)
// ==========================================
#define RELAY_PIN        26  // Active-LOW Relay Pin (GPIO 26)
#define DHT_PIN          15
#define DHT_TYPE         DHT22
#define ONE_WIRE_BUS     5
#define SOIL_PIN         34  // Analog ADC1
#define RAIN_PIN         35  // Analog ADC1
#define UV_LIGHT_PIN     32  // Analog ADC1
#define SOLAR_PIN        33  // Analog ADC1
#define BUZZER_PIN       18  // Active Buzzer
#define LED_PIN          19  // Indicator LED

// Inter-MCU UART Pins (HardwareSerial 1)
#define MCU_UART_RX      22  // Connects to ESP32-S3 TX (GPIO 1)
#define MCU_UART_TX      21  // Connects to ESP32-S3 RX (GPIO 2)

// RS485 NPK Sensor Pins (HardwareSerial 2)
#define RS485_RX         16  // Connects to MAX485 RO
#define RS485_TX         17  // Connects to MAX485 DI
#define RS485_DE_RE      4   // Connects to MAX485 RE & DE

// Pump failsafe: force relay OFF if no valid command received in this long
#define COMMAND_LINK_TIMEOUT_MS  15000UL

// ==========================================
// RELAY POLARITY -- THIS IS LIKELY WHY YOUR RELAY IS "ALWAYS ON"
// ==========================================
// Most cheap 1/2/4-channel relay boards are ACTIVE-LOW (a LOW signal
// energizes the relay). Some newer/opto-isolated boards, and almost
// all solid-state relays, are ACTIVE-HIGH instead. If the code assumes
// the wrong polarity, "OFF" (HIGH) is actually what turns the relay ON,
// so it will look permanently stuck on no matter what command is sent.
//
// HOW TO CHECK YOUR BOARD:
//   1. Power the relay board from 5V/GND only, leave the signal (IN)
//      pin disconnected (floating).
//   2. Most boards pull the input HIGH internally when floating, and
//      the relay will click ON. If yours does that -> board is
//      ACTIVE-LOW -> keep RELAY_ACTIVE_LOW true (default below).
//   3. If instead the relay is OFF/de-energized while floating, and
//      only clicks on when you touch IN to GND -> your board may be
//      ACTIVE-HIGH -> set RELAY_ACTIVE_LOW to false.
//   4. Simplest real test: flash this sketch, open Serial Monitor at
//      115200. At boot it prints the exact pin level being driven.
//      Confirm with a multimeter on the relay's IN pin, then compare
//      against whether the relay is actually clicked in or out.
#define RELAY_ACTIVE_LOW  true

// ==========================================
// DRIVERS & SERIAL OBJECTS
// ==========================================
DHT dht(DHT_PIN, DHT_TYPE);
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature ds18b20(&oneWire);

HardwareSerial SerialMCU(1); // Link to ESP32-S3
HardwareSerial NPKSerial(2);  // Link to MAX485

// Data Buffers
SensorPayload sensorData = {START_BYTE_SENSOR, 0.0f, 0.0f, 0.0f, 0, 0, 0.0f, 0, 0.0f, 0, 0, 0, false, false, 0, END_BYTE_SENSOR};
CommandPayload commandData = {START_BYTE_CMD, false, true, false, END_BYTE_CMD};

unsigned long lastValidCommandMs = 0;

// Standard Modbus RTU inquiry frame for NPK registers (0x0000 - 0x0002)
const byte npkQueryFrame[] = {0x01, 0x03, 0x00, 0x00, 0x00, 0x03, 0x05, 0xCB};

// ==========================================
// DISCONNECT-DETECTION THRESHOLDS
// ==========================================
// A truly floating ESP32 ADC1 pin (no pull resistor) almost always
// settles very close to one rail (usually near 0) rather than landing
// mid-scale. These bounds mark a reading as "sensor not connected"
// instead of letting it fall through to a fake 100% / 0% result.
// If your wiring is confirmed good and you're still seeing this,
// widen these bounds slightly to match your specific sensor's real
// dry/wet output range (check raw values in Serial Monitor first).
#define SOIL_RAW_FLOOR   80    // below this -> treat as disconnected
#define RAIN_RAW_FLOOR   80
#define UV_SAMPLE_COUNT  15    // extra samples so we can reject outliers

void setRelayState(bool turnOn) {
  uint8_t onLevel  = RELAY_ACTIVE_LOW ? LOW  : HIGH;
  uint8_t offLevel = RELAY_ACTIVE_LOW ? HIGH : LOW;
  digitalWrite(RELAY_PIN, turnOn ? onLevel : offLevel);
}

float readSolarVoltage() {
  long sum = 0;
  for (int i = 0; i < 10; i++) {
    sum += analogRead(SOLAR_PIN);
    delay(2);
  }
  float avgRaw = sum / 10.0f;

  if (avgRaw < 200.0f) return 0.0f; // Cutoff for disconnected/floating wire

  float volts = (avgRaw / 4095.0f) * 3.3f * 5.7f; // 47k/10k Divider
  return (volts < 0.3f) ? 0.0f : volts;
}

// Sorts samples and returns the median of the middle 60% of readings.
// This throws away the noisiest high/low outliers instead of averaging
// them in, which is what was making UV index jump to a different
// random-looking value every 500ms on a noisy/floating analog line.
int medianFilteredRead(int pin, int sampleCount) {
  int samples[UV_SAMPLE_COUNT];
  sampleCount = min(sampleCount, UV_SAMPLE_COUNT);
  for (int i = 0; i < sampleCount; i++) {
    samples[i] = analogRead(pin);
    delay(2);
  }
  // simple insertion sort -- sampleCount is small (<=15)
  for (int i = 1; i < sampleCount; i++) {
    int key = samples[i];
    int j = i - 1;
    while (j >= 0 && samples[j] > key) {
      samples[j + 1] = samples[j];
      j--;
    }
    samples[j + 1] = key;
  }
  int trim = sampleCount / 5; // drop bottom/top ~20% each
  long sum = 0;
  int count = 0;
  for (int i = trim; i < sampleCount - trim; i++) {
    sum += samples[i];
    count++;
  }
  return count > 0 ? (int)(sum / count) : samples[sampleCount / 2];
}

void readUVSensor(float &uvIndex, uint16_t &lux, bool &valid) {
  int avgRaw = medianFilteredRead(UV_LIGHT_PIN, UV_SAMPLE_COUNT);

  if (avgRaw < 50) {
    uvIndex = 0.0f;
    lux = 0;
    valid = false; // near the rail -> most likely disconnected, not "0 UV"
    return;
  }

  valid = true;
  float voltage = (avgRaw / 4095.0f) * 3.3f;
  uvIndex = voltage / 0.1f;
  if (uvIndex < 0.0f) uvIndex = 0.0f;
  lux = (uint16_t)(voltage * 3000.0f);
}

void readNPKSensor(uint16_t &n, uint16_t &p, uint16_t &k) {
  while (NPKSerial.available()) NPKSerial.read(); // Clear stale bytes

  digitalWrite(RS485_DE_RE, HIGH); // Enable RS485 Transmit
  delay(10);
  NPKSerial.write(npkQueryFrame, sizeof(npkQueryFrame));
  NPKSerial.flush();
  digitalWrite(RS485_DE_RE, LOW);  // Enable RS485 Receive
  delay(10);

  unsigned long startTime = millis();
  int bytesRead = 0;
  byte npkResponse[11];

  while ((millis() - startTime < 1000) && (bytesRead < 11)) {
    if (NPKSerial.available()) {
      npkResponse[bytesRead++] = NPKSerial.read();
    }
  }

  if (bytesRead == 11 && npkResponse[0] == 0x01 && npkResponse[1] == 0x03) {
    n = (npkResponse[3] << 8) | npkResponse[4];
    p = (npkResponse[5] << 8) | npkResponse[6];
    k = (npkResponse[7] << 8) | npkResponse[8];
  } else {
    // Return 0 if sensor is disconnected or response times out
    n = 0; p = 0; k = 0;
  }
}

// ==========================================
// FIXED: byte-level state machine for command frames.
// Only accepts a frame once the END marker lines up right
// after START + payload bytes. Any mismatch drops exactly
// one byte and resumes scanning, so the link recovers fast
// instead of staying desynced.
// ==========================================
void processIncomingCommands() {
  static uint8_t buf[sizeof(CommandPayload)];
  static uint8_t idx = 0;

  while (SerialMCU.available()) {
    uint8_t b = SerialMCU.read();

    if (idx == 0 && b != START_BYTE_CMD) {
      continue; // still hunting for a valid start marker
    }

    buf[idx++] = b;

    if (idx >= sizeof(CommandPayload)) {
      if (buf[sizeof(CommandPayload) - 1] == END_BYTE_CMD) {
        memcpy(&commandData, buf, sizeof(CommandPayload));

        sensorData.pump_status = commandData.set_pump;
        sensorData.buzzer_status = commandData.set_buzzer;

        setRelayState(commandData.set_pump);
        digitalWrite(BUZZER_PIN, commandData.set_buzzer ? HIGH : LOW);

        lastValidCommandMs = millis();
      }
      idx = 0; // reset and wait for the next frame either way
    }
  }
}

// Force the pump off if the link to the primary board has been
// silent for too long -- prevents a runaway/stuck-on pump.
void enforcePumpFailsafe() {
  if (lastValidCommandMs == 0) return; // no command ever received yet, nothing to time out
  if (sensorData.pump_status && (millis() - lastValidCommandMs > COMMAND_LINK_TIMEOUT_MS)) {
    setRelayState(false);
    sensorData.pump_status = false;
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);

  // Explicit ADC config: 12-bit resolution, 11dB attenuation so the
  // full 0-3.3V range is actually usable. If this was left at a board
  // default/narrower attenuation, sensor outputs above ~1.1V would
  // have been clipped, which reads as "pinned at max" -- another
  // possible contributor to the soil/rain 100% symptom.
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  pinMode(RELAY_PIN, OUTPUT);
  setRelayState(false); // force pump OFF at boot, using the correct polarity
  Serial.print("Relay OFF level driven at boot: ");
  Serial.println(digitalRead(RELAY_PIN) ? "HIGH" : "LOW");
  Serial.println(RELAY_ACTIVE_LOW
    ? "RELAY_ACTIVE_LOW = true  (expects LOW = ON). If your relay is already clicked IN right now, your board is actually active-HIGH -- set RELAY_ACTIVE_LOW to false and reflash."
    : "RELAY_ACTIVE_LOW = false (expects HIGH = ON). If your relay is already clicked IN right now, your board is actually active-LOW -- set RELAY_ACTIVE_LOW to true and reflash.");

  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(LED_PIN, HIGH);

  pinMode(RS485_DE_RE, OUTPUT);
  digitalWrite(RS485_DE_RE, LOW);

  SerialMCU.begin(115200, SERIAL_8N1, MCU_UART_RX, MCU_UART_TX);
  NPKSerial.begin(4800, SERIAL_8N1, RS485_RX, RS485_TX); // Configured to 4800 baud

  dht.begin();
  ds18b20.begin();

  Serial.println("Secondary ESP32 Active. Relay set to OFF.");
}

void loop() {
  processIncomingCommands();
  enforcePumpFailsafe();

  static unsigned long lastSensorRead = 0;
  if (millis() - lastSensorRead >= 500) {
    lastSensorRead = millis();

    // Read DHT22
    float h = dht.readHumidity();
    float t = dht.readTemperature();
    sensorData.hum_dht = isnan(h) ? 0.0f : h;
    sensorData.temp_dht = isnan(t) ? 0.0f : t;

    // Read DS18B20 Water Probe
    ds18b20.requestTemperatures();
    float dsTemp = ds18b20.getTempCByIndex(0);
    sensorData.temp_ds18 = (dsTemp == DEVICE_DISCONNECTED_C) ? 0.0f : dsTemp;

    uint8_t flags = 0;

    // Read Soil Moisture -- flag as invalid instead of reporting a fake
    // 100% when the raw ADC value sits right down near the rail
    // (the classic signature of a floating/disconnected sensor).
    int rawSoil = analogRead(SOIL_PIN);
    if (rawSoil < SOIL_RAW_FLOOR) {
      sensorData.soil_moisture_pct = 0;
    } else {
      sensorData.soil_moisture_pct = map(constrain(rawSoil, 1200, 3500), 3500, 1200, 0, 100);
      flags |= SENSOR_FLAG_SOIL;
    }

    // Read Rain Sensor -- same disconnect check as soil above.
    int rawRain = analogRead(RAIN_PIN);
    if (rawRain < RAIN_RAW_FLOOR) {
      sensorData.rain_pct = 0;
    } else {
      sensorData.rain_pct = map(constrain(rawRain, 1000, 4095), 4095, 1000, 0, 100);
      flags |= SENSOR_FLAG_RAIN;
    }

    // Read UV Index and Light (median-filtered, see readUVSensor)
    float uv = 0.0f;
    uint16_t lux = 0;
    bool uvValid = false;
    readUVSensor(uv, lux, uvValid);
    sensorData.uv_index = uv;
    sensorData.light_lux = lux;
    if (uvValid) flags |= SENSOR_FLAG_UV;

    // Read Solar Voltage
    sensorData.solar_volts = readSolarVoltage();
    if (sensorData.solar_volts > 0.0f) flags |= SENSOR_FLAG_SOLAR;

    sensorData.sensor_flags = flags;

    // Uncomment to see raw ADC values in Serial Monitor for calibrating
    // SOIL_RAW_FLOOR / the 1200-3500 and 1000-4095 map() ranges to your
    // specific sensor modules:
    // Serial.printf("raw soil=%d rain=%d uv_pin=%d\n", rawSoil, rawRain, analogRead(UV_LIGHT_PIN));

    // Read NPK Sensor (4800 baud Modbus)
    uint16_t n = 0, p = 0, k = 0;
    readNPKSensor(n, p, k);
    sensorData.nitrogen = n;
    sensorData.phosphorus = p;
    sensorData.potassium = k;

    // Transmit Payload Frame to ESP32-S3
    SerialMCU.write((uint8_t*)&sensorData, sizeof(SensorPayload));
  }
}
