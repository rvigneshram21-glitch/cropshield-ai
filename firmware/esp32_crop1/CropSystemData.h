#ifndef CROP_SYSTEM_DATA_H
#define CROP_SYSTEM_DATA_H

#include <Arduino.h>

// ==========================================
// Shared frame markers used by BOTH boards.
// Do not change these without recompiling and
// flashing both the primary (ESP32-S3) and the
// secondary (ESP32) sketches together.
// ==========================================

#define START_BYTE_SENSOR  0xAA
#define END_BYTE_SENSOR    0x55

#define START_BYTE_CMD     0xBB
#define END_BYTE_CMD       0x66

// Bit positions inside SensorPayload.sensor_flags.
// A bit is SET when that analog sensor's reading is considered VALID
// (raw ADC value is away from the rails). If a bit is CLEAR, the
// corresponding value in the payload should be treated as "not
// connected" rather than a real reading -- this is what stops a
// floating/disconnected sensor from silently reporting a fake 100%
// or a random-looking value.
#define SENSOR_FLAG_SOIL   0x01
#define SENSOR_FLAG_RAIN   0x02
#define SENSOR_FLAG_UV     0x04
#define SENSOR_FLAG_SOLAR  0x08

// Telemetry Data Frame (Standard ESP32 -> ESP32-S3)
struct __attribute__((__packed__)) SensorPayload {
  uint8_t start_marker;
  float temp_dht;
  float hum_dht;
  float temp_ds18;
  uint16_t soil_moisture_pct;
  uint16_t rain_pct;
  float uv_index;
  uint16_t light_lux;
  float solar_volts;
  uint16_t nitrogen;
  uint16_t phosphorus;
  uint16_t potassium;
  bool pump_status;
  bool buzzer_status;
  uint8_t sensor_flags;
  uint8_t end_marker;
};

// Command Frame (ESP32-S3 -> Standard ESP32)
struct __attribute__((__packed__)) CommandPayload {
  uint8_t start_marker;
  bool set_pump;       // Manual Pump ON/OFF
  bool auto_mode;      // Auto Moisture Control Toggle
  bool set_buzzer;
  uint8_t end_marker;
};

#endif
