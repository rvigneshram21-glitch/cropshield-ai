#ifndef CROP_SYSTEM_DATA_H
#define CROP_SYSTEM_DATA_H

#include <Arduino.h>

#define START_BYTE_SENSOR  0xAA
#define END_BYTE_SENSOR    0x55

#define START_BYTE_CMD     0xBB
#define END_BYTE_CMD       0x66

// Sensor Telemetry Frame (Secondary ESP32 -> Primary ESP32-S3)
struct __attribute__((__packed__)) SensorPayload {
  uint8_t start_marker;
  float temp_dht;
  float hum_dht;
  float temp_ds18;
  uint16_t soil_moisture_pct;
  uint16_t rain_pct;
  uint16_t light_lux;
  float solar_volts;
  uint16_t nitrogen;
  uint16_t phosphorus;
  uint16_t potassium;
  bool pump_status;
  bool buzzer_status;
  uint8_t end_marker;
};

// Command Frame (Primary ESP32-S3 -> Secondary ESP32)
struct __attribute__((__packed__)) CommandPayload {
  uint8_t start_marker;
  bool set_pump;
  bool set_buzzer;
  uint8_t end_marker;
};

#endif