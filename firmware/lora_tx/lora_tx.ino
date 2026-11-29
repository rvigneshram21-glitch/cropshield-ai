#include <SPI.h>
#include <LoRa.h>

#define SS 5
#define RST 14
#define DIO0 2

void setup() {
  Serial.begin(115200);

  LoRa.setPins(SS, RST, DIO0);

  if (!LoRa.begin(433E6)) {
    Serial.println("LoRa Failed");
    while (1);
  }

  Serial.println("LoRa Initializing OK!");
  Serial.println("Connected Success");
}

void loop() {

  Serial.println("Sending: Hii");

  LoRa.beginPacket();
  LoRa.print("Hii");
  LoRa.endPacket();

  delay(5000);
}