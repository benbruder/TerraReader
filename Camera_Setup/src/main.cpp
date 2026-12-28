#include <Arduino.h>
#include <Wire.h>

const int FPGA_READY_PIN = D2;        // Use D2 macro (GPIO5), not bare integer 2
const uint8_t OV7670_I2C_ADDR = 0x21;

bool isConfigured = false;

struct RegisterData {
  uint8_t reg;
  uint8_t val;
};

// Const arrays stay in flash automatically on ESP32-S3
const RegisterData ov7670_config[] = {
  {0x12, 0x80}, // COM7: Reset all registers
  {0x12, 0x04}, // COM7: Set VGA resolution and RGB output

  {0x11, 0x01}, // CLKRC: Divide by 2 (12 MHz PCLK / 6M pixels/sec)
  {0x09, 0x00}, // COM2: Limit drive strength to reduce crosstalk

  {0x13, 0xE7}, // COM8: Enable AEC, AGC, AWB

  {0x0C, 0x00}, // COM3
  {0x3E, 0x00}, // COM14
  {0x40, 0xD0}, // COM15: RGB565 format, full output range
  {0x8C, 0x00}, // RGB444: Disable
  {0x3A, 0x04}, // TSLB: UYVY sequence
  {0x14, 0x18}, // COM9: AGC ceiling

  {0x15, 0x00}, // COM10: Allow PCLK to free-run during blanking

  {0xB0, 0x84}, // Magic register
  {0x3D, 0xC0}, // COM13: Gamma & UV Auto Adjust
  {0x04, 0x00}, // COM1: Disable CCIR656

  {0x6F, 0x9F}, // Advanced AWB
  {0x41, 0x08},
  {0x3F, 0x02}, // hardware edge enhancement
  {0x56, 0x48}, // contrast boost

  // OmniVision Default RGB Matrix
  {0x4F, 0x80}, {0x50, 0x80}, {0x51, 0x00}, {0x52, 0x22},
  {0x53, 0x5E}, {0x54, 0x80}, {0x56, 0x40}, {0x58, 0x9E},

  {0x1E, 0x33}, // MVFP: Mirror and VFlip ON

  {0xFF, 0xFF}  // End marker
};

int writeRegister(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(OV7670_I2C_ADDR);
  Wire.write(reg);
  Wire.write(val);
  int errorCode = Wire.endTransmission();
  delay(1);
  return errorCode;
}

bool configureCamera() {
  Serial.println("Starting OV7670 I2C Configuration...");
  for (int i = 0; ; i++) {
    uint8_t reg = ov7670_config[i].reg;
    uint8_t val = ov7670_config[i].val;

    if (reg == 0xFF && val == 0xFF) {
      break;
    }

    int status = writeRegister(reg, val);

    if (status != 0) {
      Serial.print("ERROR: I2C transmission failed with code ");
      Serial.print(status);
      Serial.print(" at register 0x");
      Serial.println(reg, HEX);
      return false;
    }

    if (reg == 0x12 && val == 0x80) {
      delay(100);
    }
  }
  return true;
}

void setup() {
  pinMode(FPGA_READY_PIN, OUTPUT);
  digitalWrite(FPGA_READY_PIN, LOW);

  Serial.begin(115200);
  delay(1500); // Allow native USB-CDC serial to enumerate without blocking headless boot

  Wire.begin(A4, A5);
  Wire.setClock(100000);

  Serial.println("System Booted. Waiting to detect camera...");
}

void loop() {
  Wire.beginTransmission(OV7670_I2C_ADDR);
  int pingStatus = Wire.endTransmission();

  if (pingStatus == 0) {
    if (!isConfigured) {
      Serial.println("Camera detected! Attempting configuration...");

      if (configureCamera()) {
        Serial.println("Configuration Complete. Camera is streaming.");
        digitalWrite(FPGA_READY_PIN, HIGH);
        isConfigured = true;
      } else {
        Serial.println("Configuration failed midway. Will retry in 5 seconds.");
      }
    } else {
      Serial.println("Status: Camera connected and streaming normally.");
    }
    delay(5000);
  } else {
    if (isConfigured) {
      Serial.println("WARNING: Camera disconnected or crashed! Halting FPGA.");
      digitalWrite(FPGA_READY_PIN, LOW);
      isConfigured = false;
    } else {
      Serial.println("Camera not found. Check wiring and 24MHz XCLK. Retrying in 2s...");
    }
    delay(2000);
  }
}