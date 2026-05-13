#include <Wire.h>
#include <avr/pgmspace.h>
#include <Arduino.h>

const int FPGA_READY_PIN = 2; 
const uint8_t OV7670_I2C_ADDR = 0x21; 

// State tracking variable
bool isConfigured = false;

struct RegisterData {
  uint8_t reg;
  uint8_t val;
};

// The Final RGB565 Magic Array
const RegisterData ov7670_config[] PROGMEM = {
  {0x12, 0x80}, // COM7: Reset all registers
  {0x12, 0x04}, // COM7: Set VGA resolution and RGB output
  {0x11, 0x80}, // CLKRC: Internal clock pre-scaler
  
  {0x13, 0xE7}, // COM8: ENABLE Auto-Exposure, Auto-Gain, and Auto-White Balance
  
  {0x0C, 0x00}, // COM3
  {0x3E, 0x00}, // COM14
  {0x40, 0xD0}, // COM15: RGB565 format, full output range
  {0x8C, 0x00}, // RGB444: Disable
  {0x3A, 0x04}, // TSLB: UYVY sequence
  {0x14, 0x18}, // COM9: AGC ceiling
  {0x15, 0x20}, // COM10: Phase lock
  
  {0x3B, 0x0A}, // COM11: Disable Night Mode (Forces strict framerate lock)
  
  {0xB0, 0x84}, // THE MAGIC REGISTER
  {0x3D, 0xC0}, // COM13: Turn on Gamma & UV Auto Adjust (Fixes washed-out colors)
  {0x04, 0x00}, // COM1: Disable CCIR656 format just in case
  
  // OmniVision Default RGB Matrix (Plays perfectly with AWB)
  {0x4F, 0x80}, {0x50, 0x80}, {0x51, 0x00}, {0x52, 0x22}, 
  {0x53, 0x5E}, {0x54, 0x80}, {0x56, 0x40}, {0x58, 0x9E},
  
  {0x1E, 0x33}, // MVFP: Mirror and VFlip ON (Change to 0x03 if upside down)
  
  {0xFF, 0xFF}  // End marker
};

// Helper function to write and check a single register
int writeRegister(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(OV7670_I2C_ADDR);
  Wire.write(reg);
  Wire.write(val);
  int errorCode = Wire.endTransmission(); 
  delay(1); 
  return errorCode;
}

// Function to handle the entire configuration loop
bool configureCamera() {
  Serial.println("Starting OV7670 I2C Configuration...");
  for (int i = 0; ; i++) {
    uint8_t reg = pgm_read_byte(&ov7670_config[i].reg);
    uint8_t val = pgm_read_byte(&ov7670_config[i].val);

    if (reg == 0xFF && val == 0xFF) {
      break; 
    }

    int status = writeRegister(reg, val);

    if (status != 0) {
      Serial.print("ERROR: I2C transmission failed with code ");
      Serial.print(status);
      Serial.print(" at register 0x");
      Serial.println(reg, HEX);
      return false; // Configuration failed
    }

    if (reg == 0x12 && val == 0x80) {
      delay(100); // Give the camera time to reboot after reset
    }
  }
  return true; // Configuration succeeded
}

void setup() {
  pinMode(FPGA_READY_PIN, OUTPUT);
  digitalWrite(FPGA_READY_PIN, LOW); // Start with FPGA paused

  Serial.begin(9600);
  Wire.begin();
  Wire.setClock(100000); 

  Serial.println("System Booted. Waiting to detect camera...");
}

void loop() {
  // 1. Ping the camera address just like the scanner does
  Wire.beginTransmission(OV7670_I2C_ADDR);
  int pingStatus = Wire.endTransmission();

  if (pingStatus == 0) {
    // Camera is physically connected and responding
    if (!isConfigured) {
      Serial.println("Camera detected! Attempting configuration...");
      
      if (configureCamera()) {
        Serial.println("Configuration Complete. Camera is streaming.");
        digitalWrite(FPGA_READY_PIN, HIGH); // Tell FPGA it is safe to capture
        isConfigured = true;
      } else {
        Serial.println("Configuration failed midway. Will retry in 5 seconds.");
      }
    } else {
      // Camera is already configured and still responding perfectly
      Serial.println("Status: Camera connected and streaming normally.");
    }
    delay(5000); // Check every 7.5 seconds to avoid spamming the serial monitor
  } 
  else {
    // Camera did not respond to the ping (unplugged, or XCLK missing)
    if (isConfigured) {
      Serial.println("WARNING: Camera disconnected or crashed! Halting FPGA.");
      digitalWrite(FPGA_READY_PIN, LOW); // Stop the FPGA immediately
      isConfigured = false;              // Reset state so it reconfigures when plugged back in
    } else {
      Serial.println("Camera not found. Check wiring and 24MHz XCLK. Retrying in 2s...");
    }
    delay(2000);
  }
}