#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <WiFi.h>
#include <WebServer.h>

const int FPGA_READY_PIN = D2;        // Use D2 macro (GPIO5), not bare integer 2
const uint8_t OV7670_I2C_ADDR = 0x21;

bool isConfigured = false;

struct RegisterData {
  uint8_t reg;
  uint8_t val;
};

// --- Wi-Fi Config ---
#define USE_AP_MODE 0   // 0 = Join Wi-Fi (STA), 1 = Broadcast own hotspot (AP @ 192.168.4.1)
const char* WIFI_SSID = "The Hub (2.4)";
const char* WIFI_PASS = "israel420";

// --- SPI Config (Symbolic D-labels work in both Nano & GPIO pin numbering modes) ---
static constexpr int PIN_CS          = D10;
static constexpr int PIN_FRAME_READY = D9;
static constexpr uint32_t SPI_HZ     = 4000000;  // 4 MHz (bump to 8-10 MHz once verified)

static constexpr uint16_t CROP_W         = 128;
static constexpr uint16_t CROP_H         = 64;
static constexpr size_t   HDR_BYTES      = 32;
static constexpr size_t   PIX_BYTES      = CROP_W * CROP_H * 2;          // 16,384
static constexpr size_t   PKT_BYTES      = HDR_BYTES + PIX_BYTES;        // 16,416
static constexpr size_t   BMP_HDR_BYTES  = 54;
static constexpr size_t   BMP_PIX_BYTES  = CROP_W * CROP_H * 3;          // 24,576
static constexpr size_t   BMP_TOTAL_BYTES = BMP_HDR_BYTES + BMP_PIX_BYTES; // 24,630

struct __attribute__((packed)) PlateHeader {
  uint16_t magic;
  uint16_t frame_id;
  int16_t  det_logit;
  uint16_t flags;
  uint16_t tl_x, tl_y;
  uint16_t tr_x, tr_y;
  uint16_t br_x, br_y;
  uint16_t bl_x, bl_y;
  uint8_t  reserved[8];
};

static uint8_t     spi_rx[PKT_BYTES];
static uint8_t     bmp_buf[BMP_TOTAL_BYTES];
static PlateHeader last_hdr = {};
static uint32_t    good_frames = 0;
static uint32_t    bad_magic   = 0;
static bool        has_frame   = false;

WebServer server(80);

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

// Top-down 24-bit uncompressed BMP header (biHeight = -64)
void initBmpHeader() {
  memset(bmp_buf, 0, BMP_HDR_BYTES);
  bmp_buf[0] = 'B';
  bmp_buf[1] = 'M';
  uint32_t fileSize = BMP_TOTAL_BYTES;
  uint32_t dataOff  = BMP_HDR_BYTES;
  uint32_t dibSize  = 40;
  int32_t  width    = CROP_W;
  int32_t  height   = -((int32_t)CROP_H);  // negative = top-down row order
  uint16_t planes   = 1;
  uint16_t bpp      = 24;
  uint32_t imgSize  = BMP_PIX_BYTES;

  memcpy(bmp_buf + 2,  &fileSize, 4);
  memcpy(bmp_buf + 10, &dataOff,  4);
  memcpy(bmp_buf + 14, &dibSize,  4);
  memcpy(bmp_buf + 18, &width,    4);
  memcpy(bmp_buf + 22, &height,   4);
  memcpy(bmp_buf + 26, &planes,   2);
  memcpy(bmp_buf + 28, &bpp,      2);
  memcpy(bmp_buf + 34, &imgSize,  4);
}

void rgb565ToBmp24(const uint8_t* src_bytes) {
  uint8_t* dst = bmp_buf + BMP_HDR_BYTES;
  for (size_t i = 0; i < (size_t)CROP_W * CROP_H; ++i) {
    uint16_t p = (uint16_t)src_bytes[2 * i] | ((uint16_t)src_bytes[2 * i + 1] << 8);
    uint8_t r5 = (p >> 11) & 0x1F;
    uint8_t g6 = (p >> 5)  & 0x3F;
    uint8_t b5 =  p        & 0x1F;
    *dst++ = (b5 << 3) | (b5 >> 2);  // B
    *dst++ = (g6 << 2) | (g6 >> 4);  // G
    *dst++ = (r5 << 3) | (r5 >> 2);  // R
  }
}

void pollFpgaFrame() {
  if (digitalRead(PIN_FRAME_READY) != HIGH) return;

  SPI.beginTransaction(SPISettings(SPI_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(2);
  SPI.transferBytes(nullptr, spi_rx, PKT_BYTES);
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();

  PlateHeader hdr;
  memcpy(&hdr, spi_rx, sizeof(PlateHeader));
  if (hdr.magic == 0xA55A) {
    last_hdr = hdr;
    rgb565ToBmp24(spi_rx + HDR_BYTES);
    good_frames++;
    has_frame = true;
  } else {
    bad_magic++;
    if ((bad_magic % 20) == 1) {
      Serial.printf("[SPI] Bad magic: 0x%04X (total bad=%lu)\n", hdr.magic, (unsigned long)bad_magic);
    }
  }
}

void handleRoot() {
  static const char HTML[] PROGMEM = R"rawliteral(
<!doctype html><html><head><meta charset="utf-8"><title>DE10-Lite ALPR</title>
<style>
  body{background:#121417;color:#e6edf3;font-family:monospace;text-align:center;margin:28px}
  img{width:512px;height:256px;image-rendering:pixelated;border:2px solid #3fb950;background:#000}
  pre{display:inline-block;text-align:left;background:#1c2128;padding:12px 18px;border-radius:6px}
</style></head><body>
  <h2>DE10-Lite Live Plate Crop (128x64 RGB565)</h2>
  <img id="crop" src="/plate.bmp" alt="Waiting for frame..."/><br><br>
  <pre id="meta">Waiting for FPGA...</pre>
  <script>
    async function tick() {
      const t = Date.now();
      document.getElementById('crop').src = '/plate.bmp?t=' + t;
      try {
        const r = await fetch('/meta.json?t=' + t);
        document.getElementById('meta').textContent = JSON.stringify(await r.json(), null, 2);
      } catch (e) {}
    }
    setInterval(tick, 250);
    tick();
  </script>
</body></html>
)rawliteral";
  server.send(200, "text/html", HTML);
}

void handleBmp() {
  if (!has_frame) {
    server.send(503, "text/plain", "No frame received yet");
    return;
  }
  server.sendHeader("Cache-Control", "no-store");
  server.setContentLength(BMP_TOTAL_BYTES);
  server.send(200, "image/bmp", "");
  server.client().write(bmp_buf, BMP_TOTAL_BYTES);
}

void handleMeta() {
  char json[256];
  float logit_f = last_hdr.det_logit / 2048.0f;
  snprintf(
      json, sizeof(json),
      "{\"frame_id\":%u,\"good_frames\":%lu,\"bad_magic\":%lu,"
      "\"valid\":%u,\"det_logit\":%.3f,"
      "\"corners\":[[%u,%u],[%u,%u],[%u,%u],[%u,%u]]}",
      last_hdr.frame_id, (unsigned long)good_frames, (unsigned long)bad_magic,
      (unsigned)(last_hdr.flags & 1), logit_f,
      last_hdr.tl_x, last_hdr.tl_y, last_hdr.tr_x, last_hdr.tr_y,
      last_hdr.br_x, last_hdr.br_y, last_hdr.bl_x, last_hdr.bl_y);
  server.sendHeader("Cache-Control", "no-store");
  server.send(200, "application/json", json);
}

static unsigned long lastCamCheckMs = 0;

void checkCamera() {
  unsigned long now = millis();
  unsigned long interval = isConfigured ? 5000UL : 2000UL;
  if (lastCamCheckMs != 0 && (now - lastCamCheckMs) < interval) {
    return;
  }
  lastCamCheckMs = now;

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
        Serial.println("Configuration failed midway. Will retry in 2s.");
      }
    } else {
      Serial.println("Status: Camera connected and streaming normally.");
    }
  } else {
    if (isConfigured) {
      Serial.println("WARNING: Camera disconnected or crashed! Halting FPGA.");
      digitalWrite(FPGA_READY_PIN, LOW);
      isConfigured = false;
    } else {
      Serial.println("Camera not found. Check wiring and 24MHz XCLK. Retrying in 2s...");
    }
  }
}

void setup() {
  pinMode(FPGA_READY_PIN, OUTPUT);
  digitalWrite(FPGA_READY_PIN, LOW);
  initBmpHeader();

  Serial.begin(115200);
  delay(1500);  // Allow native USB-CDC serial to enumerate

  pinMode(PIN_CS, OUTPUT);
  digitalWrite(PIN_CS, HIGH);
  pinMode(PIN_FRAME_READY, INPUT);
  SPI.begin();

  Wire.begin(A4, A5);
  Wire.setClock(100000);

  // Bring up the camera immediately before waiting on Wi-Fi
  checkCamera();

#if USE_AP_MODE
  WiFi.mode(WIFI_AP);
  WiFi.softAP("DE10-ALPR", "12345678");
  Serial.print("AP Mode -> http://");
  Serial.println(WiFi.softAPIP());
#else
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to Wi-Fi");
  unsigned long startMs = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startMs) < 10000UL) {
    delay(300);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("\nReady -> http://");
    Serial.println(WiFi.localIP());
  } else {
    Serial.printf("\nWi-Fi failed (status=%d). Falling back to AP Mode...\n", (int)WiFi.status());
    WiFi.disconnect(true);
    WiFi.mode(WIFI_AP);
    WiFi.softAP("DE10-ALPR", "12345678");
    Serial.print("AP Mode (SSID: DE10-ALPR) -> http://");
    Serial.println(WiFi.softAPIP());
  }
#endif

  server.on("/", handleRoot);
  server.on("/plate.bmp", handleBmp);
  server.on("/meta.json", handleMeta);
  server.begin();
  Serial.println("HTTP server started.");
}

void loop() {
  checkCamera();
  pollFpgaFrame();
  server.handleClient();
}