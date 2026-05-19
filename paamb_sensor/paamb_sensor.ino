/*
 * paamb_sensor.ino  –  PAAMB Sensor Node  v2.1
 * ──────────────────────────────────────────────
 * Hardware : ESP32 + MQ135 gas sensor (analog) + BMP280 pressure/temp (I2C)
 * Protocol : HTTP/1.1 (no WebSockets)
 *
 * Endpoints (all GET, JSON response, CORS *):
 *   /data       – full telemetry snapshot
 *   /baseline   – recapture pressure baseline at current location
 *
 * JSON shape (/data):
 * {
 *   "gas_raw":         1024,        // raw ADC 0-4095
 *   "gas_filtered":    987,         // EMA-smoothed value
 *   "gas_warning":     false,       // gas_filtered > GAS_WARN_THR
 *   "gas_critical":    false,       // gas_filtered > GAS_CRIT_THR
 *   "warming_up":      false,       // true during first WARMUP_MS
 *   "warmup_remain_s": 0,           // seconds until sensor ready
 *   "temperature":     27.4,        // °C from BMP280
 *   "pressure":        1012.6,      // hPa from BMP280
 *   "p_baseline":      1012.6,      // captured baseline hPa
 *   "p_drop":          0.000,       // baseline - current  (positive = deeper)
 *   "uptime_s":        142,         // seconds since boot
 *   "bmp_ok":          true         // false if BMP280 not detected
 * }
 *
 * Libraries required:
 *   – Adafruit BMP280 Library
 *   – Adafruit BusIO  (dependency)
 *   – ArduinoJson  v6 or v7
 *
 * Wiring
 *   BMP280 SDA  → GPIO 21
 *   BMP280 SCL  → GPIO 22
 *   MQ135 AOUT  → GPIO 34  (ADC1_CH6 — input only, no internal pull-up)
 *   MQ135 VCC   → 5 V, GND → GND
 *
 * v2.1 changes
 *   • ADC_11db → ADC_ATTEN_DB_11  (deprecated in ESP32 Arduino core ≥ 2.0.0)
 *   • WiFi reconnect in loop() — device re-associates if AP drops
 */

#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <Adafruit_BMP280.h>
#include <ArduinoJson.h>
#include "secrets.h"      // Wi-Fi credentials (NOT committed to repo)

// ── Wi-Fi ─────────────────────────────────────────────────────────────────────
const char* SSID     = WIFI_SSID;
const char* PASSWORD = WIFI_PASSWORD;

// ── Pins ──────────────────────────────────────────────────────────────────────
#define MQ135_PIN   34          // ADC1  (must be ADC1 channel; ADC2 conflicts with WiFi)

// ── MQ135 thresholds (raw ADC 12-bit, 0-4095) ────────────────────────────────
// Fresh air indoors: typically 200-400
// Adjust based on calibration in your environment
#define GAS_WARN_THR   900     // ~light gas presence
#define GAS_CRIT_THR  1500     // ~dangerous concentration

// ── MQ135 warmup ─────────────────────────────────────────────────────────────
#define WARMUP_MS   120000UL    // 120 s warm-up after power-on
#define EMA_ALPHA   0.12f       // exponential moving average weight  (0 < α ≤ 1)

// ── BMP280 ───────────────────────────────────────────────────────────────────
Adafruit_BMP280 bmp;
bool bmpOk = false;

// ── State ────────────────────────────────────────────────────────────────────
float   gasFiltered   = 0.0f;   // EMA result
float   pBaseline     = 0.0f;   // pressure reference at pipeline entry
int     cachedGasRaw  = 0;      // latest ADC sample from loop()
float   cachedPressure = 0.0f;  // latest BMP280 pressure from loop()
float   cachedTemperature = 0.0f; // latest BMP280 temperature from loop()

WebServer server(80);

// ── WiFi reconnect timing ─────────────────────────────────────────────────────
unsigned long lastWifiCheck = 0;
#define WIFI_CHECK_INTERVAL_MS  10000UL   // check every 10 s

// ─────────────────────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────────────────────
void addCORS() {
  server.sendHeader("Access-Control-Allow-Origin",  "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

// ── Warmup timing (fix #4: millis() rollover-safe) ─────────────────────────────
static unsigned long bootMs = 0;  // captured at setup() to handle ~49-day rollover

bool isWarmingUp() {
  return (millis() - bootMs) < WARMUP_MS;
}

int warmupRemainS() {
  unsigned long elapsed = millis() - bootMs;
  if (elapsed >= WARMUP_MS) return 0;
  return (int)((WARMUP_MS - elapsed) / 1000UL);
}

void captureBaseline() {
  if (bmpOk) {
    pBaseline = bmp.readPressure() / 100.0f;   // Pa → hPa
    Serial.printf("[BASELINE] captured %.3f hPa\n", pBaseline);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Route handlers
// ─────────────────────────────────────────────────────────────────────────────
void handleData() {
  addCORS();

  int    gasRaw  = cachedGasRaw;
  float  pNow    = bmpOk ? cachedPressure : 0.0f;
  float  tempNow = bmpOk ? cachedTemperature : 0.0f;
  float  pDrop   = pBaseline - pNow;   // positive when deeper in pipe

  StaticJsonDocument<384> doc;
  doc["gas_raw"]        = gasRaw;
  doc["gas_filtered"]   = (int)gasFiltered;
  doc["gas_warning"]    = (!isWarmingUp() && gasFiltered > GAS_WARN_THR);
  doc["gas_critical"]   = (!isWarmingUp() && gasFiltered > GAS_CRIT_THR);
  doc["warming_up"]     = isWarmingUp();
  doc["warmup_remain_s"]= warmupRemainS();

  // Round to 2 decimal places for display
  doc["temperature"] = roundf(tempNow * 100) / 100.0f;
  doc["pressure"]    = roundf(pNow    * 100) / 100.0f;
  doc["p_baseline"]  = roundf(pBaseline * 1000) / 1000.0f;
  doc["p_drop"]      = roundf(pDrop    * 1000) / 1000.0f;
  doc["uptime_s"]    = (int)(millis() / 1000UL);
  doc["bmp_ok"]      = bmpOk;

  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleBaseline() {
  addCORS();

  if (!bmpOk) {
    server.send(503, "application/json", "{\"ok\":false,\"error\":\"bmp280 not detected\"}");
    return;
  }

  captureBaseline();

  StaticJsonDocument<128> doc;
  doc["p_baseline"] = roundf(pBaseline * 1000) / 1000.0f;
  doc["ok"]         = true;

  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleOptions() {
  addCORS();
  server.send(204);
}

void handleNotFound() {
  server.send(404, "application/json", "{\"error\":\"not found\"}");
}

// ─────────────────────────────────────────────────────────────────────────────
//  setup()
// ─────────────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== PAAMB Sensor Node v2.1 ===");

  // BMP280 on default I2C (GPIO 21/22)
  Wire.begin(21, 22);
  bmpOk = bmp.begin(0x76);    // try 0x76 first; if fail try 0x77
  if (!bmpOk) bmpOk = bmp.begin(0x77);
  if (bmpOk) {
    // Recommended settings for indoor navigation / weather monitoring
    bmp.setSampling(Adafruit_BMP280::MODE_NORMAL,
                    Adafruit_BMP280::SAMPLING_X2,    // temperature
                    Adafruit_BMP280::SAMPLING_X16,   // pressure
                    Adafruit_BMP280::FILTER_X16,
                    Adafruit_BMP280::STANDBY_MS_63);
    Serial.println("[BMP280] found and configured");
  } else {
    Serial.println("[BMP280] NOT found — check wiring / I2C address");
  }

  // MQ135 ADC
  analogReadResolution(12);              // 12-bit = 0-4095
  analogSetAttenuation(ADC_ATTEN_DB_MAX);  // Full 0-3.3V range (compiler-suggested alias)
  // Capture boot time for rollover-safe millis() arithmetic (fix #4)
  bootMs = millis();

  // Seed EMA with average of 8 readings to reduce startup noise
  long seed = 0;
  for (int i = 0; i < 8; i++) { seed += analogRead(MQ135_PIN); delay(5); }
  gasFiltered = (float)(seed / 8);
  cachedGasRaw = (int)gasFiltered;
  Serial.printf("[MQ135] pin %d, initial ADC=%d, warmup=%lu s\n",
                MQ135_PIN, (int)gasFiltered, WARMUP_MS / 1000UL);

  // Wi-Fi
  WiFi.mode(WIFI_STA);
  WiFi.begin(SSID, PASSWORD);
  Serial.print("[WiFi] connecting");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(500); Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[WiFi] connected — IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\n[WiFi] FAILED — will retry in loop");
  }

  // Capture initial pressure baseline once BMP280 is stable
  Serial.println("[BMP280] waiting for filter to settle...");
  delay(4000);
  if (bmpOk) {
    cachedPressure = bmp.readPressure() / 100.0f;
    cachedTemperature = bmp.readTemperature();
  }
  captureBaseline();
  Serial.println("[BMP280] baseline ready");

  server.on("/data",     HTTP_GET,     handleData);
  server.on("/data",     HTTP_OPTIONS, handleOptions);
  server.on("/baseline", HTTP_GET,     handleBaseline);
  server.on("/baseline", HTTP_OPTIONS, handleOptions);
  server.on("/",         HTTP_OPTIONS, handleOptions);
  server.onNotFound(handleNotFound);
  server.begin();
  Serial.println("[HTTP] server started on port 80");
}

// ─────────────────────────────────────────────────────────────────────────────
//  loop()
// ─────────────────────────────────────────────────────────────────────────────
void loop() {
  server.handleClient();

  // ── WiFi reconnect ──────────────────────────────────────────────────────────
  unsigned long now = millis();
  if (now - lastWifiCheck >= WIFI_CHECK_INTERVAL_MS) {
    lastWifiCheck = now;
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WiFi] reconnecting…");
      WiFi.disconnect(false);
      WiFi.begin(SSID, PASSWORD);
    }
  }

  // ── EMA gas update — every 200 ms ──────────────────────────────────────────
  static unsigned long lastRead = 0;
  if (now - lastRead >= 200) {
    lastRead = now;
    cachedGasRaw = analogRead(MQ135_PIN);
    float raw = (float)cachedGasRaw;
    gasFiltered = EMA_ALPHA * raw + (1.0f - EMA_ALPHA) * gasFiltered;
  }

  static unsigned long lastBmpRead = 0;
  if (bmpOk && now - lastBmpRead >= 100) {
    lastBmpRead = now;
    cachedPressure = bmp.readPressure() / 100.0f;
    cachedTemperature = bmp.readTemperature();
  }
}
