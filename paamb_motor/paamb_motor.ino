/*
 * paamb_motor.ino  -  PAAMB Motor Controller  v3.2
 * -------------------------------------------------
 * Hardware : ESP32 + PCA9685 PWM board + 7 servo joints
 * Protocol  : HTTP/1.1 (no WebSockets)
 *
 * This version keeps the known-good gait pattern from the standalone
 * sketch that moved the robot correctly, but adds the HTTP API that the
 * dashboard expects:
 *   GET /status
 *   GET /gait?name=forward|sidewinding|concertina|stop
 *   GET /reset
 *   GET /alert
 *   GET /config?amplitude=25&frequency=0.8&phase=60&bias=0&step_ms=80
 *   GET /calibrate
 */

#include <Wire.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Adafruit_PWMServoDriver.h>
#include <ArduinoJson.h>
#include <math.h>
#include "secrets.h"      // Wi-Fi credentials (NOT committed to repo)

// Wi-Fi credentials
const char* SSID     = WIFI_SSID;
const char* PASSWORD = WIFI_PASSWORD;

// PCA9685 setup
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

// Servo calibration matched to the standalone sketch that worked
#define SERVOMIN   150
#define SERVOMAX   600
#define NUM_SERVOS  7

// Known-good gait parameters from the standalone sketch
float cfg_amplitude = 25.0f;  // degrees of bend per joint
float cfg_frequency = 0.8f;   // Hz
float cfg_phase_lag = 1.0f;   // radians between joints
float cfg_phase_offset = 0.0f; // global phase offset
float cfg_bias      = 0.0f;   // degree offset added to all moving joints
int   cfg_step_ms   = 20;     // update interval

// Servo trim and plane map from the known-good sketch
int center[NUM_SERVOS] = { 90, 90, 90, 90, 90, 90, 90 };
bool isHorizontal[NUM_SERVOS] = {
  true,
  false,
  true,
  false,
  true,
  false,
  true
};

// State (fix #5: removed unreachable ALERT state; E_STOP is the actual alert)
enum RobotState { IDLE, MOVING, E_STOP, FAULT };
RobotState state = IDLE;
String activeGait = "stop";
float currentAngles[NUM_SERVOS] = {90, 90, 90, 90, 90, 90, 90};
float gaitPhase = 0.0f;
unsigned long lastStep = 0;
unsigned long lastWifiCheck = 0;
WebServer server(80);

#define WIFI_CHECK_INTERVAL_MS 10000UL

// -----------------------------------------------------------------------------
//  Helpers
// -----------------------------------------------------------------------------
uint16_t angleToPulse(float ang) {
  ang = constrain(ang, 10.0f, 170.0f);
  return (uint16_t)(SERVOMIN + (ang / 180.0f) * (SERVOMAX - SERVOMIN));
}

void setJoint(uint8_t ch, float deg) {
  if (ch >= NUM_SERVOS) {
    return;
  }
  currentAngles[ch] = constrain(deg, 0.0f, 180.0f);
  pwm.setPWM(ch, 0, angleToPulse(currentAngles[ch]));
}

void allNeutral() {
  // Fix #6: removed blocking delay(50) between joints to avoid 350ms HTTP hang
  // The PCA9685 sets all joints over I2C nearly simultaneously.
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    setJoint(i, center[i]);
  }
}

String stateStr() {
  switch (state) {
    case IDLE:   return "IDLE";
    case MOVING: return "MOVING";
    case E_STOP: return "E_STOP";
    case FAULT:  return "FAULT";
    default:     return "UNKNOWN";
  }
}

void addCORS() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

String buildStatusJson() {
  StaticJsonDocument<768> doc;  // GEN-4: increased from 512 with overflow check
  doc["state"] = stateStr();
  doc["gait"] = activeGait;
  doc["uptime_s"] = millis() / 1000UL;
  doc["amplitude"] = cfg_amplitude;
  doc["frequency"] = cfg_frequency;
  doc["phase"] = cfg_phase_offset;
  doc["phase_lag"] = cfg_phase_lag;
  doc["bias"] = cfg_bias;
  doc["step_ms"] = cfg_step_ms;

  JsonArray angles = doc.createNestedArray("current_angles");
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    angles.add(currentAngles[i]);
  }

  String out;
  serializeJson(doc, out);
  if (doc.overflowed()) Serial.println("[JSON] status truncated!");
  return out;
}

// -----------------------------------------------------------------------------
//  Gait stepping
// -----------------------------------------------------------------------------
void stepGait() {
  float dPhase = 2.0f * M_PI * cfg_frequency * (cfg_step_ms / 1000.0f);
  gaitPhase = fmodf(gaitPhase + dPhase, 2.0f * M_PI);  // BUG-3: proper phase wrapping

  float t = gaitPhase;
  float A = cfg_amplitude;
  float bias = cfg_bias;

  if (activeGait == "forward") {
    for (uint8_t i = 0; i < NUM_SERVOS; i++) {
      if (isHorizontal[i]) {
        float angle = center[i] + bias + A * sinf(t + cfg_phase_offset + (i * cfg_phase_lag));
        setJoint(i, angle);
      } else {
        setJoint(i, center[i]);
      }
    }

  } else if (activeGait == "sidewinding") {
    for (uint8_t i = 0; i < NUM_SERVOS; i++) {
      float offset = i * cfg_phase_lag;
      float dir = (i % 2 == 0) ? 1.0f : -1.0f;
      if (isHorizontal[i]) {
        float angle = center[i] + bias + dir * A * sinf(t + offset);
        setJoint(i, angle);
      } else {
        setJoint(i, center[i]);
      }
    }

  } else if (activeGait == "concertina") {
    bool firstHalf = (t < M_PI);
    for (uint8_t i = 0; i < NUM_SERVOS; i++) {
      bool odd = (i % 2) != 0;
      if (firstHalf) {
        setJoint(i, odd ? center[i] + bias + A * sinf(t) : center[i]);
      } else {
        setJoint(i, odd ? center[i] : center[i] + bias + A * sinf(t));
      }
    }
  }
}

// -----------------------------------------------------------------------------
//  HTTP handlers
// -----------------------------------------------------------------------------
void handleStatus() {
  addCORS();
  server.send(200, "application/json", buildStatusJson());
}

void handleGait() {
  addCORS();
  if (!server.hasArg("name")) {
    server.send(400, "application/json", "{\"error\":\"missing name param\"}");
    return;
  }

  if (state == E_STOP || state == FAULT) {
    // Fix #2: avoid undefined behaviour with c_str() on temporary String
    String errMsg = "{\"error\":\"reset fault first\",\"state\":\"" + stateStr() + "\"}";
    server.send(403, "application/json", errMsg);
    return;
  }

  String name = server.arg("name");
  name.toLowerCase();

  if (server.hasArg("amp")) {
    cfg_amplitude = constrain(server.arg("amp").toFloat(), 0.0f, 45.0f);  // MOTOR-3: bounds
  }
  if (server.hasArg("freq")) {
    cfg_frequency = constrain(server.arg("freq").toFloat(), 0.1f, 3.0f);  // MOTOR-3: bounds
  }
  if (server.hasArg("phase")) {
    // Dashboard sends degrees; use it as a global wave offset
    cfg_phase_offset = server.arg("phase").toFloat() * (M_PI / 180.0f);
  }
  if (server.hasArg("bias")) {
    cfg_bias = constrain(server.arg("bias").toFloat(), -30.0f, 30.0f);
  }

  if (name == "forward" || name == "sidewinding" || name == "concertina") {
    activeGait = name;
    state = MOVING;
    gaitPhase = 0.0f;
    lastStep = millis();
    Serial.println("[GAIT] " + name);
  } else if (name == "stop") {
    activeGait = "stop";
    state = IDLE;
    allNeutral();
    Serial.println("[GAIT] stop -> neutral");
  } else {
    // Fix #2: avoid undefined behaviour with c_str() on temporary String
    String errMsg = "{\"error\":\"unknown gait: " + name + "\"}";
    server.send(400, "application/json", errMsg);
    return;
  }

  server.send(200, "application/json", buildStatusJson());
}

void handleAlert() {
  addCORS();
  state = E_STOP;
  activeGait = "stop";
  allNeutral();
  Serial.println("[E-STOP] engaged");
  server.send(200, "application/json", buildStatusJson());
}

void handleReset() {
  addCORS();
  state = IDLE;
  activeGait = "stop";
  allNeutral();
  Serial.println("[RESET] cleared -> IDLE");
  server.send(200, "application/json", buildStatusJson());
}

void handleConfig() {
  addCORS();
  bool changed = false;
  if (server.hasArg("amplitude")) { cfg_amplitude = constrain(server.arg("amplitude").toFloat(), 0.0f, 45.0f); changed = true; }
  if (server.hasArg("frequency")) { cfg_frequency = constrain(server.arg("frequency").toFloat(), 0.1f, 3.0f); changed = true; }
  if (server.hasArg("phase"))     { cfg_phase_offset = server.arg("phase").toFloat() * (M_PI / 180.0f); changed = true; }  // BUG-2: degrees→radians
  if (server.hasArg("phase_lag")) { cfg_phase_lag = constrain(server.arg("phase_lag").toFloat(), 0.3f, 3.0f); changed = true; }
  if (server.hasArg("bias"))      { cfg_bias = constrain(server.arg("bias").toFloat(), -30.0f, 30.0f); changed = true; }  // NEW-1: bounded
  if (server.hasArg("step_ms"))   { cfg_step_ms = constrain(server.arg("step_ms").toInt(), 10, 200); changed = true; }  // MOTOR-3: bounds

  StaticJsonDocument<256> doc;
  doc["changed"] = changed;
  doc["amplitude"] = cfg_amplitude;
  doc["frequency"] = cfg_frequency;
  doc["phase"] = cfg_phase_offset;
  doc["phase_lag"] = cfg_phase_lag;
  doc["bias"] = cfg_bias;
  doc["step_ms"] = cfg_step_ms;
  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleCalibrate() {
  addCORS();
  state = IDLE;
  activeGait = "stop";
  allNeutral();
  Serial.println("[CALIBRATE] all joints -> neutral");
  String msg = "{\"calibrating\":true,\"angle\":90,\"joints\":" + String(NUM_SERVOS) + "}";
  server.send(200, "application/json", msg);
}

void handleOptions() {
  addCORS();
  server.send(204);
}

void handleNotFound() {
  server.send(404, "application/json", "{\"error\":\"not found\"}");
}

// -----------------------------------------------------------------------------
//  Setup / loop
// -----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== PAAMB Motor Controller v3.2 ===");

  Wire.begin(21, 22);
  Wire.setClock(400000);    // MOTOR-1: Fast mode I2C — 4x throughput
  pwm.begin();
  pwm.setOscillatorFrequency(25000000);  // PCA9685 default crystal frequency
  pwm.setPWMFreq(50);
  delay(10);
  allNeutral();
  Serial.println("[PCA9685] initialized - all joints neutral");

  WiFi.mode(WIFI_STA);
  WiFi.begin(SSID, PASSWORD);
  Serial.print("[WiFi] connecting");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[WiFi] connected - IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\n[WiFi] FAILED - will retry in loop");
    // BUG-4: Do NOT set FAULT on transient WiFi failure — robot works locally
  }

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/gait", HTTP_GET, handleGait);
  server.on("/alert", HTTP_GET, handleAlert);
  server.on("/reset", HTTP_GET, handleReset);
  server.on("/config", HTTP_GET, handleConfig);
  server.on("/calibrate", HTTP_GET, handleCalibrate);
  server.on("/status",    HTTP_OPTIONS, handleOptions);
  server.on("/gait",      HTTP_OPTIONS, handleOptions);
  server.on("/alert",     HTTP_OPTIONS, handleOptions);
  server.on("/reset",     HTTP_OPTIONS, handleOptions);
  server.on("/config",    HTTP_OPTIONS, handleOptions);
  server.on("/calibrate", HTTP_OPTIONS, handleOptions);
  server.on("/", HTTP_OPTIONS, handleOptions);
  server.onNotFound(handleNotFound);
  server.begin();
  Serial.println("[HTTP] server started on port 80");
}

void loop() {
  server.handleClient();

  unsigned long now = millis();
  if (now - lastWifiCheck >= WIFI_CHECK_INTERVAL_MS) {
    lastWifiCheck = now;
    if (WiFi.status() != WL_CONNECTED) {
      wl_status_t s = WiFi.status();
      // CONN-3: only reconnect on terminal failure states
      if (s == WL_CONNECT_FAILED || s == WL_CONNECTION_LOST || s == WL_DISCONNECTED) {
        Serial.println("[WiFi] reconnecting...");
        WiFi.disconnect(false);
        WiFi.begin(SSID, PASSWORD);
      }
    }
  }

  if (state == MOVING && (now - lastStep >= (unsigned long)cfg_step_ms)) {
    lastStep = now;
    stepGait();
  }
}
