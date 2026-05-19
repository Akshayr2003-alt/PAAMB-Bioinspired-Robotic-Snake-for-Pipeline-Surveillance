/*
 * paamb_cam.ino  -  PAAMB Camera Node  v2.1
 * ------------------------------------------------------------
 * Hardware : AI-Thinker ESP32-CAM (OV2640)
 * Protocol  : HTTP MJPEG stream + status page
 *
 * PSRAM FIX:
 *   This version uses PIXFORMAT_RGB565 + frame2jpg() instead of
 *   native JPEG capture. That avoids the "JPEG format is not
 *   supported on this sensor" failure and uses PSRAM for frame
 *   buffering.
 *
 * Endpoints:
 *   GET /stream   - MJPEG stream
 *   GET /         - HTML status page
 *   GET /status   - JSON status
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_rom_sys.h"
#include <WiFi.h>
#include <ArduinoJson.h>
#include "secrets.h"      // Wi-Fi credentials (NOT committed to repo)

// Wi-Fi credentials
const char* STA_SSID = WIFI_SSID;
const char* STA_PASSWORD = WIFI_PASSWORD;
const char* AP_SSID = "PAAMB-CAM";
const char* AP_PASSWORD = WIFI_AP_PASSWORD;  // NEW-2: moved to secrets.h

// Camera tuning
#define FRAME_SIZE FRAMESIZE_QVGA
#define JPEG_QUALITY 80

// AI-Thinker ESP32-CAM pin map
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define CAMERA_LED_PIN 4

httpd_handle_t httpd = NULL;
bool staConnected = false;
unsigned long lastWifiCheck = 0;
#define WIFI_CHECK_INTERVAL_MS 10000UL

static esp_err_t optionsHandler(httpd_req_t* req) {
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Methods", "GET, OPTIONS");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Headers", "Content-Type");
  httpd_resp_set_status(req, "204 No Content");  // Fix #7: proper CORS pre-flight response
  return httpd_resp_send(req, NULL, 0);
}

static void addCors(httpd_req_t* req) {
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
}

static bool initCamera() {
  if (!psramFound()) {
    Serial.println("[CAM] PSRAM not detected - enable PSRAM in Tools");
    return false;
  }

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count = 2;                        // CAM-1: double-buffer for FPS
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;     // CAM-1: always grab newest

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init FAILED: 0x%x\n", err);
    return false;
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor) {
    sensor->set_vflip(sensor, 0);
    sensor->set_hmirror(sensor, 0);
    sensor->set_brightness(sensor, 0);
    sensor->set_contrast(sensor, 0);
    sensor->set_saturation(sensor, 0);
    sensor->set_whitebal(sensor, 1);
    sensor->set_awb_gain(sensor, 1);
    sensor->set_exposure_ctrl(sensor, 1);
  }

  Serial.println("[CAM] init OK - RGB565 + PSRAM");
  return true;
}

static void initWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(STA_SSID, STA_PASSWORD);
  Serial.print("[WiFi] connecting");
  unsigned long startMs = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startMs < 15000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    staConnected = true;
    Serial.println();
    Serial.print("[WiFi] connected - IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println();
    Serial.println("[WiFi] STA failed - starting AP");
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASSWORD);
    staConnected = false;
    Serial.print("[WiFi] AP IP: ");
    Serial.println(WiFi.softAPIP());
  }
}

static esp_err_t streamHandler(httpd_req_t* req) {
  addCors(req);
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");

  int64_t lastFrameUs = esp_timer_get_time(); // PERF-11: initialize timing baseline
  const int64_t frameIntervalUs = 66000LL;   // 66ms = ~15fps

  while (true) {
    camera_fb_t* fb = NULL;
    // BUG-5: retry on transient stalls instead of killing stream on first miss
    for (int attempt = 0; attempt < 5 && !fb; attempt++) {
      fb = esp_camera_fb_get();
      if (!fb) delay(10);
    }
    if (!fb) {
      Serial.println("[CAM] frame capture failed after retries");
      return ESP_FAIL;
    }

    uint8_t* jpgBuf = NULL;
    size_t jpgLen = 0;
    bool converted = frame2jpg(fb, JPEG_QUALITY, &jpgBuf, &jpgLen);
    esp_camera_fb_return(fb);

    if (!converted || !jpgBuf || jpgLen == 0) {
      if (jpgBuf) {
        free(jpgBuf);
      }
      Serial.println("[CAM] JPEG conversion failed — skipping frame");
      continue;
    }

    char header[128];
    int headerLen = snprintf(header, sizeof(header),
                             "--frame\r\n"
                             "Content-Type: image/jpeg\r\n"
                             "Content-Length: %u\r\n\r\n",
                             (unsigned)jpgLen);
    if (httpd_resp_send_chunk(req, header, headerLen) != ESP_OK ||
        httpd_resp_send_chunk(req, (const char*)jpgBuf, jpgLen) != ESP_OK ||
        httpd_resp_send_chunk(req, "\r\n", 2) != ESP_OK) {
      free(jpgBuf);
      return ESP_FAIL;
    }

    free(jpgBuf);
    // PERF-11: microsecond-accurate frame pacing, avoids truncation jitter
    int64_t frameEnd = lastFrameUs + frameIntervalUs;
    int64_t nowUs = esp_timer_get_time();
    if (nowUs < frameEnd) {
      int64_t waitUs = frameEnd - nowUs;
      if (waitUs >= 1000) {
        vTaskDelay(pdMS_TO_TICKS(waitUs / 1000));
      } else {
        esp_rom_delay_us((uint32_t)waitUs);
      }
    }
    lastFrameUs = frameEnd;
  }
}

static esp_err_t captureHandler(httpd_req_t* req) {
  addCors(req);
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Capture failed");
    return ESP_FAIL;
  }

  uint8_t* jpgBuf = NULL;
  size_t jpgLen = 0;
  bool ok = frame2jpg(fb, JPEG_QUALITY, &jpgBuf, &jpgLen);
  esp_camera_fb_return(fb);

  if (!ok || !jpgBuf || jpgLen == 0) {
    if (jpgBuf) {
      free(jpgBuf);
    }
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "JPEG encode failed");
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  esp_err_t ret = httpd_resp_send(req, (const char*)jpgBuf, jpgLen);
  free(jpgBuf);
  return ret;
}

static esp_err_t statusHandler(httpd_req_t* req) {
  addCors(req);
  httpd_resp_set_type(req, "text/html");

  String ip = staConnected ? WiFi.localIP().toString() : WiFi.softAPIP().toString();
  String frameLabel = (FRAME_SIZE == FRAMESIZE_QQVGA) ? "160x120" :
                      (FRAME_SIZE == FRAMESIZE_QVGA) ? "320x240" : "640x480";

  String html = "<!DOCTYPE html><html><head>"
    "<meta charset='UTF-8'>"
    "<meta name='viewport' content='width=device-width, initial-scale=1'>"
    "<title>PAAMB Camera</title>"
    "<style>"
    "body{background:#0a0e16;color:#e0e8f0;font-family:monospace;padding:20px}"
    "h2{color:#42d3ff}"
    ".card{background:#111827;border:1px solid #1e3a5f;padding:16px;margin:10px 0;border-radius:8px}"
    ".val{font-size:18px;font-weight:bold;color:#42d3ff}"
    "a{color:#42d3ff}"
    "</style></head><body>"
    "<h2>PAAMB Camera Node</h2>"
    "<div class='card'>"
    "<p>Stream URL: <a href='/stream' target='_blank'>http://" + ip + "/stream</a></p>"
    "<p>Status: <span class='val'>OK</span></p>"
    "<p>Mode: " + String(staConnected ? "STA" : "AP") + "</p>"
    "<p>Format: RGB565 to JPEG via frame2jpg, PSRAM enabled</p>"
    "<p>Resolution: " + frameLabel + "</p>"
    "</div></body></html>";

  return httpd_resp_send(req, html.c_str(), html.length());
}

static esp_err_t jsonStatusHandler(httpd_req_t* req) {
  addCors(req);
  httpd_resp_set_type(req, "application/json");

  StaticJsonDocument<256> doc;
  doc["uptime_s"] = millis() / 1000UL;
  doc["frame_size"] = FRAME_SIZE;
  doc["quality"] = JPEG_QUALITY;
  doc["ip"] = staConnected ? WiFi.localIP().toString() : WiFi.softAPIP().toString();
  doc["mode"] = staConnected ? "STA" : "AP";

  String out;
  serializeJson(doc, out);
  return httpd_resp_send(req, out.c_str(), out.length());
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n=== PAAMB Camera Node v2.1 ===");

  // GEN-2: Do NOT configure GPIO 4 as output — conflicts with PSRAM on AI-Thinker
  // pinMode(CAMERA_LED_PIN, OUTPUT);
  // digitalWrite(CAMERA_LED_PIN, LOW);

  if (!initCamera()) {
    Serial.println("[CAM] fatal - halting");
    while (true) {
      delay(1000);
    }
  }

  initWiFi();

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.max_open_sockets = 7;
  config.lru_purge_enable = true;

  if (httpd_start(&httpd, &config) == ESP_OK) {
    httpd_uri_t uriStream = {
      .uri = "/stream",
      .method = HTTP_GET,
      .handler = streamHandler,
      .user_ctx = NULL
    };
    httpd_uri_t uriRoot = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = statusHandler,
      .user_ctx = NULL
    };
    httpd_uri_t uriStatus = {
      .uri = "/status",
      .method = HTTP_GET,
      .handler = jsonStatusHandler,
      .user_ctx = NULL
    };
    httpd_uri_t uriCapture = {
      .uri = "/capture",
      .method = HTTP_GET,
      .handler = captureHandler,
      .user_ctx = NULL
    };
    httpd_uri_t uriOptions = {
      .uri = "/*",
      .method = HTTP_OPTIONS,
      .handler = optionsHandler,
      .user_ctx = NULL
    };

    httpd_register_uri_handler(httpd, &uriStream);
    httpd_register_uri_handler(httpd, &uriRoot);
    httpd_register_uri_handler(httpd, &uriStatus);
    httpd_register_uri_handler(httpd, &uriCapture);
    httpd_register_uri_handler(httpd, &uriOptions);
    Serial.println("[HTTP] server started on port 80");
    Serial.printf("[STREAM] http://%s/stream\n", (staConnected ? WiFi.localIP().toString() : WiFi.softAPIP().toString()).c_str());
  }
}

void loop() {
  delay(100);    // CONN-1: yield to FreeRTOS efficiently

  unsigned long now = millis();  // NEW-7: capture once for consistency
  if (now - lastWifiCheck >= WIFI_CHECK_INTERVAL_MS) {
    lastWifiCheck = now;  // NEW-7: use captured value
    wl_status_t wl = WiFi.status();
    if (wl != WL_CONNECTED) {
      staConnected = false;
      if (WiFi.getMode() == WIFI_AP) {
        Serial.println("[WiFi] attempting STA rejoin from AP mode...");
        WiFi.softAPdisconnect(false);
        WiFi.mode(WIFI_STA);
      } else {
        Serial.println("[WiFi] reconnecting...");
        WiFi.disconnect(false);
      }
      WiFi.begin(STA_SSID, STA_PASSWORD);
    } else if (!staConnected) {
      staConnected = true;
      Serial.print("[WiFi] STA reconnected - IP: ");
      Serial.println(WiFi.localIP());
    }
  }
}
