/*
 * esp32_cam_stream_reference.ino  –  PAAMB Camera Node  v2.1
 * ────────────────────────────────────────────────────────────
 * Hardware : AI-Thinker ESP32-CAM (OV2640 sensor)
 * Protocol : HTTP MJPEG stream (no WebSockets)
 *
 * CRITICAL FIX for "JPEG format is not supported" error:
 *   This firmware uses PIXFORMAT_RGB565 + frame2jpg conversion
 *   instead of native JPEG. PSRAM is used for frame buffering.
 *   This approach works on sensors that don't support native JPEG.
 *
 * Endpoints:
 *   /stream       – MJPEG stream (multipart/x-mixed-replace)
 *   /              – HTML status page
 *
 * Wiring (AI-Thinker ESP32-CAM pins):
 *   Camera module solderd to ESP32-CAM board (all pre-wired)
 *
 * Required library:
 *   - esp32-camera (by Espressif; install via Arduino IDE)
 *   - esp_http_server (built-in to ESP32 core)
 *
 * PSRAM setup:
 *   - Must enable "PSRAM" in Arduino IDE Tools menu
 *   - fb_location=CAMERA_FB_IN_PSRAM stores raw frame in PSRAM
 *   - fb_count=1 uses one buffer (sufficient for streaming)
 *
 * Frame size tuning:
 *   If you see "cam_hal: EV-EOF-OVF" (PSRAM buffer overflow):
 *   1. Reduce frame size: FRAMESIZE_QVGA → FRAMESIZE_QQVGA
 *   2. Reduce quality: JPEG quality 75 → 60
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include "../secrets.h"

// ──────────────────────────────────────────────────────────────────────────────
//  CONFIGURATION
// ──────────────────────────────────────────────────────────────────────────────
const char* SSID     = WIFI_SSID;
const char* PASSWORD = WIFI_PASSWORD;

// MJPEG quality (1-100; higher = better quality, larger frames)
#define JPEG_QUALITY 75

// Frame size options:
//   FRAMESIZE_QQVGA   160x120   (smallest, safest for PSRAM overflow)
//   FRAMESIZE_QVGA    320x240   (default, good balance)
//   FRAMESIZE_VGA     640x480   (larger, needs stable PSRAM)
#define FRAME_SIZE FRAMESIZE_QVGA

// ──────────────────────────────────────────────────────────────────────────────
//  AI-Thinker ESP32-CAM Pinout (OV2640 camera)
// ──────────────────────────────────────────────────────────────────────────────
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

// ──────────────────────────────────────────────────────────────────────────────
//  Global state
// ──────────────────────────────────────────────────────────────────────────────
httpd_handle_t stream_httpd = NULL;
unsigned long frameCount = 0;
unsigned long lastFpsMs = 0;

// ──────────────────────────────────────────────────────────────────────────────
//  HTTP handlers
// ──────────────────────────────────────────────────────────────────────────────

static esp_err_t stream_handler(httpd_req_t *req) {
  esp_err_t res = ESP_OK;
  size_t _jpg_buf_len = 0;
  uint8_t *_jpg_buf = NULL;
  char part_buf[128];
  static int64_t last_frame = 0;
  int64_t fr_start = esp_timer_get_time();

  res = httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  if (res != ESP_OK) {
    return res;
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Camera capture failed");
      res = ESP_FAIL;
    } else {
      // Convert RGB565 frame to JPEG
      if (fb->format != PIXFORMAT_JPEG) {
        bool jpeg_converted = frame2jpg(fb, JPEG_QUALITY, &_jpg_buf, &_jpg_buf_len);
        esp_camera_fb_return(fb);
        fb = NULL;
        if (!jpeg_converted) {
          Serial.println("JPEG compression failed");
          res = ESP_FAIL;
        }
      } else {
        _jpg_buf_len = fb->len;
        _jpg_buf = fb->buf;
      }
    }

    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf),
        "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
        _jpg_buf_len);
      res = httpd_resp_send_chunk(req, "--frame\r\n", 8);
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, (const char *)part_buf, hlen);
      }
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
      }
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, "\r\n", 2);
      }
      if (fb) {
        esp_camera_fb_return(fb);
        fb = NULL;
        _jpg_buf = NULL;
      } else if (_jpg_buf) {
        free(_jpg_buf);
        _jpg_buf = NULL;
      }
    }

    if (res != ESP_OK) {
      break;
    }

    // FPS counter
    frameCount++;
    unsigned long nowMs = millis();
    if (nowMs - lastFpsMs >= 1000) {
      Serial.printf("[CAM] FPS: %lu\n", frameCount);
      frameCount = 0;
      lastFpsMs = nowMs;
    }

    last_frame = fr_start;
  }

  return res;
}

static esp_err_t status_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  const char *html = "<!DOCTYPE html><html><head>"
    "<meta charset='UTF-8'>"
    "<title>PAAMB Camera</title>"
    "<style>"
    "body{background:#0a0e16;color:#e0e8f0;font-family:monospace;padding:20px}"
    "h2{color:#42d3ff}"
    ".card{background:#111827;border:1px solid #1e3a5f;padding:16px;margin:10px 0;border-radius:8px}"
    ".val{font-size:18px;font-weight:bold;color:#42d3ff}"
    "</style></head><body>"
    "<h2>PAAMB Camera Node</h2>"
    "<div class='card'>"
    "<p>Stream URL: <a href='/stream' target='_blank'>http://" + WiFi.localIP().toString() + "/stream</a></p>"
    "<p>Status: <span class='val'>OK</span></p>"
    "<p>Format: RGB565 → JPEG (via frame2jpg)</p>"
    "<p>Resolution: " + String(FRAME_SIZE == FRAMESIZE_QQVGA ? "160x120" :
                                FRAME_SIZE == FRAMESIZE_QVGA ? "320x240" : "640x480") + "</p>"
    "</div></body></html>";

  return httpd_resp_send(req, html, strlen(html));
}

// ──────────────────────────────────────────────────────────────────────────────
//  setup()
// ──────────────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n=== PAAMB Camera Node v2.1 ===");

  // ── Camera config ──────────────────────────────────────────────────────────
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
  config.pin_sda = SIOD_GPIO_NUM;
  config.pin_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;     // ← KEY: NOT JPEG (sensor doesn't support it)
  config.frame_size = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count = 1;                        // Single buffer
  config.fb_location = CAMERA_FB_IN_PSRAM;   // ← Store frame in PSRAM
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  // Attempt camera init
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("E (camera init failed): 0x%x\n", err);
    Serial.println("[CAM] FAILED — halting");
    while (true) { delay(1000); }
  }

  Serial.println("[CAM] init OK — RGB565 + PSRAM");

  // ── WiFi ───────────────────────────────────────────────────────────────────
  WiFi.begin(SSID, PASSWORD);
  Serial.print("[WiFi] connecting");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[WiFi] connected — IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\n[WiFi] FAILED — will halt");
    while (true) { delay(1000); }
  }

  // ── Start HTTP server ──────────────────────────────────────────────────────
  httpd_config_t config_httpd = HTTPD_DEFAULT_CONFIG();
  config_httpd.server_port = 80;
  config_httpd.max_open_sockets = 1;

  if (httpd_start(&stream_httpd, &config_httpd) == ESP_OK) {
    httpd_uri_t uri_stream = {
      .uri = "/stream",
      .method = HTTP_GET,
      .handler = stream_handler,
      .user_ctx = NULL
    };
    httpd_uri_t uri_status = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = status_handler,
      .user_ctx = NULL
    };
    httpd_register_uri_handler(stream_httpd, &uri_stream);
    httpd_register_uri_handler(stream_httpd, &uri_status);
    Serial.println("[HTTP] server started on port 80");
    Serial.printf("[STREAM] http://%s/stream\n", WiFi.localIP().toString().c_str());
  }

  lastFpsMs = millis();
}

// ──────────────────────────────────────────────────────────────────────────────
//  loop()
// ──────────────────────────────────────────────────────────────────────────────
void loop() {
  delay(10000);  // Keep alive; HTTP server handles requests in background
}
