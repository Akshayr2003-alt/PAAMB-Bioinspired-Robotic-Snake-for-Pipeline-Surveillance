"""
PAAMB Dashboard  v4.5
────────────────────────────────────────────────────────────────────────
HTTP-only, no WebSockets.

Architecture
  Browser (localhost:5000)
    ├── JS polls  GET http://MOTOR_IP/status      every 2 s
    ├── JS polls  GET http://SENSOR_IP/data        every 2 s
    ├── JS sends  GET http://MOTOR_IP/gait?name=…  on button press
    ├── Raw cam   <img src="/cam/raw">            Flask MJPEG proxy (pure passthrough)
    ├── ML cam    <img src="/cam/overlay">         Flask MJPEG proxy
    │               pulls frames from CAM_IP/stream
    │               runs FOMO TFLite inference (model.tflite)
    │               draws 12×12 grid + bounding boxes + confidence scores
    │               streams processed MJPEG back to browser
    └── JS calls  GET /api/config?cam=IP&motor=IP&sensor=IP
                    updates Flask-side IPs so both proxies follow
                    any IP the user types in the config bar

ML Overlay details (v4.5)
    • Loads model.tflite (FOMO / MobileNetV2 backbone, trained on GRAYSCALE)
    • Input  : [1, INPUT_H, INPUT_W, 1]  int8  — GRAYSCALE, 1 channel
    • Output : [1, GRID_H,  GRID_W,  num_classes]  — SOFTMAX (not sigmoid)
    • For each grid cell above CONFIDENCE_THRESH → draws:
        - Semi-transparent red fill on that grid cell
        - Red bounding box outline
        - Confidence score label (e.g. "0.87")
    • Green 12×12 grid drawn over entire frame
    • Info header: title + runtime / grid / threshold metadata
    • Status banner: green "NO DEFECTS DETECTED" or red "DEFECT DETECTED (N)"
    • Full-frame green border when clear

v4.5 fixes vs v4.4
    • Fixed _run_fomo() — grayscale (1-ch) input instead of RGB 3-ch
    • Fixed _run_fomo() — softmax output activation instead of sigmoid
    • Fixed scores_map extraction — class 1 slice directly (class 0 = background)
    • Layout: 3-column (Raw Feed | ML Overlay | Sensor+Motor) so both
      camera feeds are always visible simultaneously

Requirements:
    pip install flask requests opencv-python numpy
    pip install tensorflow          ← installs tflite runtime on Windows
    # OR:
    # pip install tflite-runtime    ← Linux/macOS only

    Place model.tflite in the same directory as this script.

Usage:
    1. Update MOTOR_IP / SENSOR_IP / CAM_IP below to match your network.
    2. python dashboard_app.py
    3. Open http://localhost:5000
    4. Tweak IPs in the browser config bar if needed without restarting.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template_string, request

app = Flask(__name__)

# ── Default device IPs — override with env vars when needed ─────────────
def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        print(f"[WARN] Invalid {name}={value!r}; using {default}")
        return default


def _is_valid_ipv4(ip: str) -> bool:
    """Validate IPv4 address format and value ranges."""
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


MOTOR_IP  = _env_str("ESP32_MOTOR_IP", "10.48.162.88")   # paamb_motor.ino     (GET /status, /gait …)
SENSOR_IP = _env_str("ESP32_SENSOR_IP", "10.48.162.42")   # paamb_sensor.ino    (GET /data, /baseline)
CAM_IP    = _env_str("ESP32_CAM_IP", "10.204.235.171") # paamb_cam.ino       (GET /stream, /capture)
# ───────────────────────────────────────────────────────────────────────

# ── FOMO model constants ───────────────────────────────────────────────
INPUT_W           = 96       # model input width  (pixels)
INPUT_H           = 96       # model input height (pixels)
GRID_W            = 12       # FOMO output grid columns  (INPUT_W / 8)
GRID_H            = 12       # FOMO output grid rows     (INPUT_H / 8)
CONFIDENCE_THRESH = _env_float("CONFIDENCE_THRESH", 0.50)     # minimum score to count as a detection


def _script_dir() -> str:
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.path.dirname(os.path.abspath(sys.argv[0]))


MODEL_PATH = os.environ.get("MODEL_PATH") or os.path.join(_script_dir(), "model.tflite")
# ───────────────────────────────────────────────────────────────────────


# ── Load TFLite interpreter once at startup ────────────────────────────
_interpreter    = None
_input_details  = None
_output_details = None
_input_quant    = None
_model_status   = "not loaded"


def _load_model() -> None:
    global _interpreter, _input_details, _output_details, _input_quant, _model_status

    if not os.path.exists(MODEL_PATH):
        _model_status = f"model.tflite not found at:\n  {MODEL_PATH}"
        print(f"[WARN] {_model_status}")
        print("[WARN] ML overlay will run in grid-only mode (no inference).")
        return

    Interpreter = None

    try:
        import tflite_runtime.interpreter as _tflite  # pyright: ignore[reportMissingImports]
        Interpreter = _tflite.Interpreter
        print("[INFO] Using tflite_runtime")
    except ImportError:
        pass

    if Interpreter is None:
        try:
            import tensorflow as _tf
            Interpreter = _tf.lite.Interpreter
            print("[INFO] Using tensorflow.lite")
        except ImportError:
            pass

    if Interpreter is None:
        _model_status = (
            "No TFLite runtime found.\n"
            "Run:  pip install tensorflow"
        )
        print(f"[ERROR] {_model_status}")
        return

    try:
        _interpreter = Interpreter(model_path=MODEL_PATH)
        _interpreter.allocate_tensors()
        _input_details  = _interpreter.get_input_details()
        _output_details = _interpreter.get_output_details()

        inp_dtype = _input_details[0]["dtype"]
        if inp_dtype in (np.int8, np.uint8):
            qp = _input_details[0].get("quantization", (1.0 / 128.0, 0))
            _input_quant = (float(qp[0]), int(qp[1]))
        else:
            _input_quant = None

        in_shape  = tuple(_input_details[0]["shape"])
        out_shape = tuple(_output_details[0]["shape"])
        _model_status = (
            f"loaded OK  in={in_shape}  dtype={inp_dtype.__name__}  out={out_shape}"
        )
        print(f"[INFO] model.tflite {_model_status}")

    except Exception:
        _model_status = "load failed — see server console"
        print("[ERROR] Failed to load model.tflite:")
        traceback.print_exc()
        _interpreter = None


_load_model()
# ───────────────────────────────────────────────────────────────────────


# ── /api/config — update server-side IPs at runtime ───────────────────
@app.route("/api/config")
def api_config():
    global CAM_IP, MOTOR_IP, SENSOR_IP
    errors = []
    
    if request.args.get("cam"):
        cam_candidate = request.args["cam"].strip()
        if _is_valid_ipv4(cam_candidate):
            CAM_IP = cam_candidate
        else:
            errors.append(f"Invalid CAM IP: {cam_candidate}")
    
    if request.args.get("motor"):
        motor_candidate = request.args["motor"].strip()
        if _is_valid_ipv4(motor_candidate):
            MOTOR_IP = motor_candidate
        else:
            errors.append(f"Invalid MOTOR IP: {motor_candidate}")
    
    if request.args.get("sensor"):
        sensor_candidate = request.args["sensor"].strip()
        if _is_valid_ipv4(sensor_candidate):
            SENSOR_IP = sensor_candidate
        else:
            errors.append(f"Invalid SENSOR IP: {sensor_candidate}")
    
    status_code = 400 if errors else 200
    return jsonify({
        "cam": CAM_IP,
        "motor": MOTOR_IP,
        "sensor": SENSOR_IP,
        "errors": errors
    }), status_code


# ── /api/model_status ──────────────────────────────────────────────────
@app.route("/api/model_status")
def api_model_status():
    return jsonify({
        "loaded": _interpreter is not None,
        "status": _model_status,
        "model_path": MODEL_PATH,
    })


# ── Camera frame buffer ────────────────────────────────────────────────
_frame_lock:   threading.Lock = threading.Lock()
_latest_frame: bytes | None   = None


def _pull_cam_frames() -> None:
    """Background daemon — keeps pulling MJPEG frames from the ESP32-CAM."""
    global _latest_frame
    while True:
        try:
            url  = f"http://{CAM_IP}/stream"
            resp = requests.get(url, stream=True, timeout=6)
            buf  = b""
            for chunk in resp.iter_content(chunk_size=8192):
                buf += chunk
                soi = buf.find(b"\xff\xd8")
                eoi = buf.find(b"\xff\xd9")
                if soi != -1 and eoi > soi:
                    with _frame_lock:
                        _latest_frame = bytes(buf[soi : eoi + 2])
                    buf = buf[eoi + 2 :]
                if len(buf) > 400_000:
                    buf = b""
        except Exception:
            time.sleep(2)


threading.Thread(target=_pull_cam_frames, daemon=True).start()


# ── Placeholder frame ──────────────────────────────────────────────────
def _no_signal_jpg(label: str = "No Camera Signal") -> bytes:
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.putText(img, label, (42, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (55, 55, 55), 2, cv2.LINE_AA)
    cv2.putText(img, f"Connecting to {CAM_IP} ...", (36, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)
    _, enc = cv2.imencode(".jpg", img)
    return enc.tobytes()


# ── Raw stream passthrough ─────────────────────────────────────────────
def _gen_raw_stream():
    while True:
        with _frame_lock:
            frame = _latest_frame
        jpg = frame if frame else _no_signal_jpg()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(1 / 15)


@app.route("/cam/raw")
def cam_raw():
    return Response(
        _gen_raw_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ── FOMO inference — v4.5 FIXED ────────────────────────────────────────
_fomo_error_printed = False


def _run_fomo(img_bgr: np.ndarray) -> list[dict]:
    """
    Runs FOMO TFLite on a BGR frame.
    v4.5 fixes:
      • Converts to GRAYSCALE (1-channel) — model trained on greyscale
      • Uses SOFTMAX (not sigmoid) — FOMO uses softmax output head
      • scores_map = output[..., 1]  (class 0 = background, class 1 = defect)
    Returns list of dicts: {row, col, score, x1, y1, x2, y2}
    """
    global _fomo_error_printed
    if _interpreter is None:
        return []

    h_disp, w_disp = img_bgr.shape[:2]

    try:
        # ── Resize and convert to GRAYSCALE (1-channel) ───────────────
        resized = cv2.resize(img_bgr, (INPUT_W, INPUT_H))
        gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)   # shape [96,96]

        # ── Quantise to INT8, reshape to [1, 96, 96, 1] ───────────────
        inp_scale, inp_zero = _input_details[0]["quantization"]
        if inp_scale == 0:
            inp_scale = 1.0 / 128.0

        tensor = (
            gray.astype(np.float32) / 255.0 / inp_scale + inp_zero
        ).clip(-128, 127).astype(np.int8).reshape(1, INPUT_H, INPUT_W, 1)

        _interpreter.set_tensor(_input_details[0]["index"], tensor)
        _interpreter.invoke()

        # ── Get output and dequantise ──────────────────────────────────
        output = _interpreter.get_tensor(_output_details[0]["index"])[0]  # [12,12,2]

        out_scale, out_zero = _output_details[0]["quantization"]
        if out_scale == 0:
            out_scale = 1.0 / 128.0
        output = (output.astype(np.float32) - out_zero) * out_scale

        # ── Softmax across class dimension (NOT sigmoid) ───────────────
        exp_g  = np.exp(output - output.max(axis=-1, keepdims=True))
        output = exp_g / exp_g.sum(axis=-1, keepdims=True)   # [12,12,2]

        # Class 0 = background, Class 1 = defect
        scores_map = output[..., 1]    # shape [12, 12]

        actual_gh, actual_gw = scores_map.shape
        cell_px_w = w_disp / actual_gw
        cell_px_h = h_disp / actual_gh

        detections = []
        rows, cols = np.where(scores_map >= CONFIDENCE_THRESH)
        for row, col in zip(rows, cols):
            score = float(scores_map[row, col])
            x1 = int(col * cell_px_w)
            y1 = int(row * cell_px_h)
            x2 = int((col + 1) * cell_px_w)
            y2 = int((row + 1) * cell_px_h)
            detections.append({
                "row": int(row), "col": int(col), "score": score,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })
        _fomo_error_printed = False
        return detections

    except Exception:
        if not _fomo_error_printed:
            print("[ERROR] Exception during FOMO inference:")
            traceback.print_exc()
            _fomo_error_printed = True
        return []


# ── ML overlay renderer ────────────────────────────────────────────────
def _apply_ml_overlay(jpg: bytes) -> bytes:
    """
    Applies the full FOMO ML overlay to a JPEG frame.
    Never raises — returns the original JPEG on any unhandled error.
    """
    try:
        arr = np.frombuffer(jpg, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return jpg

        h, w = img.shape[:2]
        display = img.copy()

        actual_gw = GRID_W
        actual_gh = GRID_H

        # ── 1. Draw 12×12 FOMO evaluation grid ───────────────────────
        cell_px_w = w / actual_gw
        cell_px_h = h / actual_gh
        for col in range(1, actual_gw):
            x = int(col * cell_px_w)
            cv2.line(display, (x, 0), (x, h), (0, 180, 0), 1)
        for row in range(1, actual_gh):
            y = int(row * cell_px_h)
            cv2.line(display, (0, y), (w, y), (0, 180, 0), 1)

        # ── 2. Info header overlay ────────────────────────────────────
        HDR_H = 70
        cv2.rectangle(display, (0, 0), (w, HDR_H), (0, 0, 0), -1)
        cv2.putText(display, "PIPE DEFECT DETECTOR",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(display, "runtime: tensorflow",
                    (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(display,
                    f"grid: {actual_gh}x{actual_gw}   "
                    f"cell: {INPUT_H // actual_gh}x{INPUT_W // actual_gw}",
                    (6, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(display, f"threshold: {CONFIDENCE_THRESH:.2f}",
                    (6, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

        # ── 3. Run inference (or show no-model notice) ────────────────
        if _interpreter is None:
            notice = _model_status.split("\n")[0][:50]
            cv2.putText(display, f"NO MODEL: {notice}",
                        (6, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 80, 255), 1, cv2.LINE_AA)
            detections = []
        else:
            detections = _run_fomo(img)

        # ── 4. Draw detections ────────────────────────────────────────
        for det in detections:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            score = det["score"]

            # Semi-transparent red cell fill
            overlay_cell = display.copy()
            cv2.rectangle(overlay_cell, (x1, y1), (x2, y2), (0, 0, 200), -1)
            cv2.addWeighted(overlay_cell, 0.35, display, 0.65, 0, display)

            # Red bounding box outline
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Confidence score label
            label      = f"{score:.2f}"
            font       = cv2.FONT_HERSHEY_SIMPLEX
            fscale     = 0.40
            fthick     = 1
            (lw, lh), _ = cv2.getTextSize(label, font, fscale, fthick)
            lx = max(x1, 0)
            ly = max(y1 - 4, lh + 4)
            cv2.rectangle(display, (lx, ly - lh - 3), (lx + lw + 4, ly + 2),
                          (0, 0, 200), -1)
            cv2.putText(display, label, (lx + 2, ly),
                        font, fscale, (255, 255, 255), fthick, cv2.LINE_AA)

        # ── 5. Status banner + border ─────────────────────────────────
        BNR_H   = 24
        BNR_TOP = h - BNR_H
        n_det   = len(detections)

        if n_det == 0:
            cv2.rectangle(display, (0, BNR_TOP), (w, h), (0, 160, 0), -1)
            cv2.putText(display, "NO DEFECTS DETECTED",
                        (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(display, (0, 0), (w - 1, h - 1), (0, 255, 0), 3)
        else:
            cv2.rectangle(display, (0, BNR_TOP), (w, h), (0, 0, 200), -1)
            cv2.putText(display, f"DEFECT DETECTED  ({n_det})",
                        (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (255, 255, 255), 1, cv2.LINE_AA)

        _, enc = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 72])
        return enc.tobytes()

    except Exception:
        traceback.print_exc()
        return jpg


def _gen_overlay_stream():
    while True:
        with _frame_lock:
            frame = _latest_frame
        jpg = _apply_ml_overlay(frame) if frame else _no_signal_jpg("Waiting for camera\u2026")
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(1 / 12)


@app.route("/cam/overlay")
def cam_overlay():
    return Response(
        _gen_overlay_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ── HTML template — v4.5 3-column layout ──────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PAAMB Control Dashboard</title>
  <style>
    :root {
      --bg:      #0d1117;
      --sf:      #161b22;
      --sf2:     #1c2128;
      --border:  #30363d;
      --accent:  #388bfd;
      --green:   #3fb950;
      --amber:   #d29922;
      --red:     #f85149;
      --text:    #e6edf3;
      --muted:   #8b949e;
      --r:       10px;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, 'Segoe UI', system-ui, sans-serif;
      min-height: 100vh;
      padding: 14px 16px 24px;
    }

    /* ── Header ── */
    .hdr {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 14px; padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .hdr h1 { font-size: 1.2rem; font-weight: 700; color: var(--accent); letter-spacing: .04em; }
    .hdr .sub { font-size: .75rem; color: var(--muted); margin-top: 2px; }
    .hdr-right { font-size: .68rem; color: var(--muted); text-align: right; line-height: 1.7; }

    /* ── Config bar ── */
    .cfg {
      display: flex; gap: 10px; flex-wrap: wrap;
      margin-bottom: 14px; padding: 10px 14px;
      background: var(--sf); border: 1px solid var(--border); border-radius: var(--r);
    }
    .cfg-item { display: flex; align-items: center; gap: 6px; flex: 1; min-width: 180px; }
    .cfg-item label {
      font-size: .68rem; font-weight: 600; color: var(--muted);
      text-transform: uppercase; letter-spacing: .07em; white-space: nowrap;
    }
    .cfg-item input {
      flex: 1; background: var(--bg); border: 1px solid var(--border);
      border-radius: 5px; color: var(--text); padding: 4px 8px;
      font-size: .8rem; font-family: monospace; outline: none; min-width: 0;
    }
    .cfg-item input:focus { border-color: var(--accent); }

    /* ── Status dot ── */
    .dot {
      width: 8px; height: 8px; border-radius: 50%;
      background: var(--muted); flex-shrink: 0; transition: background .3s;
    }
    .dot.ok   { background: var(--green); }
    .dot.err  { background: var(--red); }
    .dot.warn { background: var(--amber); animation: blink 1s infinite; }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

    /* ── 3-column main layout ── */
    .main-grid {
      display: grid;
      grid-template-columns: 1fr 1fr 340px;
      gap: 14px;
      align-items: start;
    }
    @media (max-width: 1100px) {
      .main-grid { grid-template-columns: 1fr 1fr; }
      .side-col  { grid-column: 1 / -1; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    }
    @media (max-width: 700px) {
      .main-grid { grid-template-columns: 1fr; }
      .side-col  { grid-column: 1; display: flex; flex-direction: column; }
    }

    /* ── Camera boxes ── */
    .cam-box {
      background: var(--sf); border: 1px solid var(--border);
      border-radius: var(--r); overflow: hidden;
    }
    .cam-hdr {
      display: flex; align-items: center; justify-content: space-between;
      padding: 7px 11px; font-size: .65rem; font-weight: 600;
      text-transform: uppercase; letter-spacing: .07em;
      color: var(--muted); border-bottom: 1px solid var(--border);
    }
    .cam-box img {
      display: block; width: 100%; height: auto; min-height: 180px;
      background: #000; object-fit: contain;
    }

    /* ── Badges ── */
    .badge { display: inline-block; padding: 1px 7px; border-radius: 4px; font-size: .62rem; font-weight: 700; }
    .b-ok   { background: #0d2818; color: var(--green);  border: 1px solid #1a4a2a; }
    .b-warn { background: #2b1f00; color: var(--amber);  border: 1px solid #4a3500; }
    .b-crit { background: #2b0a0a; color: var(--red);    border: 1px solid #4a1a1a; }
    .b-info { background: #0d1f3c; color: var(--accent); border: 1px solid #1a3060; }
    .b-mute { background: var(--sf2); color: var(--muted); border: 1px solid var(--border); }

    /* ── Cards ── */
    .card { background: var(--sf); border: 1px solid var(--border); border-radius: var(--r); padding: 13px 15px; }
    .ctitle { font-size: .65rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin-bottom: 11px; }

    /* ── Sensor ── */
    .sg { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
    .sc { background: var(--sf2); border: 1px solid var(--border); border-radius: 7px; padding: 9px 11px; }
    .sc .lbl { font-size: .63rem; color: var(--muted); text-transform: uppercase; letter-spacing: .07em; margin-bottom: 2px; }
    .sc .val { font-size: 1.3rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .sc .unit { font-size: .65rem; color: var(--muted); font-weight: 400; margin-left: 2px; }
    .sc .sub { font-size: .62rem; color: var(--muted); margin-top: 3px; }

    .gas-ok   { color: var(--green); }
    .gas-warn { color: var(--amber); }
    .gas-crit { color: var(--red);   }

    .warmup-bar {
      display: flex; align-items: center; gap: 8px;
      padding: 7px 11px; background: #1c1400;
      border: 1px solid #4a3500; border-radius: 7px;
      margin-bottom: 10px; font-size: .73rem; color: var(--amber);
    }
    .bmp-warn {
      display: none; align-items: center; gap: 8px;
      padding: 6px 11px; background: #2b0a0a;
      border: 1px solid #4a1a1a; border-radius: 7px;
      margin-bottom: 10px; font-size: .72rem; color: var(--red);
    }

    /* ── Motor ── */
    .state-row { display: flex; align-items: center; gap: 7px; margin-bottom: 12px; }
    .state-lbl { font-size: .78rem; font-weight: 600; }

    .mg { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 7px; margin-bottom: 8px; }

    .mbtn {
      display: flex; flex-direction: column; align-items: center;
      padding: 11px 5px; background: var(--sf2);
      border: 1px solid var(--border); border-radius: 8px;
      color: var(--text); font-size: .75rem; font-weight: 600;
      cursor: pointer; transition: all .15s; user-select: none;
    }
    .mbtn:hover  { background: #1c2333; border-color: var(--accent); }
    .mbtn:active { transform: scale(.97); }
    .mbtn.active { background: #0d1f3c; border-color: var(--accent); color: var(--accent); }
    .mbtn .ico   { font-size: 1.1rem; margin-bottom: 3px; }
    .mbtn .sub   { font-size: .58rem; color: var(--muted); margin-top: 2px; font-weight: 400; }
    .mbtn.active .sub { color: #5b9cf6; }

    .ctrl2 { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-bottom: 7px; }

    .cbtn {
      display: flex; flex-direction: column; align-items: center;
      padding: 11px 8px; border-radius: 8px;
      font-size: .78rem; font-weight: 700; cursor: pointer;
      transition: all .15s; user-select: none; border: 1px solid;
    }
    .cbtn:active { transform: scale(.97); }
    .cbtn .sub { font-size: .58rem; margin-top: 3px; font-weight: 400; opacity: .75; }

    .stop-btn  { background: var(--sf2); border-color: #4a2020; color: var(--red); }
    .stop-btn:hover { background: #2b0a0a; border-color: var(--red); }
    .stop-btn.active { background: #2b0a0a; border-color: var(--red); }

    .estop-btn { background: var(--red); border-color: #ff6b6b; color: #fff; font-weight: 800; }
    .estop-btn:hover { background: #c0392b; }

    .reset-btn { background: var(--sf2); border-color: var(--border); color: var(--muted); }
    .reset-btn:hover { background: #1c2333; color: var(--text); border-color: var(--muted); }
    .reset-full { width: 100%; }

    .base-btn {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 4px 10px; font-size: .68rem;
      background: var(--sf2); border: 1px solid var(--border);
      border-radius: 5px; color: var(--accent); cursor: pointer; transition: background .15s;
    }
    .base-btn:hover { background: #1c2a40; }

    /* ── Servo angles ── */
    .angles { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 9px; }
    .apip {
      flex: 1; min-width: 30px; text-align: center;
      background: var(--sf2); border: 1px solid var(--border);
      border-radius: 4px; padding: 4px 2px;
      font-size: .63rem; font-variant-numeric: tabular-nums; color: var(--text);
    }
    .apip .jlbl { color: var(--muted); font-size: .52rem; display: block; margin-bottom: 1px; }

    /* ── Log ── */
    .log-wrap { margin-top: 14px; }
    .log-top  { display: flex; align-items: center; justify-content: space-between; margin-bottom: 7px; }
    #log {
      font-family: 'Courier New', monospace; font-size: .71rem;
      background: var(--bg); border: 1px solid var(--border);
      border-radius: 6px; padding: 7px 10px;
      height: 95px; overflow-y: auto; line-height: 1.75;
    }
    .lc-ok   { color: var(--green); }
    .lc-err  { color: var(--red);   }
    .lc-info { color: var(--muted); }
    .lc-cmd  { color: var(--accent); }
    .lc-warn { color: var(--amber); }
    .clear-btn { font-size: .64rem; background: none; border: none; color: var(--muted); cursor: pointer; }
    .clear-btn:hover { color: var(--text); }

    /* ── Side column stacking ── */
    .side-col { display: flex; flex-direction: column; gap: 14px; }
  </style>
</head>
<body>

<!-- Header -->
<div class="hdr">
  <div>
    <h1>PAAMB Control Dashboard</h1>
    <div class="sub">Pipeline-Inspection Snake Robot · HTTP / MJPEG</div>
  </div>
  <div class="hdr-right">
    v4.5 · HTTP-only<br>
    <span id="poll-clock">—</span>
  </div>
</div>

<!-- IP config bar -->
<div class="cfg">
  <div class="cfg-item">
    <label>Motor</label>
    <span class="dot warn" id="dot-motor"></span>
    <input id="ip-motor" type="text" value="{{ motor_ip }}" spellcheck="false">
  </div>
  <div class="cfg-item">
    <label>Sensor</label>
    <span class="dot warn" id="dot-sensor"></span>
    <input id="ip-sensor" type="text" value="{{ sensor_ip }}" spellcheck="false">
  </div>
  <div class="cfg-item">
    <label>Camera</label>
    <span class="dot warn" id="dot-cam"></span>
    <input id="ip-cam" type="text" value="{{ cam_ip }}" spellcheck="false">
  </div>
</div>

<!-- ── 3-column layout: Raw | ML Overlay | Sensor+Motor ── -->
<div class="main-grid">

  <!-- Column 1: Raw Feed -->
  <div class="cam-box">
    <div class="cam-hdr">
      <span>Raw Feed</span>
      <span class="badge b-info">MJPEG</span>
    </div>
    <img id="cam-raw" src="/cam/raw" alt="Raw feed"
         title="Direct MJPEG from ESP32-CAM (Flask proxy)">
  </div>

  <!-- Column 2: ML Overlay -->
  <div class="cam-box">
    <div class="cam-hdr">
      <span>ML Overlay</span>
      <span class="badge b-ok" id="ml-badge">FOMO · TFLite</span>
    </div>
    <img id="cam-ml" src="/cam/overlay" alt="ML overlay feed">
  </div>

  <!-- Column 3: Sensor + Motor -->
  <div class="side-col">

    <!-- Sensor card -->
    <div class="card">
      <div class="ctitle">Sensor Telemetry · <span id="sensor-ts">—</span></div>

      <div id="warmup-bar" class="warmup-bar" style="display:none">
        ⏳ MQ135 warming up — <span id="warmup-rem">?</span>s remaining
      </div>

      <div id="bmp-warn" class="bmp-warn">
        ⚠ BMP280 not detected — pressure/temperature unavailable
      </div>

      <div class="sg">
        <div class="sc">
          <div class="lbl">Gas (filtered)</div>
          <div class="val gas-ok" id="s-gas">—</div>
          <div class="sub" id="s-gas-sub">raw: — | <span id="s-gas-badge">—</span></div>
        </div>
        <div class="sc">
          <div class="lbl">Temperature</div>
          <div class="val" id="s-temp" style="color:var(--accent)">—<span class="unit">°C</span></div>
          <div class="sub" id="s-uptime">uptime —</div>
        </div>
        <div class="sc">
          <div class="lbl">Pressure</div>
          <div class="val" id="s-pres" style="color:var(--text)">—<span class="unit">hPa</span></div>
          <div class="sub" id="s-base">baseline: —</div>
        </div>
        <div class="sc">
          <div class="lbl">Pressure Drop</div>
          <div class="val" id="s-drop" style="color:var(--green)">—<span class="unit">hPa</span></div>
          <div class="sub">from entry baseline</div>
        </div>
      </div>

      <button class="base-btn" onclick="sendBaseline()">↻ Recapture Baseline</button>
    </div>

    <!-- Motor card -->
    <div class="card">
      <div class="ctitle">Motor Control · <span id="motor-ts">—</span></div>

      <div class="state-row">
        <span class="dot warn" id="motor-dot"></span>
        <span class="state-lbl" id="motor-state">Connecting…</span>
        <span class="badge b-info" id="motor-badge">—</span>
      </div>

      <div class="mg">
        <button class="mbtn" id="btn-forward" onclick="sendGait('forward')">
          <span class="ico">🐍</span>Snake Gait
          <span class="sub">forward</span>
        </button>
        <button class="mbtn" id="btn-sidewinding" onclick="sendGait('sidewinding')">
          <span class="ico">〰</span>Serpentine
          <span class="sub">sidewinding</span>
        </button>
        <button class="mbtn" id="btn-concertina" onclick="sendGait('concertina')">
          <span class="ico">↕</span>Rectilinear
          <span class="sub">concertina</span>
        </button>
      </div>

      <div class="ctrl2">
        <button class="cbtn stop-btn" id="btn-stop" onclick="sendGait('stop')">
          ■ STOP
          <span class="sub">all joints neutral</span>
        </button>
        <button class="cbtn estop-btn" onclick="sendAlert()">
          ⚡ E-STOP
          <span class="sub">emergency halt</span>
        </button>
      </div>

      <button class="cbtn reset-btn reset-full" onclick="sendReset()">
        ↺ Reset Fault / Alert
      </button>

      <div class="angles" id="angles-row"></div>
    </div>

  </div><!-- end side-col -->
</div><!-- end main-grid -->

<!-- Log -->
<div class="log-wrap card">
  <div class="log-top">
    <span class="ctitle" style="margin-bottom:0">Activity Log</span>
    <button class="clear-btn" onclick="clearLog()">clear</button>
  </div>
  <div id="log"></div>
</div>

<script>
// ── Helpers ──────────────────────────────────────────────────────────
function ts() { return new Date().toTimeString().slice(0, 8); }

function log(msg, cls = "lc-info") {
  const d  = document.getElementById("log");
  const el = document.createElement("div");
  el.className = cls;
  el.textContent = "[" + ts() + "]  " + msg;
  d.appendChild(el);
  d.scrollTop = d.scrollHeight;
  while (d.children.length > 100) d.removeChild(d.firstChild);
}
function clearLog() { document.getElementById("log").innerHTML = ""; }

// ── State ─────────────────────────────────────────────────────────────
let activeGait      = "stop";
let motorReachable  = false;
let sensorReachable = false;
let lastMotorPoll   = 0;
let lastSensorPoll  = 0;

// ── Poll-clock overlay ────────────────────────────────────────────────
setInterval(() => {
  const now  = Date.now();
  const mAge = motorReachable  ? Math.round((now - lastMotorPoll)  / 1000) + "s" : "\u2014";
  const sAge = sensorReachable ? Math.round((now - lastSensorPoll) / 1000) + "s" : "\u2014";
  document.getElementById("poll-clock").textContent =
    "Motor " + mAge + " \u00b7 Sensor " + sAge;
}, 500);

// ── Camera streams ────────────────────────────────────────────────────
function initCamStreams() {
  const rawImg = document.getElementById("cam-raw");
  const mlImg  = document.getElementById("cam-ml");

  rawImg.onload  = () => { document.getElementById("dot-cam").className = "dot ok"; };
  rawImg.onerror = () => {
    document.getElementById("dot-cam").className = "dot err";
    setTimeout(() => { rawImg.src = "/cam/raw?" + Date.now(); }, 4000);
  };
  mlImg.onerror = () => {
    setTimeout(() => { mlImg.src = "/cam/overlay?" + Date.now(); }, 4000);
  };
}

// ── Model status ──────────────────────────────────────────────────────
async function pollModelStatus() {
  try {
    const r = await fetch("/api/model_status", { signal: AbortSignal.timeout(2000) });
    const d = await r.json();
    const badge = document.getElementById("ml-badge");
    if (d.loaded) {
      badge.className   = "badge b-ok";
      badge.textContent = "FOMO \u00b7 TFLite \u2713";
      badge.title       = d.status;
    } else {
      badge.className   = "badge b-crit";
      badge.textContent = "NO MODEL";
      badge.title       = d.status + "\nPath: " + d.model_path;
      log("ML model not loaded: " + d.status, "lc-warn");
    }
  } catch { /* non-critical */ }
}

// ── Server-side IP sync ───────────────────────────────────────────────
async function syncServerIPs() {
  const cam    = document.getElementById("ip-cam").value.trim();
  const motor  = document.getElementById("ip-motor").value.trim();
  const sensor = document.getElementById("ip-sensor").value.trim();
  try {
    await fetch(`/api/config?cam=${encodeURIComponent(cam)}&motor=${encodeURIComponent(motor)}&sensor=${encodeURIComponent(sensor)}`,
                { signal: AbortSignal.timeout(3000) });
  } catch { /* best-effort */ }
}

// ── Motor poll ────────────────────────────────────────────────────────
async function pollMotor() {
  const ip = document.getElementById("ip-motor").value.trim();
  try {
    const r = await fetch("http://" + ip + "/status",
                          { signal: AbortSignal.timeout(3000) });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    applyMotorData(d);
    document.getElementById("dot-motor").className = "dot ok";
    motorReachable = true;
    lastMotorPoll  = Date.now();
    document.getElementById("motor-ts").textContent = ts();
  } catch {
    document.getElementById("dot-motor").className = "dot err";
    document.getElementById("motor-state").textContent = "Unreachable";
    document.getElementById("motor-badge").className = "badge b-crit";
    document.getElementById("motor-badge").textContent = "OFFLINE";
    motorReachable = false;
  }
}

function stateClass(state) {
  if (state === "MOVING") return "b-ok";
  if (state === "E_STOP" || state === "FAULT") return "b-crit";
  if (state === "ALERT") return "b-warn";
  return "b-info";
}

function applyMotorData(d) {
  document.getElementById("motor-state").textContent =
    d.state + (d.gait && d.gait !== "stop" ? " \u00b7 " + d.gait : "");
  const badge = document.getElementById("motor-badge");
  badge.className = "badge " + stateClass(d.state);
  badge.textContent = d.state;

  const dot = document.getElementById("motor-dot");
  dot.className = "dot " +
    (d.state === "MOVING" ? "ok"  :
     d.state === "E_STOP" || d.state === "FAULT" ? "err" :
     d.state === "ALERT"  ? "warn" : "");

  activeGait = d.gait || "stop";
  ["forward", "sidewinding", "concertina"].forEach(g => {
    document.getElementById("btn-" + g)
            .classList.toggle("active", g === activeGait);
  });
  document.getElementById("btn-stop")
          .classList.toggle("active", activeGait === "stop");

  if (Array.isArray(d.current_angles)) {
    document.getElementById("angles-row").innerHTML =
      d.current_angles.map((a, i) =>
        "<div class='apip'><span class='jlbl'>J" + (i + 1) + "</span>" +
        Math.round(a) + "\u00b0</div>"
      ).join("");
  }
}

// ── Sensor poll ───────────────────────────────────────────────────────
async function pollSensor() {
  const ip = document.getElementById("ip-sensor").value.trim();
  try {
    const r = await fetch("http://" + ip + "/data",
                          { signal: AbortSignal.timeout(3000) });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    applySensorData(d);
    document.getElementById("dot-sensor").className = "dot ok";
    sensorReachable = true;
    lastSensorPoll  = Date.now();
    document.getElementById("sensor-ts").textContent = ts();
  } catch {
    document.getElementById("dot-sensor").className = "dot err";
    document.getElementById("s-gas").textContent = "\u2014";
    sensorReachable = false;
  }
}

function applySensorData(d) {
  document.getElementById("bmp-warn").style.display =
    d.bmp_ok === false ? "flex" : "none";

  const gasEl = document.getElementById("s-gas");
  gasEl.className = "val " +
    (d.gas_critical ? "gas-crit" : d.gas_warning ? "gas-warn" : "gas-ok");
  gasEl.textContent = d.gas_filtered;

  document.getElementById("s-gas-sub").innerHTML =
    "raw: " + d.gas_raw + " | " +
    (d.gas_critical
      ? "<span class='badge b-crit'>CRITICAL</span>"
      : d.gas_warning
        ? "<span class='badge b-warn'>WARNING</span>"
        : d.warming_up
          ? "<span class='badge b-info'>WARMING</span>"
          : "<span class='badge b-ok'>NORMAL</span>");

  const wb = document.getElementById("warmup-bar");
  if (d.warming_up) {
    wb.style.display = "flex";
    document.getElementById("warmup-rem").textContent = d.warmup_remain_s || "\u2014";
  } else {
    wb.style.display = "none";
  }

  document.getElementById("s-temp").innerHTML =
    d.temperature + "<span class='unit'>\u00b0C</span>";
  document.getElementById("s-pres").innerHTML =
    d.pressure + "<span class='unit'>hPa</span>";
  document.getElementById("s-base").textContent =
    "baseline: " + d.p_baseline + " hPa";

  const drop   = parseFloat(d.p_drop);
  const dropEl = document.getElementById("s-drop");
  dropEl.innerHTML = drop.toFixed(3) + "<span class='unit'>hPa</span>";
  dropEl.style.color =
    drop > 5 ? "var(--red)" : drop > 1 ? "var(--amber)" : "var(--green)";

  const m = Math.floor(d.uptime_s / 60);
  const s = d.uptime_s % 60;
  document.getElementById("s-uptime").textContent =
    "uptime " + m + "m " + s + "s";
}

// ── Motor commands ────────────────────────────────────────────────────
async function motorCmd(path) {
  const ip = document.getElementById("ip-motor").value.trim();
  try {
    const r = await fetch("http://" + ip + path,
                          { signal: AbortSignal.timeout(3000) });
    const d = await r.json();
    applyMotorData(d);
    log("\u2192 " + path + "  state=" + d.state + "  gait=" + d.gait, "lc-cmd");
  } catch (e) {
    log("ERROR " + path + ": " + e.message, "lc-err");
  }
}

function sendGait(name) { motorCmd("/gait?name=" + name); }
function sendAlert()    { log("E-STOP engaged", "lc-warn"); motorCmd("/alert"); }
function sendReset()    { motorCmd("/reset"); }

async function sendBaseline() {
  const ip = document.getElementById("ip-sensor").value.trim();
  try {
    const r = await fetch("http://" + ip + "/baseline",
                          { signal: AbortSignal.timeout(3000) });
    const d = await r.json();
    log("Baseline recaptured: " + d.p_baseline + " hPa", "lc-ok");
  } catch (e) {
    log("Baseline error: " + e.message, "lc-err");
  }
}

// ── IP change listeners ───────────────────────────────────────────────
document.getElementById("ip-cam").addEventListener("change", () => {
  syncServerIPs();
  const t = Date.now();
  document.getElementById("cam-raw").src = "/cam/raw?" + t;
  document.getElementById("cam-ml").src  = "/cam/overlay?" + t;
  log("Camera IP updated \u2014 reloading raw + ML streams", "lc-info");
});
document.getElementById("ip-motor").addEventListener("change", () => {
  syncServerIPs();
  log("Motor IP updated", "lc-info");
  pollMotor();
});
document.getElementById("ip-sensor").addEventListener("change", () => {
  syncServerIPs();
  log("Sensor IP updated", "lc-info");
  pollSensor();
});

// ── Boot ──────────────────────────────────────────────────────────────
log("PAAMB Dashboard v4.5 \u2014 grayscale FOMO + softmax fix", "lc-info");
log("Motor: {{ motor_ip }}  Sensor: {{ sensor_ip }}  Camera: {{ cam_ip }}", "lc-info");

initCamStreams();
pollModelStatus();
pollMotor();
pollSensor();
syncServerIPs();
setInterval(pollMotor,  2000);
setInterval(pollSensor, 2000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        HTML,
        motor_ip=MOTOR_IP,
        sensor_ip=SENSOR_IP,
        cam_ip=CAM_IP,
    )


if __name__ == "__main__":
    print("=" * 58)
    print("  PAAMB Dashboard v4.5")
    print(f"  Motor  : http://{MOTOR_IP}/status")
    print(f"  Sensor : http://{SENSOR_IP}/data")
    print(f"  Camera : http://{CAM_IP}/stream")
    print(f"  Model  : {MODEL_PATH}")
    print(f"  Model  : {_model_status}")
    print("  Open   : http://localhost:5000")
    print("  [INFO] Binding to localhost only (not exposed to LAN)")
    print("=" * 58)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
