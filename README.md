# PAAMB: Pipeline Inspection Snake Robot with Defect Detection

**Pipeline-Aware Automated Modular Bot** — A biologically-inspired snake robot for subsurface pipeline inspection with real-time edge-based defect detection using TensorFlow Lite FOMO.

---

## 🤖 Project Overview

PAAMB is a pipeline inspection robot featuring:
- **7-joint servo-driven snake locomotion** with three distinct gaits (Snake, Serpentine, Rectilinear)
- **Real-time defect detection** using Edge Impulse FOMO (Faster Objects, More Objects) on TensorFlow Lite
- **HTTP-based control dashboard** for live monitoring and gait selection
- **Multi-sensor telemetry** (gas, pressure, temperature) from onboard ESP32 nodes
- **Hardware modular design** with 3D-printed joints and CAD models

---

## 📸 Project Gallery

### Hardware Assembly

| Component | Image |
|-----------|-------|
| **Robot Assembly Overview** | ![Robot Assembly](media/01-robot-assembly.jpeg) |
| **Servo Motor Layout** | ![Servo Assembly](media/06-servo-assembly-detail.jpeg) |
| **Electronics & Wiring** | ![Electronics](media/07-electronics-wiring.jpeg) |
| **Horizontal Servo Array** | ![Servo Array](media/04-servo-assembly-horizontal.jpeg) |
| **Robot Chassis Build** | ![Chassis](media/22-robot-chassis-assembly.jpeg) |
| **Joint Detail** | ![Joint](media/23-robot-joint-detail.jpeg) |
| **Motor Components** | ![Motors](media/24-motor-components.jpeg) |
| **Final Assembly** | ![Final](media/28-final-assembly.jpeg) |

### Structural Design & Analysis

| Analysis | Image |
|----------|-------|
| **FEA Stress Analysis** | ![FEA](media/05-structural-fea-analysis.jpeg) |
| **Structural Component** | ![Structure](media/26-structural-component.jpeg) |
| **Assembly Progress** | ![Progress](media/27-assembly-progress.jpeg) |

### Robot Testing & Deployment

| Environment | Image |
|-------------|-------|
| **Lab Setup Complete** | ![Lab Setup](media/25-lab-setup-complete.jpeg) |
| **Robot in Lab** | ![Lab](media/20-robot-in-lab.jpeg) |
| **Robot Assembled** | ![Assembled](media/09-robot-assembled.jpeg) |
| **With Servos Mounted** | ![With Servos](media/15-robot-with-servos.jpeg) |
| **Setup & Testing** | ![Testing](media/13-robot-setup-testing.jpeg) |
| **Testing Environment** | ![Environment](media/17-robot-testing-environment.jpeg) |

### Motion Control Demonstrations

**Video demonstrations of all three gaits:**

| Gait Type | Video | Description |
|-----------|-------|-------------|
| **Snake Gait** | [Watch](media/01-robot-demo.mp4) | Forward undulation motion |
| **Serpentine Motion** | [Watch](media/04-serpentine-motion.mp4) | Lateral S-curve locomotion |
| **Rectilinear Gait** | [Watch](media/05-rectilinear-gait.mp4) | Concertina-style movement |

**Additional motion demos:**
- [Obstacle Navigation](media/06-obstacle-navigation.mp4)
- [Smooth Traverse](media/07-smooth-traverse.mp4)
- [Motion Control](media/08-motion-control.mp4)
- [Forward Movement](media/11-forward-movement.mp4)
- [Turn Sequence](media/12-turn-sequence.mp4)

### Dashboard Interface

The **PAAMB Control Dashboard** provides real-time monitoring and control:

| View | Screenshot |
|------|-----------|
| **No Defects Detected** | ![No Defects](media/02-dashboard-no-defects.jpeg) |
| **Defect Detection Active** | ![Defect Found](media/03-dashboard-defect-detected.jpeg) |
| **Edge/Defect Overlay** | ![Edge Detection](media/08-dashboard-edge-defect.jpeg) |
| **Mobile Control UI** | ![Mobile](media/11-dashboard-mobile-control.jpeg) |
| **Active Control Mode** | ![Control](media/16-dashboard-active-control.jpeg) |
| **Full Dashboard Interface** | ![Full](media/21-dashboard-full-interface.jpeg) |
| **Sensor Data Display** | ![Sensors](media/14-dashboard-sensor-data.jpeg) |
| **Telemetry Readout** | ![Telemetry](media/18-sensor-telemetry-display.jpeg) |
| **Motor Control Panel** | ![Motors](media/19-motor-control-interface.jpeg) |

**Video demonstration:**
- [Live Stream Capture](media/10-live-stream-capture.mp4)
- [Defect Detection Demo](media/09-defect-detection-demo.mp4)

**Sensor telemetry display:**
- [Gait Demonstration](media/02-gait-demonstration.mp4)
- [Snake Gait Motion](media/03-snake-gait-motion.mp4)

---

## 🔧 System Architecture

### Hardware Stack
- **Locomotion**: 7× MG996R servo motors (PCA9685 PWM driver)
- **Camera**: AI-Thinker ESP32-CAM (OV2640) with MJPEG streaming
- **Sensor Node**: ESP32 DevKit + MQ135 gas sensor + BMP280 pressure/temp
- **Motor Controller**: ESP32 + PCA9685 I2C PWM controller
- **Power**: 5V DC supply with servo regulation

### Software Stack
- **Firmware**: Arduino IDE for all three ESP32 nodes
- **Dashboard**: Flask + Python + TensorFlow Lite (v4.5)
- **ML Model**: Edge Impulse FOMO (MobileNetV2 backbone, 96×96 input)
- **Streaming**: MJPEG proxy with real-time inference overlay

### Network Architecture
```
ESP32-CAM (stream)     ─┐
ESP32-Motor (control)  ─┼─→ Laptop (Flask + TFLite)
ESP32-Sensor (telemetry)┘   │
                              ↓
                        Browser (localhost:5000)
```

---

## ⚠️ Security: Wi-Fi Credentials

**Before uploading to GitHub**, create a `secrets.h` file with your Wi-Fi credentials:

1. Copy `secrets.h.example` to `secrets.h`:
   ```bash
   cp secrets.h.example secrets.h
   ```

2. Edit `secrets.h` and fill in your actual credentials:
   ```cpp
   #define WIFI_SSID     "Your_Network_Name"
   #define WIFI_PASSWORD "Your_WiFi_Password"
   ```

3. **Never commit `secrets.h` to GitHub** — it's in `.gitignore` for your protection.

The three ESP32 sketches (`paamb_sensor.ino`, `paamb_motor.ino`, `paamb_cam.ino`) include this file and use it instead of hardcoded credentials.

---

## 🚀 Quick Start

### 1. Flash the ESP32 Boards with Arduino IDE

1. Install [Arduino IDE 2.0+](https://www.arduino.cc/software)
2. Add ESP32 board support:
   - Go to **File** → **Preferences** → **Additional Boards Manager URLs**
   - Add: `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`
   - Go to **Tools** → **Board Manager**, search for "esp32", and install the latest version
3. Create `secrets.h` from `secrets.h.example` with your Wi-Fi credentials
4. Open each sketch in Arduino IDE and upload to the corresponding board:
   - **paamb_motor/paamb_motor.ino** → Motor ESP32
   - **paamb_sensor/paamb_sensor.ino** → Sensor ESP32
   - **paamb_cam/paamb_cam.ino** → Camera ESP32 (ensure OV2640 driver is selected)

### 2. Run the Dashboard

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python dashboard_app.py
```

Or on Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python dashboard_app.py
```

### 3. Open the Web Interface

Navigate to:

```
http://127.0.0.1:5000
```

**Note**: The dashboard binds to `127.0.0.1` (localhost only) by default and is **not exposed to the LAN** for security. See [Environment Variables](#environment-variables-optional) if you need to make it accessible from other machines.

---

## 📊 Dashboard Features

### Camera Feeds
- **Raw MJPEG Stream**: Direct passthrough from ESP32-CAM
- **ML Overlay**: Real-time FOMO defect detection with bounding boxes, confidence scores, and green 12×12 evaluation grid

### Motor Control
- **Three Gaits**: Snake Gait, Serpentine Motion, Rectilinear Gait
- **Stop / E-Stop**: Neutral posture or emergency halt
- **Live Servo Angles**: 7 joint angles displayed in real-time
- **Gait Parameters**: Amplitude, frequency, phase, bias (tunable via config bar)

### Sensor Telemetry
- **Gas Sensor**: MQ135 with EMA filtering and warning thresholds
- **Pressure**: BMP280 with baseline tracking and depth inference
- **Temperature**: Real-time ambient readout
- **Warmup Timer**: MQ135 stabilization countdown

### Configuration
- **Dynamic IP Override**: Update motor/sensor/camera IPs without restarting
- **Confidence Threshold**: Adjust FOMO detection sensitivity
- **Model Status**: Real-time ML model load state

---

## 📦 ML Model (model.tflite)

The **FOMO model** is committed to this repository for convenience:

- **Location**: `model.tflite` in the project root
- **Size**: Optimized for embedded inference (typically 1–5 MB)
- **Input**: 96×96 grayscale images
- **Output**: 12×12 detection grid with defect confidence scores
- **Framework**: TensorFlow Lite (quantized INT8 for performance)
- **Source**: Trained via [Edge Impulse Studio](https://edgeimpulse.com)

**To use your own model**:
1. Train a FOMO model in Edge Impulse
2. Export as TensorFlow Lite (`.tflite`)
3. Replace `model.tflite` in the project root
4. (Optional) Set `MODEL_PATH` environment variable to use a different location

---

## ⚙️ Configuration

### Environment Variables (Optional)

The dashboard reads these if set; otherwise it falls back to the defaults in [dashboard_app.py](dashboard_app.py).

```powershell
$env:ESP32_MOTOR_IP    = "10.33.111.89"
$env:ESP32_SENSOR_IP   = "10.33.111.42"
$env:ESP32_CAM_IP      = "10.33.111.171"
$env:MODEL_PATH        = ".\model.tflite"
$env:CONFIDENCE_THRESH = "0.50"
python dashboard_app.py
```

---

## 📋 Project Structure

```
defect_detector/
├── paamb_cam/
│   └── paamb_cam.ino           # ESP32-CAM MJPEG streamer
├── paamb_motor/
│   └── paamb_motor.ino         # 7-joint servo controller
├── paamb_sensor/
│   └── paamb_sensor.ino        # Gas + pressure + temperature telemetry
├── esp32_cam/
│   └── esp32_cam_stream_reference.ino  # Reference implementation
├── design/
│   ├── NOSE_SERVO_HOLDER.stl
│   ├── NOSE_CAP_ESP32-CAM_.stl
│   ├── ESP32-CAM_HOLDER.stl
│   └── ESP32-CAM_HALF.stl
├── media/                      # Gallery images & videos (see above)
├── dashboard_app.py            # Flask web server + TFLite inference
├── model.tflite               # Edge Impulse FOMO model (96×96 input)
├── requirements.txt
├── README.md
├── secrets.h.example
└── .gitignore
```

---

## 🔍 Defect Detection Details

The **FOMO model** runs on-device via TensorFlow Lite:

- **Input**: 96×96 grayscale image (auto-resized from camera feed)
- **Architecture**: MobileNetV2 backbone with FOMO head
- **Output**: 12×12 detection grid (8× downsampling, class 1 = defect)
- **Post-processing**: Softmax confidence per cell, color-coded detection overlays
- **Threshold**: Configurable (default 0.50)

Each detected cell generates a bounding box with confidence score displayed on the overlay.

---

## 📝 Notes

- Dashboard uses **TensorFlow Lite inference on the laptop** for low-latency defect detection
- Flask serves both **raw MJPEG** (passthrough) and **annotated MJPEG** (with ML overlay)
- All three ESP32 nodes communicate via **HTTP/REST** (no WebSockets)
- **CORS headers** enabled for browser-based cross-origin requests
- Wi-Fi credentials are **never hardcoded** — all nodes use `secrets.h`

---

## 🎓 Educational Value

This project demonstrates:
- Embedded systems programming (Arduino/C++)
- Real-time sensor fusion and telemetry
- Computer vision on edge devices (TensorFlow Lite)
- Web-based IoT control interfaces
- Mechanical design & 3D printing for robotics
- Biologically-inspired locomotion (snake gait patterns)

---

## Design Credits

- **Prototype wheels**: The wheels (see media entry "prototype concept - added wheels") were added as a late prototype after feedback from college reviewers that wheels could improve traversal speed. The wheels were designed by the PAAMB team and included for experimental speed testing.

- **Adapted components**: The base plate and 2D servo mount were adapted from the WillDonaldson "Robotic-Snake" repository (only the base plate and 2D servo mount were used):
   https://github.com/WillDonaldson/Robotic-Snake/tree/master/2D%20Snake%20Components

- **Original PAAMB designs**: The wheels, the ESP32-CAM nose cover, and the battery holder are original PAAMB designs created specifically for this project.

- **Attribution & license**: Please review the license of the upstream WillDonaldson components before reuse and include attribution as required when redistributing derived CAD files.

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for full terms.

**Summary**: You're free to use, modify, and distribute this software for any purpose (commercial or non-commercial) with attribution and without warranty.