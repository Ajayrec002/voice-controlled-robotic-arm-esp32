# ROBOCTRL v6.1 — 6-DOF Voice & Vision-Guided Robotic Arm (ESP32)

Final-year B.E. Robotics & Automation project at **Rajalakshmi Engineering College, Chennai**.

## Key Features
- **200 Hz Quintic S-Curve Trajectory Engine (ESP32):** 5th-order polynomial motion (`10t³ - 15t⁴ + 6t⁵`) for jerk-free 6-DOF servo control with a 3.0s Wi-Fi safety watchdog.
- **Closed-Loop Feedback Servos:** 4-wire analog feedback read via ESP32 ADC1 (GPIO 32–39) with 5-sample median filtering and EMA smoothing, plus NVS calibration.
- **Offline Voice Control:** Local speech-to-command pipeline using Vosk (`vosk-model-small-en-in-0.4`) routed through FastAPI over a 20 Hz WebSocket (`/ws`).
- **DH Kinematics & Safety Envelope:** Forward and inverse Denavit-Hartenberg kinematics with table-collision protection (`Z >= Z_min`) and Cartesian `(X, Y, Z)` jogging.
- **Vision Guidance:** Dual-mode YOLO segmentation + HSV color tracking for real-time 3D target pickup.
- **Hardware Safety:** Physical push-button homing on GPIO 4 (`INPUT_PULLUP`) and global Spacebar emergency stop.

## Setup Note
Large offline model weights (`WEB_APP/voice_model/vosk-model-small-en-in-0.4` and YOLO `.pt` weights) are excluded from GitHub due to file-size limits. Download `vosk-model-small-en-in-0.4` into `WEB_APP/voice_model/` before running `START_ROBOCTRL.bat`.

## Author
**Ajay M** — Final-Year B.E. Robotics & Automation, Rajalakshmi Engineering College, Chennai
