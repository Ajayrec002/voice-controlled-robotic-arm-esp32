import os
import subprocess
from stable_baselines3 import PPO

MODEL_ZIP = "ppo_roboctrl_v6.zip"
OUTPUT_INO = "COMBINED_ROBOCTRL_RL_V63.ino"

if not os.path.exists(MODEL_ZIP):
    raise FileNotFoundError(f"Could not find {MODEL_ZIP} in this folder!")

print(f"1. Loading trained RL model: {MODEL_ZIP}...")
model = PPO.load(MODEL_ZIP, device="cpu")
policy = model.policy

w0 = policy.mlp_extractor.policy_net[0].weight.detach().numpy()
b0 = policy.mlp_extractor.policy_net[0].bias.detach().numpy()
w1 = policy.mlp_extractor.policy_net[2].weight.detach().numpy()
b1 = policy.mlp_extractor.policy_net[2].bias.detach().numpy()
w2 = policy.action_net.weight.detach().numpy()
b2 = policy.action_net.bias.detach().numpy()

def format_1d(name, arr):
    vals = ", ".join(f"{float(x):.7f}f" for x in arr.flatten())
    return f"const float {name}[{len(arr)}] PROGMEM = {{\n  {vals}\n}};\n"

def format_2d(name, arr):
    rows, cols = arr.shape
    lines = ["  {" + ", ".join(f"{float(x):.7f}f" for x in arr[r]) + "}" for r in range(rows)]
    return f"const float {name}[{rows}][{cols}] PROGMEM = {{\n" + ",\n".join(lines) + "\n};\n"

weights_block = f"""
// Auto-extracted from {MODEL_ZIP} (Conflict-free PPO_ prefixes)
#define RL_OBS_DIM {w0.shape[1]}
#define RL_H1_DIM  {w0.shape[0]}
#define RL_H2_DIM  {w1.shape[0]}
#define RL_ACT_DIM {w2.shape[0]}

{format_2d("PPO_W0", w0)}
{format_1d("PPO_B0", b0)}
{format_2d("PPO_W1", w1)}
{format_1d("PPO_B1", b1)}
{format_2d("PPO_W2", w2)}
{format_1d("PPO_B2", b2)}

inline void ppo_predict_action(const float obs[RL_OBS_DIM], float out_action[RL_ACT_DIM]) {{
  float h1[RL_H1_DIM];
  float h2[RL_H2_DIM];
  for (int i = 0; i < RL_H1_DIM; i++) {{
    float s = PPO_B0[i];
    for (int j = 0; j < RL_OBS_DIM; j++) s += PPO_W0[i][j] * obs[j];
    h1[i] = tanhf(s);
  }}
  for (int i = 0; i < RL_H2_DIM; i++) {{
    float s = PPO_B1[i];
    for (int j = 0; j < RL_H1_DIM; j++) s += PPO_W1[i][j] * h1[j];
    h2[i] = tanhf(s);
  }}
  for (int i = 0; i < RL_ACT_DIM; i++) {{
    float s = PPO_B2[i];
    for (int j = 0; j < RL_H2_DIM; j++) s += PPO_W2[i][j] * h2[j];
    out_action[i] = constrain(s, -1.0f, 1.0f);
  }}
}}
"""

FIRMWARE_TEMPLATE = r'''/*
  =============================================================================
  ROBOCTRL ACCURATE CONTROL v6.3 (FULL RL + CAMERA VISION + VOICE + AUTO-GRAB)
  =============================================================================
*/

#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>
#include <Preferences.h>
#include <math.h>

// ─────────────────────────────────────────────────────────────────────────────
// EMBEDDED PPO NEURAL NETWORK WEIGHTS
// ─────────────────────────────────────────────────────────────────────────────
__WEIGHTS_PLACEHOLDER__
// ─────────────────────────────────────────────────────────────────────────────

const char* FW_VERSION = "6.3-RL-VISION";
const char* AP_SSID = "ROBOCTRL-ARM";
const char* AP_PASSWORD = "roboarm123";
IPAddress AP_IP(192, 168, 4, 1), AP_GATEWAY(192, 168, 4, 1), AP_SUBNET(255, 255, 255, 0);

WebServer server(80);
Preferences prefs;
Servo servos[6];

const uint8_t SERVO_PINS[6]    = {13, 14, 25, 26, 27, 23};
const uint8_t FEEDBACK_PINS[6] = {32, 33, 34, 35, 36, 39};
const uint8_t HOME_BUTTON_PIN  = 4;
const unsigned long BUTTON_DEBOUNCE_MS = 50;

int buttonState = HIGH;
int lastButtonReading = HIGH;
unsigned long lastDebounceTime = 0;
bool homingActive = false;

const char* JOINT_NAMES[6] = {"base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"};
const float HOME_ANGLE[6] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};
const float MIN_ANGLE[6]  = {10.0f, 10.0f, 15.0f, 10.0f,  5.0f, 30.0f};
const float MAX_ANGLE[6]  = {170.0f, 160.0f, 165.0f, 170.0f, 175.0f, 120.0f};

const float MAX_VEL[6] = {180.0f, 140.0f, 160.0f, 220.0f, 260.0f, 300.0f};
const float MAX_ACC[6] = {600.0f, 420.0f, 500.0f, 800.0f, 900.0f, 1200.0f};

const int PULSE_MIN_US = 500;
const int PULSE_MAX_US = 2400;
const int DEFAULT_MIN_RAW = 250;
const int DEFAULT_MAX_RAW = 3750;

const unsigned long MOTION_TICK_US = 5000;
const unsigned long ADC_SLOT_MS = 3;
const unsigned long WATCHDOG_MS = 3000;
const float FEEDBACK_EMA_ALPHA = 0.35f;

int feedbackMinRaw[6] = {0, 0, 0, 0, 0, 0};
int feedbackMaxRaw[6] = {0, 0, 0, 0, 0, 0};
bool jointCalibrated[6] = {false, false, false, false, false, false};

float currentAngle[6]  = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};
float currentVel[6]    = {0, 0, 0, 0, 0, 0};
float currentAcc[6]    = {0, 0, 0, 0, 0, 0};
float targetAngle[6]   = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};
float feedbackAngle[6] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};
float feedbackFiltered[6] = {-1, -1, -1, -1, -1, -1};
int feedbackRaw[6]     = {0, 0, 0, 0, 0, 0};
bool feedbackValid[6]  = {false, false, false, false, false, false};

float coef[6][6];
float moveDurationS = 0.7f;
unsigned long moveStartUs = 0;
bool moving = false;
bool servosReleased = false;

unsigned long lastTickUs = 0;
unsigned long lastAdcMs = 0;
int adcJoint = 0;
unsigned long lastHostContactMs = 0;
bool watchdogTripped = false;
uint32_t moveCounter = 0;

// RL & 3D Forward Kinematics State
String controlMode = "MANUAL";
const float LINK_LENGTHS[4] = {0.08f, 0.12f, 0.10f, 0.06f};
const float MAX_REACH       = 0.28f;
const float MAX_HEIGHT      = 0.36f;

float eeNormXYZ[3]     = {0.0f, 0.0f, 0.20f};
float targetNormXYZ[3] = {0.35f, 0.0f, 0.15f};
int targetGripAngle    = 30;   // 30 = Open, 105 = Closed
bool rlTargetReached   = false;

float rlPrevAction[6]  = {0, 0, 0, 0, 0, 0};
const float RL_MAX_DELTA_DEG = 5.0f;
unsigned long lastRlStepMs = 0;
const unsigned long RL_STEP_PERIOD_MS = 50;

// Stall Guard (Only trips on joints explicitly calibrated in NVS)
bool stallFault = false;
int stalledJoint = -1;
unsigned long stallTimerMs = 0;
const float STALL_ERROR_DEG = 25.0f;
const unsigned long STALL_CONFIRM_MS = 450;

float clampAngle(int joint, float a) {
  if (a < MIN_ANGLE[joint]) a = MIN_ANGLE[joint];
  if (a > MAX_ANGLE[joint]) a = MAX_ANGLE[joint];
  return a;
}

int angleToPulse(float angle) {
  float p = PULSE_MIN_US + (angle / 180.0f) * (PULSE_MAX_US - PULSE_MIN_US);
  return (int)lroundf(p);
}

void touchHost() {
  lastHostContactMs = millis();
  watchdogTripped = false;
}

void sendCorsHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*", false);
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS", false);
  server.sendHeader("Access-Control-Allow-Headers", "*", false);
  server.sendHeader("Access-Control-Allow-Private-Network", "true", false);
  server.sendHeader("Access-Control-Max-Age", "86400", false);
  server.sendHeader("Cache-Control", "no-store", false);
}

void sendCors(int code, const char* type, const String& body) {
  sendCorsHeaders();
  server.send(code, type, body);
}

void handleOptions() {
  sendCorsHeaders();
  server.send(204, "text/plain", "");
}

bool preflight() {
  if (server.method() == HTTP_OPTIONS) { handleOptions(); return true; }
  touchHost();
  return false;
}

int readFeedbackRaw(int joint) {
  int s[5];
  for (int n = 0; n < 5; n++) {
    s[n] = analogRead(FEEDBACK_PINS[joint]);
    delayMicroseconds(40);
  }
  for (int i = 1; i < 5; i++) {
    int k = s[i], j = i - 1;
    while (j >= 0 && s[j] > k) { s[j + 1] = s[j]; j--; }
    s[j + 1] = k;
  }
  return s[2];
}

float rawToAngle(int joint, float raw) {
  int lo = feedbackMinRaw[joint];
  int hi = feedbackMaxRaw[joint];
  if (abs(hi - lo) < 100) { lo = DEFAULT_MIN_RAW; hi = DEFAULT_MAX_RAW; }
  float t = (raw - lo) / (float)(hi - lo);
  if (t < 0.0f) t = 0.0f;
  if (t > 1.0f) t = 1.0f;
  return clampAngle(joint, MIN_ANGLE[joint] + t * (MAX_ANGLE[joint] - MIN_ANGLE[joint]));
}

void sampleFeedback(int i) {
  int raw = readFeedbackRaw(i);
  feedbackRaw[i] = raw;
  feedbackValid[i] = (raw > 80 && raw < 4015);
  if (feedbackFiltered[i] < 0) feedbackFiltered[i] = raw;
  else feedbackFiltered[i] += FEEDBACK_EMA_ALPHA * (raw - feedbackFiltered[i]);
  feedbackAngle[i] = rawToAngle(i, feedbackFiltered[i]);
}

void readAllFeedback() {
  for (int i = 0; i < 6; i++) sampleFeedback(i);
}

void serviceFeedback() {
  if (millis() - lastAdcMs < ADC_SLOT_MS) return;
  lastAdcMs = millis();
  sampleFeedback(adcJoint);
  adcJoint = (adcJoint + 1) % 6;
}

float reportedAngle(int i) {
  // Only trust ADC feedback if calibrated and valid; otherwise use smooth commanded angle
  return (jointCalibrated[i] && feedbackValid[i]) ? feedbackAngle[i] : currentAngle[i];
}

void computeForwardKinematics3D() {
  float rad[4];
  for (int i = 0; i < 4; i++) {
    rad[i] = (reportedAngle(i) - 90.0f) * (M_PI / 180.0f);
  }
  float q_base = rad[0], q_shoulder = rad[1];
  float q_elbow = rad[1] + rad[2], q_wrist = rad[1] + rad[2] + rad[3];
  float l0 = LINK_LENGTHS[0], l1 = LINK_LENGTHS[1], l2 = LINK_LENGTHS[2], l3 = LINK_LENGTHS[3];

  float r = l1 * sinf(q_shoulder) + l2 * sinf(q_elbow) + l3 * sinf(q_wrist);
  float z = l0 + l1 * cosf(q_shoulder) + l2 * cosf(q_elbow) + l3 * cosf(q_wrist);
  float x = r * cosf(q_base);
  float y = r * sinf(q_base);

  eeNormXYZ[0] = constrain(x / MAX_REACH, -1.0f, 1.0f);
  eeNormXYZ[1] = constrain(y / MAX_REACH, -1.0f, 1.0f);
  eeNormXYZ[2] = constrain((2.0f * (z / MAX_HEIGHT)) - 1.0f, -1.0f, 1.0f);
}

void writeServoAngle(int joint, float angle) {
  currentAngle[joint] = clampAngle(joint, angle);
  if (!servosReleased) {
    servos[joint].writeMicroseconds(angleToPulse(currentAngle[joint]));
  }
}

void ensureServosAttached() {
  if (!servosReleased) return;
  for (int i = 0; i < 6; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i], PULSE_MIN_US, PULSE_MAX_US);
    currentVel[i] = 0; currentAcc[i] = 0;
    writeServoAngle(i, reportedAngle(i));
  }
  servosReleased = false;
}

void planQuintic(int i, float p0, float v0, float a0, float pf, float T) {
  float h = pf - p0;
  float T2 = T * T, T3 = T2 * T, T4 = T3 * T, T5 = T4 * T;
  coef[i][0] = p0;
  coef[i][1] = v0;
  coef[i][2] = 0.5f * a0;
  coef[i][3] = (20.0f * h - 12.0f * v0 * T - 3.0f * a0 * T2) / (2.0f * T3);
  coef[i][4] = (-30.0f * h + 16.0f * v0 * T + 3.0f * a0 * T2) / (2.0f * T4);
  coef[i][5] = (12.0f * h - 6.0f * v0 * T - a0 * T2) / (2.0f * T5);
}

void beginMove(const float requested[6], unsigned long durationMs) {
  ensureServosAttached();
  if (durationMs < 35) durationMs = 35;
  if (durationMs > 5000) durationMs = 5000;

  float T = durationMs / 1000.0f;
  for (int i = 0; i < 6; i++) {
    targetAngle[i] = clampAngle(i, requested[i]);
    float h = fabsf(targetAngle[i] - currentAngle[i]);
    float tv = 1.875f * h / MAX_VEL[i];
    float ta = sqrtf(5.7735f * h / MAX_ACC[i]);
    if (tv > T) T = tv;
    if (ta > T) T = ta;
  }
  if (T > 6.0f) T = 6.0f;

  for (int i = 0; i < 6; i++) {
    planQuintic(i, currentAngle[i], currentVel[i], currentAcc[i], targetAngle[i], T);
  }
  moveDurationS = T;
  moveStartUs = micros();
  moving = true;
  moveCounter++;
}

void holdPosition() {
  for (int i = 0; i < 6; i++) {
    targetAngle[i] = currentAngle[i];
    currentVel[i] = 0;
    currentAcc[i] = 0;
  }
  moving = false;
  homingActive = false;
}

void checkFeedbackStallGuard() {
  if (servosReleased || homingActive || stallFault) return;
  bool anyOverError = false;
  for (int i = 0; i < 6; i++) {
    // Only check stall on joints that have calibrated feedback potentiometers
    if (jointCalibrated[i] && feedbackValid[i]) {
      if (fabsf(currentAngle[i] - feedbackAngle[i]) > STALL_ERROR_DEG) {
        anyOverError = true;
        if (stallTimerMs == 0) {
          stallTimerMs = millis();
        } else if (millis() - stallTimerMs > STALL_CONFIRM_MS) {
          stallFault = true;
          stalledJoint = i;
          controlMode = "MANUAL";
          float safePose[6];
          for (int k = 0; k < 6; k++) safePose[k] = reportedAngle(k);
          beginMove(safePose, 300);
          return;
        }
      }
    }
  }
  if (!anyOverError) stallTimerMs = 0;
}

void updateMotion() {
  unsigned long now = micros();
  if (now - lastTickUs < MOTION_TICK_US) return;
  lastTickUs = now;

  checkFeedbackStallGuard();

  bool standaloneActive = homingActive || (controlMode == "RL_STANDALONE");
  if (moving && !standaloneActive && lastHostContactMs && millis() - lastHostContactMs > WATCHDOG_MS) {
    holdPosition();
    watchdogTripped = true;
    return;
  }

  if (!moving) return;

  float t = (now - moveStartUs) / 1000000.0f;
  if (t >= moveDurationS) {
    for (int i = 0; i < 6; i++) {
      writeServoAngle(i, targetAngle[i]);
      currentVel[i] = 0;
      currentAcc[i] = 0;
    }
    moving = false;
    if (homingActive) homingActive = false;
    return;
  }

  float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
  for (int i = 0; i < 6; i++) {
    const float* c = coef[i];
    float p = c[0] + c[1] * t + c[2] * t2 + c[3] * t3 + c[4] * t4 + c[5] * t5;
    currentVel[i] = c[1] + 2 * c[2] * t + 3 * c[3] * t2 + 4 * c[4] * t3 + 5 * c[5] * t4;
    currentAcc[i] = 2 * c[2] + 6 * c[3] * t + 12 * c[4] * t2 + 20 * c[5] * t3;
    writeServoAngle(i, p);
  }
}

void serviceStandaloneRL() {
  if (controlMode != "RL_STANDALONE" || homingActive || stallFault) return;
  if (millis() - lastRlStepMs < RL_STEP_PERIOD_MS) return;
  lastRlStepMs = millis();

  computeForwardKinematics3D();

  float dx = eeNormXYZ[0] - targetNormXYZ[0];
  float dy = eeNormXYZ[1] - targetNormXYZ[1];
  float dz = eeNormXYZ[2] - targetNormXYZ[2];
  float dist3D = sqrtf(dx * dx + dy * dy + dz * dz);

  if (dist3D < 0.08f) {
    if (!rlTargetReached) {
      rlTargetReached = true;
      float graspPose[6];
      for (int i = 0; i < 5; i++) graspPose[i] = currentAngle[i];
      graspPose[5] = (float)targetGripAngle;
      beginMove(graspPose, 300);
    }
    return;
  }
  rlTargetReached = false;

  float obs[RL_OBS_DIM];
  for (int i = 0; i < 6; i++) {
    obs[i] = 2.0f * (reportedAngle(i) - MIN_ANGLE[i]) / (MAX_ANGLE[i] - MIN_ANGLE[i]) - 1.0f;
  }
  obs[6]  = eeNormXYZ[0];     obs[7]  = eeNormXYZ[1];     obs[8]  = eeNormXYZ[2];
  obs[9]  = targetNormXYZ[0]; obs[10] = targetNormXYZ[1]; obs[11] = targetNormXYZ[2];

  float rawAction[RL_ACT_DIM];
  ppo_predict_action(obs, rawAction);

  float nextAngles[6];
  const float alpha = 0.6f;
  for (int i = 0; i < 6; i++) {
    float sm = alpha * rawAction[i] + (1.0f - alpha) * rlPrevAction[i];
    rlPrevAction[i] = sm;
    nextAngles[i] = clampAngle(i, currentAngle[i] + sm * RL_MAX_DELTA_DEG);
  }
  // Hold current gripper angle while traveling between targets
  nextAngles[5] = currentAngle[5];

  beginMove(nextAngles, RL_STEP_PERIOD_MS);
}

void appendFloatArrayN(String& j, const float* arr, int n, int dec = 2) {
  j += "[";
  for (int i = 0; i < n; i++) { if (i) j += ","; j += String(arr[i], dec); }
  j += "]";
}

void appendFloatArray(String& j, const float* arr, int dec = 1) {
  appendFloatArrayN(j, arr, 6, dec);
}

void appendIntArray(String& j, const int* arr) {
  j += "[";
  for (int i = 0; i < 6; i++) { if (i) j += ","; j += String(arr[i]); }
  j += "]";
}

String statusJson() {
  float rep[6];
  for (int i = 0; i < 6; i++) rep[i] = reportedAngle(i);
  computeForwardKinematics3D();

  String j;
  j.reserve(940);
  j = "{\"ready\":true";
  j += ",\"fw\":\"" + String(FW_VERSION) + "\"";
  j += ",\"mode\":\"" + controlMode + "\"";
  j += ",\"moving\":" + String(moving ? "true" : "false");
  j += ",\"homing\":" + String(homingActive ? "true" : "false");
  j += ",\"released\":" + String(servosReleased ? "true" : "false");
  j += ",\"stall_fault\":" + String(stallFault ? "true" : "false");
  j += ",\"stalled_joint\":" + String(stalledJoint);
  j += ",\"rl_reached\":" + String(rlTargetReached ? "true" : "false");
  j += ",\"angles\":";          appendFloatArray(j, rep);
  j += ",\"command_angles\":";  appendFloatArray(j, currentAngle);
  j += ",\"target_angles\":";   appendFloatArray(j, targetAngle);
  j += ",\"ee_xyz\":";          appendFloatArrayN(j, eeNormXYZ, 3, 3);
  j += ",\"target_xyz\":";      appendFloatArrayN(j, targetNormXYZ, 3, 3);
  j += ",\"feedback\":{\"raw\":"; appendIntArray(j, feedbackRaw);
  j += ",\"angles\":";          appendFloatArray(j, feedbackAngle);
  j += "}}";
  return j;
}

void replyMoveOk() {
  if (server.hasArg("fmt") && server.arg("fmt") == "json") {
    String j = "{\"ok\":true,\"move_id\":" + String(moveCounter) + ",\"target_angles\":";
    appendFloatArray(j, targetAngle);
    j += "}";
    sendCors(200, "application/json", j);
  } else {
    sendCors(200, "text/plain", "OK");
  }
}

unsigned long parseDuration() {
  unsigned long duration = 700;
  if (server.hasArg("duration")) {
    long d = server.arg("duration").toInt();
    if (d >= 35 && d <= 5000) duration = (unsigned long)d;
  }
  return duration;
}

void handleStatus() { if (preflight()) return; sendCors(200, "application/json", statusJson()); }
void handlePing()   { if (preflight()) return; sendCors(200, "text/plain", "PONG"); }

void handleRlStep() {
  if (preflight()) return;
  if (homingActive) { sendCors(200, "application/json", "{\"ok\":false,\"busy\":true}"); return; }
  float requested[6];
  for (int i = 0; i < 6; i++) requested[i] = currentAngle[i];
  bool hasStep = false;
  for (int i = 0; i < 6; i++) {
    String absKey = "a" + String(i), delKey = "d" + String(i);
    if (server.hasArg(absKey)) { requested[i] = clampAngle(i, server.arg(absKey).toFloat()); hasStep = true; }
    else if (server.hasArg(delKey)) { requested[i] = clampAngle(i, currentAngle[i] + server.arg(delKey).toFloat()); hasStep = true; }
  }
  unsigned long dur = server.hasArg("duration") ? server.arg("duration").toInt() : 50;
  if (hasStep && !stallFault) beginMove(requested, dur);
  sendCors(200, "application/json", statusJson());
}

void handleRlMode() {
  if (preflight()) return;
  if (server.hasArg("clear_fault")) { stallFault = false; stalledJoint = -1; stallTimerMs = 0; }
  if (server.hasArg("mode")) {
    String m = server.arg("mode"); m.toUpperCase();
    if (m == "MANUAL" || m == "RL_PC" || m == "RL_STANDALONE") { controlMode = m; rlTargetReached = false; }
  }
  sendCors(200, "application/json", statusJson());
}

void handleRlTarget() {
  if (preflight()) return;
  if (server.hasArg("x")) targetNormXYZ[0] = constrain(server.arg("x").toFloat(), -1.0f, 1.0f);
  if (server.hasArg("y")) targetNormXYZ[1] = constrain(server.arg("y").toFloat(), -1.0f, 1.0f);
  if (server.hasArg("z")) targetNormXYZ[2] = constrain(server.arg("z").toFloat(), -0.7f, 0.9f);
  if (server.hasArg("grip")) targetGripAngle = constrain(server.arg("grip").toInt(), (int)MIN_ANGLE[5], (int)MAX_ANGLE[5]);
  rlTargetReached = false;
  controlMode = "RL_STANDALONE";
  sendCors(200, "application/json", statusJson());
}

void handleMove() {
  if (preflight()) return;
  if (homingActive) { sendCors(200, "text/plain", "BUSY"); return; }
  controlMode = "MANUAL";
  float requested[6];
  for (int i = 0; i < 6; i++) requested[i] = targetAngle[i];
  bool hasAny = false;
  for (int i = 0; i < 6; i++) {
    if (server.hasArg(JOINT_NAMES[i])) { requested[i] = clampAngle(i, server.arg(JOINT_NAMES[i]).toFloat()); hasAny = true; }
  }
  if (server.hasArg("joint") && server.hasArg("angle")) {
    String jname = server.arg("joint"); float v = server.arg("angle").toFloat();
    for (int i = 0; i < 6; i++) if (jname.equalsIgnoreCase(JOINT_NAMES[i])) { requested[i] = clampAngle(i, v); hasAny = true; break; }
  }
  if (!hasAny) { sendCors(400, "text/plain", "BAD_REQUEST"); return; }
  beginMove(requested, parseDuration());
  replyMoveOk();
}

void handleJoint() {
  if (preflight()) return;
  if (homingActive) { sendCors(200, "text/plain", "BUSY"); return; }
  controlMode = "MANUAL";
  if (!server.hasArg("joint") || !server.hasArg("angle")) { sendCors(400, "text/plain", "Need joint and angle"); return; }
  String jname = server.arg("joint"); int idx = -1;
  for (int i = 0; i < 6; i++) if (jname.equalsIgnoreCase(JOINT_NAMES[i])) { idx = i; break; }
  if (idx == -1) { sendCors(400, "text/plain", "Unknown joint"); return; }
  float requested[6];
  for (int i = 0; i < 6; i++) requested[i] = targetAngle[i];
  requested[idx] = clampAngle(idx, server.arg("angle").toFloat());
  beginMove(requested, parseDuration());
  replyMoveOk();
}

void handleHome() {
  if (preflight()) return;
  stallFault = false; controlMode = "MANUAL";
  if (!homingActive) { homingActive = true; beginMove(HOME_ANGLE, 1200); }
  replyMoveOk();
}

void handleStop() {
  if (preflight()) return;
  controlMode = "MANUAL"; holdPosition();
  sendCors(200, "text/plain", "OK");
}

void handleFeedback() { if (preflight()) return; sendCors(200, "application/json", statusJson()); }

void handleFeedbackCalibrate() {
  if (preflight()) return;
  if (!server.hasArg("joint") || !server.hasArg("point")) { sendCors(400, "text/plain", "Need joint and point"); return; }
  int joint = server.arg("joint").toInt(); String point = server.arg("point"); point.toLowerCase();
  if (joint < 0 || joint >= 6 || (point != "min" && point != "max")) { sendCors(400, "text/plain", "Invalid"); return; }
  long sum = 0;
  for (int n = 0; n < 8; n++) sum += readFeedbackRaw(joint);
  int raw = (int)(sum / 8);
  if (point == "min") feedbackMinRaw[joint] = raw; else feedbackMaxRaw[joint] = raw;
  String a = "min" + String(joint), b = "max" + String(joint);
  prefs.putInt(a.c_str(), feedbackMinRaw[joint]);
  prefs.putInt(b.c_str(), feedbackMaxRaw[joint]);
  jointCalibrated[joint] = (abs(feedbackMaxRaw[joint] - feedbackMinRaw[joint]) >= 100);
  feedbackFiltered[joint] = raw;
  sampleFeedback(joint);
  sendCors(200, "application/json", statusJson());
}

void handleFeedbackReset() {
  if (preflight()) return;
  for (int i = 0; i < 6; i++) {
    feedbackMinRaw[i] = DEFAULT_MIN_RAW; feedbackMaxRaw[i] = DEFAULT_MAX_RAW;
    jointCalibrated[i] = false;
    prefs.remove(("min" + String(i)).c_str()); prefs.remove(("max" + String(i)).c_str());
  }
  readAllFeedback();
  sendCors(200, "application/json", statusJson());
}

void handleRelease() {
  if (preflight()) return;
  controlMode = "MANUAL"; holdPosition(); readAllFeedback();
  for (int i = 0; i < 6; i++) servos[i].detach();
  servosReleased = true;
  sendCors(200, "application/json", statusJson());
}

void handleAttach() {
  if (preflight()) return;
  readAllFeedback(); ensureServosAttached();
  for (int i = 0; i < 6; i++) targetAngle[i] = currentAngle[i];
  sendCors(200, "application/json", statusJson());
}

// ─────────────────────────────────────────────────────────────────────────────
// COMPLETE WEB DASHBOARD (RL + CAMERA DETECTION + VOICE + AUTO PICK & PLACE)
// ─────────────────────────────────────────────────────────────────────────────
void handleRoot() {
  if (preflight()) return;
  String h = R"rawliteral(<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>ROBOCTRL v6.3 AI Vision + Voice + RL</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;background:#0d1117;color:#c9d1d9;margin:0;padding:14px;}
  .container{max-width:760px;margin:0 auto;}
  h1{color:#58a6ff;font-size:1.35rem;margin:0 0 4px 0;}
  .card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px;margin-bottom:12px;}
  .row{display:flex;justify-content:space-between;align-items:center;margin:6px 0;gap:8px;flex-wrap:wrap;}
  button{background:#238636;color:#fff;border:none;padding:8px 13px;border-radius:6px;cursor:pointer;font-weight:600;font-size:0.84rem;}
  button:active{transform:scale(0.97);}
  button.danger{background:#da3633;} button.sec{background:#21262d;border:1px solid #30363d;}
  button.rl{background:#1f6feb;} button.purp{background:#8957e5;} button.warn{background:#d29922;color:#0d1117;}
  input[type=range]{flex:1;margin:0 10px;}
  select{background:#21262d;color:#c9d1d9;border:1px solid #30363d;padding:7px;border-radius:6px;font-size:0.84rem;}
  .badge{background:#1f6feb26;color:#58a6ff;padding:2px 8px;border-radius:12px;font-size:0.75rem;font-family:monospace;}
  .pill{padding:3px 9px;border-radius:12px;font-size:0.75rem;font-weight:700;background:#23863633;color:#3fb950;}
</style></head><body><div class='container'>

<h1>ROBOCTRL v6.3 — RL + Camera Vision + Voice Control</h1>
<p style='font-size:0.8rem;color:#8b949e;margin-top:2px'>ESP32 SoftAP (192.168.4.1) | 200Hz Quintic Trajectory | Onboard PPO Neural Network</p>

<!-- 1. MODE & HARDWARE POWER CONTROLS -->
<div class='card'>
  <div class='row'>
    <span>Status: <b id='mode_lbl' style='color:#58a6ff'>MANUAL</b> | Motors: <span id='pwr_lbl' class='pill'>POWERED</span></span>
    <div style='display:flex;gap:6px;flex-wrap:wrap'>
      <button class='sec' onclick="setMode('MANUAL')">Manual</button>
      <button class='rl' onclick="setMode('RL_STANDALONE')">Standalone RL</button>
      <button onclick='goHome()'>GO HOME</button>
      <button class='warn' onclick='toggleMotors()' id='btn_pwr'>Release Motors</button>
      <button class='danger' onclick='stopArm()'>EMERGENCY STOP</button>
    </div>
  </div>
  <div id='fault_box' style='display:none;background:#da3633;color:#fff;padding:7px 10px;border-radius:6px;margin-top:8px;font-size:0.82rem;'>
    ⚠️ Stall Fault Detected! <button class='sec' style='padding:3px 8px;margin-left:8px' onclick='clearFault()'>Reset Fault</button>
  </div>
</div>

<!-- 2. CAMERA OBJECT DETECTION & AUTONOMOUS DETECT-AND-GRAB -->
<div class='card'>
  <div class='row'>
    <b>📷 Live Camera Object Detection & Auto-Grab</b>
    <span id='cam_status' class='badge'>Camera Off</span>
  </div>
  <div class='row' style='margin-top:8px'>
    <button class='rl' onclick='startCamera()' id='btn_cam'>Start Webcam</button>
    <select id='color_preset' onchange='applyColorPreset()'>
      <option value='red'>Track: Red Object</option>
      <option value='green'>Track: Green Object</option>
      <option value='blue'>Track: Blue Object</option>
      <option value='yellow'>Track: Yellow Object</option>
    </select>
    <button class='purp' onclick='toggleAutoGrab()' id='btn_autograb'>🤖 Auto-Detect & Grab: OFF</button>
    <button class='sec' onclick='triggerOneGrab()'>Grab Detected Object Now</button>
  </div>
  <div style='position:relative;margin-top:8px;text-align:center;background:#010409;border-radius:8px;border:1px solid #30363d;overflow:hidden'>
    <video id='vid' width='360' height='240' autoplay playsinline muted style='display:none'></video>
    <canvas id='cam_cv' width='360' height='240' style='max-width:100%;cursor:crosshair'></canvas>
  </div>
  <div style='font-size:0.76rem;color:#8b949e;margin-top:5px;text-align:center'>
    Tip: Click directly on any colored object inside the video frame to lock onto its exact color!
  </div>
</div>

<!-- 3. VOICE COMMAND CONTROLLER -->
<div class='card'>
  <div class='row'>
    <b>🎙️ Voice Command Control</b>
    <button class='purp' onclick='toggleVoice()' id='btn_voice'>Start Voice Mic</button>
  </div>
  <div class='row' style='margin-top:6px'>
    <span id='voice_heard' style='font-size:0.82rem;color:#8b949e'>Say: "Go home", "Auto grab", "Open gripper", "Close gripper", "Move left / right / up / down", or "Stop"</span>
  </div>
</div>

<!-- 4. 3D CLICK-TO-REACH RL RADAR -->
<div class='card'>
  <div class='row'>
    <b>🎯 Standalone RL 3D Click-to-Reach Workspace</b>
    <span id='xyz_lbl' style='font-size:0.78rem;color:#8b949e'>EE: (0,0,0) | Tgt: (0.35,0,0.15)</span>
  </div>
  <div style='display:flex;gap:14px;align-items:center;justify-content:center;margin-top:8px'>
    <canvas id='xy_cv' width='220' height='220' style='background:#0d1117;border:1px solid #30363d;border-radius:6px;cursor:crosshair'></canvas>
    <div style='display:flex;flex-direction:column;align-items:center;height:220px;justify-content:space-between;font-size:0.75rem'>
      <span>+Z</span>
      <input type='range' id='z_sl' min='-60' max='85' value='15' style='writing-mode:bt-lr;-webkit-appearance:slider-vertical;width:24px;height:165px' onchange='sendTargetXYZ()'>
      <span>-Z</span>
    </div>
  </div>
</div>

<!-- 5. DIRECT 6-DOF JOINT SLIDERS & GRIPPER QUICK BUTTONS -->
<div class='card' id='controls'>
  <div class='row' style='margin-bottom:10px'>
    <b>🦾 Direct Joint & Gripper Controls</b>
    <div style='display:flex;gap:6px'>
      <button class='sec' onclick='setGripper(30)'>🔓 Open Gripper</button>
      <button class='sec' onclick='setGripper(105)'>🔒 Close Gripper</button>
    </div>
  </div>
)rawliteral";

  const char* labels[6] = {"Base", "Shoulder", "Elbow", "Wrist Pitch", "Wrist Roll", "Gripper"};
  for (int i = 0; i < 6; i++) {
    h += "<div style='margin-bottom:10px'>";
    h += "<div class='row'><span>" + String(labels[i]) + "</span>";
    h += "<span>Target: <b id='tv_" + String(i) + "'>" + String((int)HOME_ANGLE[i]) + "</b>&deg; | Pos: <span class='badge' id='fv_" + String(i) + "'>--</span></span></div>";
    h += "<div class='row'><input type='range' id='s_" + String(i) + "' min='" + String((int)MIN_ANGLE[i]) + "' max='" + String((int)MAX_ANGLE[i]) + "' value='" + String((int)HOME_ANGLE[i]) + "' oninput='drag(" + String(i) + ",this.value)'></div></div>";
  }

  h += R"rawliteral(
</div>
<div id='msg' style='color:#8b949e;font-size:0.8rem;text-align:center'>Ready</div>
</div>

<script>
const J=['base','shoulder','elbow','wrist_pitch','wrist_roll','gripper'];
let busy=false, pend=null, ee=[0,0,0], tgt=[0.35,0,0.15], motorsReleased=false;

// ─── 1. DIRECT HARDWARE & RL CONTROLS ───
function drag(i,v){ document.getElementById('tv_'+i).textContent=v; pend=[i,v]; pump(); }
async function pump(){
  if(busy||!pend) return; busy=true; const [i,v]=pend; pend=null;
  try{ await fetch('/move?'+J[i]+'='+v+'&duration=250'); document.getElementById('msg').textContent='Moved '+J[i]; }
  catch(e){ document.getElementById('msg').textContent='Error: '+e; }
  busy=false; pump();
}
async function setGripper(deg){
  document.getElementById('s_5').value=deg; document.getElementById('tv_5').textContent=deg;
  await fetch('/move?gripper='+deg+'&duration=350');
}
async function setMode(m){ await fetch('/rl/mode?mode='+m); }
async function clearFault(){ await fetch('/rl/mode?clear_fault=1'); }
async function goHome(){ autoGrabEnabled=false; updateAutoGrabBtn(); await fetch('/home'); document.getElementById('msg').textContent='Homing...'; }
async function stopArm(){ autoGrabEnabled=false; updateAutoGrabBtn(); await fetch('/stop'); document.getElementById('msg').textContent='EMERGENCY STOP'; }
async function toggleMotors(){
  if(!motorsReleased){ await fetch('/release'); } else { await fetch('/attach'); }
}
document.addEventListener('keydown',e=>{ if(e.code==='Space'){ e.preventDefault(); stopArm(); } });

// ─── 2. 3D WORKSPACE RADAR ───
const cv=document.getElementById('xy_cv'), ctx=cv.getContext('2d');
function drawRadar(){
  const w=cv.width, h=cv.height; ctx.clearRect(0,0,w,h);
  ctx.strokeStyle='#30363d'; ctx.beginPath(); ctx.moveTo(w/2,0); ctx.lineTo(w/2,h); ctx.moveTo(0,h/2); ctx.lineTo(w,h/2); ctx.arc(w/2,h/2,w*0.45,0,7); ctx.stroke();
  const tx=(tgt[0]+1)*0.5*w, ty=(tgt[1]+1)*0.5*h, ex=(ee[0]+1)*0.5*w, ey=(ee[1]+1)*0.5*h;
  ctx.strokeStyle='#58a6ff'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(w/2,h/2); ctx.lineTo(ex,ey); ctx.stroke();
  ctx.strokeStyle='#3fb950'; ctx.beginPath(); ctx.arc(tx,ty,8,0,7); ctx.stroke();
  ctx.fillStyle='#58a6ff'; ctx.beginPath(); ctx.arc(ex,ey,5,0,7); ctx.fill();
}
cv.addEventListener('pointerdown',e=>{
  const r=cv.getBoundingClientRect();
  tgt[0]=((e.clientX-r.left)/(cv.width*0.5))-1;
  tgt[1]=((e.clientY-r.top)/(cv.height*0.5))-1;
  sendTargetXYZ();
});
async function sendTargetXYZ(grip=30){
  tgt[2]=document.getElementById('z_sl').value/100.0; drawRadar();
  await fetch(`/rl/target?x=${tgt[0].toFixed(3)}&y=${tgt[1].toFixed(3)}&z=${tgt[2].toFixed(3)}&grip=${grip}`);
}

// ─── 3. CAMERA OBJECT DETECTION & AUTONOMOUS PICK-AND-PLACE ───
const vid=document.getElementById('vid'), camCv=document.getElementById('cam_cv'), camCtx=camCv.getContext('2d');
let camRunning=false, targetRGB=[210,45,45], detectedObj=null, autoGrabEnabled=false, grabBusy=false;

function applyColorPreset(){
  const p=document.getElementById('color_preset').value;
  if(p==='red') targetRGB=[210,45,45];
  else if(p==='green') targetRGB=[45,190,75];
  else if(p==='blue') targetRGB=[45,105,220];
  else if(p==='yellow') targetRGB=[225,210,45];
}
camCv.addEventListener('pointerdown',e=>{
  if(!camRunning) return;
  const r=camCv.getBoundingClientRect();
  const px=Math.floor((e.clientX-r.left)*(camCv.width/r.width));
  const py=Math.floor((e.clientY-r.top)*(camCv.height/r.height));
  const d=camCtx.getImageData(px,py,1,1).data;
  targetRGB=[d[0],d[1],d[2]];
  document.getElementById('cam_status').textContent=`Locked RGB(${d[0]},${d[1]},${d[2]})`;
});

async function startCamera(){
  if(camRunning) return;
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:360,height:240}});
    vid.srcObject=stream; camRunning=true;
    document.getElementById('cam_status').textContent='Tracking Active';
    requestAnimationFrame(processCameraFrame);
  }catch(err){
    alert('Camera blocked by browser security on HTTP! Enable chrome://flags/#unsafely-treat-insecure-origin-as-secure for http://192.168.4.1');
  }
}

function processCameraFrame(){
  if(!camRunning) return;
  camCtx.drawImage(vid,0,0,camCv.width,camCv.height);
  const img=camCtx.getImageData(0,0,camCv.width,camCv.height).data;
  let sumX=0, sumY=0, count=0, minX=999, minY=999, maxX=0, maxY=0;

  for(let y=0; y<camCv.height; y+=2){
    for(let x=0; x<camCv.width; x+=2){
      const idx=(y*camCv.width+x)*4;
      const dr=img[idx]-targetRGB[0], dg=img[idx+1]-targetRGB[1], db=img[idx+2]-targetRGB[2];
      if((dr*dr + dg*dg + db*db) < 3800){ // Color match threshold
        sumX+=x; sumY+=y; count++;
        if(x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y;
      }
    }
  }

  if(count > 35){
    const cx=sumX/count, cy=sumY/count;
    // Map camera pixel (cx, cy) to normalized 3D workspace (X, Y)
    const normX = Math.max(0.15, Math.min(0.75, 0.75 - (cy/camCv.height)*0.55));
    const normY = Math.max(-0.65, Math.min(0.65, ((cx/camCv.width)-0.5)*1.3));
    detectedObj = {x:normX, y:normY, area:count};

    camCtx.strokeStyle='#3fb950'; camCtx.lineWidth=2;
    camCtx.strokeRect(minX, minY, maxX-minX, maxY-minY);
    camCtx.fillStyle='#3fb950'; camCtx.font='12px sans-serif';
    camCtx.fillText(`OBJ (${normX.toFixed(2)}, ${normY.toFixed(2)})`, minX, Math.max(12, minY-4));

    if(autoGrabEnabled && !grabBusy){
      executeAutonomousGrab(normX, normY);
    }
  } else {
    detectedObj = null;
  }
  requestAnimationFrame(processCameraFrame);
}

function updateAutoGrabBtn(){
  const b=document.getElementById('btn_autograb');
  b.textContent = autoGrabEnabled ? '🤖 Auto-Detect & Grab: ON' : '🤖 Auto-Detect & Grab: OFF';
  b.style.background = autoGrabEnabled ? '#238636' : '#8957e5';
}
function toggleAutoGrab(){
  if(!camRunning){ alert('Click "Start Webcam" first!'); return; }
  autoGrabEnabled = !autoGrabEnabled;
  updateAutoGrabBtn();
}
function triggerOneGrab(){
  if(!detectedObj){ alert('No object detected in camera view!'); return; }
  executeAutonomousGrab(detectedObj.x, detectedObj.y);
}

// 4-Step Autonomous Pick-and-Place Sequence driven by RL Brain
async function executeAutonomousGrab(ox, oy){
  if(grabBusy) return;
  grabBusy = true;
  document.getElementById('msg').textContent = '🤖 Auto-Grab: 1. Hovering above object...';
  await fetch(`/rl/target?x=${ox.toFixed(3)}&y=${oy.toFixed(3)}&z=0.25&grip=30`);
  await new Promise(r=>setTimeout(r, 1800));

  document.getElementById('msg').textContent = '🤖 Auto-Grab: 2. Descending & Closing Gripper...';
  await fetch(`/rl/target?x=${ox.toFixed(3)}&y=${oy.toFixed(3)}&z=-0.22&grip=105`);
  await new Promise(r=>setTimeout(r, 2000));

  document.getElementById('msg').textContent = '🤖 Auto-Grab: 3. Lifting & Carrying to Drop Zone...';
  await fetch(`/rl/target?x=0.25&y=0.55&z=0.30&grip=105`);
  await new Promise(r=>setTimeout(r, 2000));

  document.getElementById('msg').textContent = '🤖 Auto-Grab: 4. Releasing Object...';
  await fetch(`/rl/target?x=0.25&y=0.55&z=0.05&grip=30`);
  await new Promise(r=>setTimeout(r, 1500));

  await fetch('/home');
  await new Promise(r=>setTimeout(r, 1500));
  grabBusy = false;
  document.getElementById('msg').textContent = '✅ Autonomous Grab Complete!';
}

// ─── 4. VOICE COMMAND CONTROLLER ───
let recognition = null, voiceActive = false;
function toggleVoice(){
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if(!SpeechRec){ alert('Speech Recognition not supported in this browser. Use Chrome or Edge.'); return; }
  if(voiceActive){ voiceActive=false; recognition.stop(); document.getElementById('btn_voice').textContent='Start Voice Mic'; return; }

  recognition = new SpeechRec();
  recognition.continuous = true;
  recognition.lang = 'en-US';
  recognition.onresult = async (ev) => {
    const cmd = ev.results[ev.results.length-1][0].transcript.trim().toLowerCase();
    document.getElementById('voice_heard').textContent = `🗣️ Heard: "${cmd}"`;
    if(cmd.includes('home')) goHome();
    else if(cmd.includes('stop') || cmd.includes('halt')) stopArm();
    else if(cmd.includes('open')) setGripper(30);
    else if(cmd.includes('close') || cmd.includes('grab') && !cmd.includes('auto')) setGripper(105);
    else if(cmd.includes('auto')) { if(!autoGrabEnabled) toggleAutoGrab(); }
    else if(cmd.includes('left')) { tgt[1]=Math.max(-0.8, tgt[1]-0.2); sendTargetXYZ(); }
    else if(cmd.includes('right')) { tgt[1]=Math.min(0.8, tgt[1]+0.2); sendTargetXYZ(); }
    else if(cmd.includes('up')) { document.getElementById('z_sl').value=Math.min(85, Number(document.getElementById('z_sl').value)+20); sendTargetXYZ(); }
    else if(cmd.includes('down')) { document.getElementById('z_sl').value=Math.max(-60, Number(document.getElementById('z_sl').value)-20); sendTargetXYZ(); }
  };
  recognition.onerror = (e) => { document.getElementById('voice_heard').textContent = '⚠️ Mic Error (Enable insecure origin flag in Chrome): ' + e.error; };
  recognition.start();
  voiceActive = true;
  document.getElementById('btn_voice').textContent = '🛑 Stop Voice Mic';
}

// ─── 5. TELEMETRY POLLING ───
setInterval(async()=>{
  try{
    const r=await fetch('/status'); const d=await r.json();
    if(d.mode) document.getElementById('mode_lbl').textContent=d.mode;
    motorsReleased = !!d.released;
    document.getElementById('pwr_lbl').textContent = motorsReleased ? 'RELEASED' : 'POWERED';
    document.getElementById('btn_pwr').textContent = motorsReleased ? 'Attach Motors' : 'Release Motors';
    if(d.ee_xyz) ee=d.ee_xyz; if(d.target_xyz) tgt=d.target_xyz; drawRadar();
    document.getElementById('xyz_lbl').textContent=`EE: (${ee[0].toFixed(2)},${ee[1].toFixed(2)},${ee[2].toFixed(2)}) | Tgt: (${tgt[0].toFixed(2)},${tgt[1].toFixed(2)},${tgt[2].toFixed(2)})`;
    document.getElementById('fault_box').style.display=d.stall_fault?'block':'none';
    if(d.angles){
      d.angles.forEach((a,i)=>{
        const el=document.getElementById('fv_'+i); if(el) el.textContent=a.toFixed(1)+'\u00b0';
      });
    }
  }catch(e){}
}, 350);
drawRadar();
</script></body></html>)rawliteral";

  sendCors(200, "text/html", h);
}

void serviceHomeButton() {
  int reading = digitalRead(HOME_BUTTON_PIN);
  if (reading != lastButtonReading) { lastDebounceTime = millis(); lastButtonReading = reading; }
  if ((millis() - lastDebounceTime) >= BUTTON_DEBOUNCE_MS) {
    if (reading != buttonState) {
      buttonState = reading;
      if (buttonState == LOW && !homingActive) {
        stallFault = false; controlMode = "MANUAL";
        ensureServosAttached(); homingActive = true; beginMove(HOME_ANGLE, 1200);
      }
    }
  }
}

void loadFeedbackCalibration() {
  prefs.begin("robofb", false);
  for (int i = 0; i < 6; i++) {
    String a = "min" + String(i), b = "max" + String(i);
    feedbackMinRaw[i] = prefs.getInt(a.c_str(), DEFAULT_MIN_RAW);
    feedbackMaxRaw[i] = prefs.getInt(b.c_str(), DEFAULT_MAX_RAW);
    jointCalibrated[i] = (abs(feedbackMaxRaw[i] - feedbackMinRaw[i]) >= 100 &&
                         (feedbackMinRaw[i] != DEFAULT_MIN_RAW || feedbackMaxRaw[i] != DEFAULT_MAX_RAW));
    pinMode(FEEDBACK_PINS[i], INPUT);
    analogSetPinAttenuation(FEEDBACK_PINS[i], ADC_11db);
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);
  analogReadResolution(12);
  loadFeedbackCalibration();
  pinMode(HOME_BUTTON_PIN, INPUT_PULLUP);

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  readAllFeedback();
  for (int i = 0; i < 6; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i], PULSE_MIN_US, PULSE_MAX_US);
    float startPos = (jointCalibrated[i] && feedbackValid[i]) ? feedbackAngle[i] : HOME_ANGLE[i];
    writeServoAngle(i, startPos);
    targetAngle[i] = startPos;
    delay(80);
  }
  homingActive = true;
  beginMove(HOME_ANGLE, 1500);

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);
  WiFi.softAPConfig(AP_IP, AP_GATEWAY, AP_SUBNET);
  WiFi.softAP(AP_SSID, AP_PASSWORD, 1, false, 4);

  server.on("/", HTTP_ANY, handleRoot);
  server.on("/status", HTTP_ANY, handleStatus);
  server.on("/ping", HTTP_ANY, handlePing);
  server.on("/move", HTTP_ANY, handleMove);
  server.on("/joint", HTTP_ANY, handleJoint);
  server.on("/home", HTTP_ANY, handleHome);
  server.on("/stop", HTTP_ANY, handleStop);
  server.on("/feedback", HTTP_ANY, handleFeedback);
  server.on("/feedback/calibrate", HTTP_ANY, handleFeedbackCalibrate);
  server.on("/feedback/reset", HTTP_ANY, handleFeedbackReset);
  server.on("/release", HTTP_ANY, handleRelease);
  server.on("/attach", HTTP_ANY, handleAttach);
  server.on("/rl/step", HTTP_ANY, handleRlStep);
  server.on("/rl/mode", HTTP_ANY, handleRlMode);
  server.on("/rl/target", HTTP_ANY, handleRlTarget);

  server.onNotFound([]() {
    if (server.method() == HTTP_OPTIONS) handleOptions();
    else sendCors(404, "text/plain", "NOT_FOUND");
  });

  server.begin();
}

void loop() {
  serviceHomeButton();
  updateMotion();
  serviceFeedback();
  serviceStandaloneRL();
  server.handleClient();
  updateMotion();
}
'''

combined = FIRMWARE_TEMPLATE.replace("__WEIGHTS_PLACEHOLDER__", weights_block)
with open(OUTPUT_INO, "w", encoding="utf-8") as f:
    f.write(combined)

print(f"2. [SUCCESS!] Combined v6.3 code saved to: {OUTPUT_INO}")
subprocess.Popen(["notepad.exe", OUTPUT_INO])