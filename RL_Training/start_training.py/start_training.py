import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

MODEL_PATH = "ppo_roboctrl_v6.zip"
HEADER_PATH = "ppo_policy_weights.h"

# MEASURE YOUR ARM SEGMENTS (in meters) AND UPDATE IF NEEDED:
# [Base-to-Shoulder, Shoulder-to-Elbow, Elbow-to-Wrist, Wrist-to-GripperTip]
ARM_LINK_LENGTHS = [0.08, 0.12, 0.10, 0.06]

class RoboCtrlSim3DEnv(gym.Env):
    """Virtual replica of ROBOCTRL_HOTSPOT.ino v6.1/v6.2 6-DOF Arm."""
    def __init__(self):
        super().__init__()
        # Exact joint limits from your ROBOCTRL_HOTSPOT.ino
        self.min_angles  = np.array([10.0, 10.0, 15.0, 10.0,  5.0,  30.0], dtype=np.float32)
        self.max_angles  = np.array([170.0, 160.0, 165.0, 170.0, 175.0, 120.0], dtype=np.float32)
        self.home_angles = np.array([90.0, 90.0, 90.0, 90.0, 90.0, 30.0], dtype=np.float32)
        self.current_angles = self.home_angles.copy()

        self.link_lengths = ARM_LINK_LENGTHS
        self.max_reach = sum(self.link_lengths[1:])
        self.max_height = sum(self.link_lengths)

        self.max_delta_deg = 5.0
        self.max_steps = 100
        self.step_count = 0
        self.prev_action = np.zeros(6, dtype=np.float32)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)

        self.ee_xyz = np.zeros(3, dtype=np.float32)
        self.target_xyz = np.zeros(3, dtype=np.float32)

    def _fk_3d(self, angles):
        rad = np.radians(angles[:4] - 90.0)
        q_base, q_sh = rad[0], rad[1]
        q_el = rad[1] + rad[2]
        q_wr = rad[1] + rad[2] + rad[3]
        l0, l1, l2, l3 = self.link_lengths

        r = l1 * np.sin(q_sh) + l2 * np.sin(q_el) + l3 * np.sin(q_wr)
        z = l0 + l1 * np.cos(q_sh) + l2 * np.cos(q_el) + l3 * np.cos(q_wr)
        x = r * np.cos(q_base)
        y = r * np.sin(q_base)

        nx = np.clip(x / self.max_reach, -1.0, 1.0)
        ny = np.clip(y / self.max_reach, -1.0, 1.0)
        nz = np.clip((2.0 * (z / self.max_height)) - 1.0, -1.0, 1.0)
        return np.array([nx, ny, nz], dtype=np.float32)

    def _get_obs(self):
        norm_q = 2.0 * (self.current_angles - self.min_angles) / (self.max_angles - self.min_angles) - 1.0
        self.ee_xyz = self._fk_3d(self.current_angles)
        return np.concatenate([norm_q, self.ee_xyz, self.target_xyz]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.prev_action = np.zeros(6, dtype=np.float32)
        noise = self.np_random.uniform(-10.0, 10.0, size=6).astype(np.float32)
        self.current_angles = np.clip(self.home_angles + noise, self.min_angles, self.max_angles)

        # Pick a random reachable 3D point in space
        rand_q = self.np_random.uniform(self.min_angles, self.max_angles)
        self.target_xyz = self._fk_3d(rand_q)
        self.target_xyz[2] = np.clip(self.target_xyz[2], -0.5, 0.85)
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0)

        sm_action = 0.6 * action + 0.4 * self.prev_action
        jerk = float(np.linalg.norm(sm_action - self.prev_action))
        self.prev_action = sm_action.copy()

        self.current_angles = np.clip(
            self.current_angles + sm_action * self.max_delta_deg,
            self.min_angles,
            self.max_angles
        )
        self.current_angles[5] = 30.0 # Keep gripper at 30 deg (open) while moving

        obs = self._get_obs()
        dist = float(np.linalg.norm(self.ee_xyz - self.target_xyz))
        reward = -dist - 0.01 * float(np.linalg.norm(sm_action)) - 0.03 * jerk

        terminated = False
        if dist < 0.07:
            reward += 12.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        return obs, reward, terminated, truncated, {"distance": dist}


def format_1d(name, arr):
    vals = ", ".join(f"{float(x):.7f}f" for x in arr.flatten())
    return f"const float {name}[{len(arr)}] PROGMEM = {{\n  {vals}\n}};\n"

def format_2d(name, arr):
    rows, cols = arr.shape
    lines = ["  {" + ", ".join(f"{float(x):.7f}f" for x in arr[r]) + "}" for r in range(rows)]
    return f"const float {name}[{rows}][{cols}] PROGMEM = {{\n" + ",\n".join(lines) + "\n};\n"

def export_to_header(model):
    policy = model.policy
    w0 = policy.mlp_extractor.policy_net[0].weight.detach().numpy()
    b0 = policy.mlp_extractor.policy_net[0].bias.detach().numpy()
    w1 = policy.mlp_extractor.policy_net[2].weight.detach().numpy()
    b1 = policy.mlp_extractor.policy_net[2].bias.detach().numpy()
    w2 = policy.action_net.weight.detach().numpy()
    b2 = policy.action_net.bias.detach().numpy()

    with open(HEADER_PATH, "w") as f:
        f.write("// Auto-generated PPO Actor Weights for ROBOCTRL_HOTSPOT.ino\n")
        f.write("#pragma once\n#include <Arduino.h>\n#include <math.h>\n\n")
        f.write(f"#define RL_OBS_DIM {w0.shape[1]}\n#define RL_H1_DIM {w0.shape[0]}\n")
        f.write(f"#define RL_H2_DIM {w1.shape[0]}\n#define RL_ACT_DIM {w2.shape[0]}\n\n")
        f.write(format_2d("W0", w0) + "\n" + format_1d("B0", b0) + "\n")
        f.write(format_2d("W1", w1) + "\n" + format_1d("B1", b1) + "\n")
        f.write(format_2d("W2", w2) + "\n" + format_1d("B2", b2) + "\n")
        f.write("""
inline void ppo_predict_action(const float obs[RL_OBS_DIM], float out_action[RL_ACT_DIM]) {
  float h1[RL_H1_DIM];
  float h2[RL_H2_DIM];
  for (int i = 0; i < RL_H1_DIM; i++) {
    float s = B0[i];
    for (int j = 0; j < RL_OBS_DIM; j++) s += W0[i][j] * obs[j];
    h1[i] = tanhf(s);
  }
  for (int i = 0; i < RL_H2_DIM; i++) {
    float s = B1[i];
    for (int j = 0; j < RL_H1_DIM; j++) s += W1[i][j] * h1[j];
    h2[i] = tanhf(s);
  }
  for (int i = 0; i < RL_ACT_DIM; i++) {
    float s = B2[i];
    for (int j = 0; j < RL_H2_DIM; j++) s += W2[i][j] * h2[j];
    out_action[i] = constrain(s, -1.0f, 1.0f);
  }
}
""")
    print(f"\n[SUCCESS] Exported C++ neural network to: {HEADER_PATH}")


if __name__ == "__main__":
    print("=== PHASE 1: Training PPO Agent in 3D Simulation (150,000 steps) ===")
    vec_env = make_vec_env(RoboCtrlSim3DEnv, n_envs=4)
    model = PPO("MlpPolicy", vec_env, learning_rate=3e-4, n_steps=512, batch_size=128, gamma=0.98, verbose=1)

    t0 = time.time()
    model.learn(total_timesteps=150_000)
    print(f"Training completed in {time.time() - t0:.1f} seconds!")

    model.save(MODEL_PATH)
    export_to_header(model)