import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

SUMO_CONFIG     = "simulation.sumocfg"
USE_GUI         = False
MAX_STEPS       = 1000
YELLOW_DURATION = 3

TLS_IDS = ["J00", "J01", "J10", "J11"]

TLS_LANES = {
    "J00": ["w0_J00_0", "w0_J00_1", "n0_J00_0", "n0_J00_1"],
    "J01": ["e0_J01_0", "e0_J01_1", "n1_J01_0", "n1_J01_1"],
    "J10": ["w1_J10_0", "w1_J10_1", "s0_J10_0", "s0_J10_1"],
    "J11": ["e1_J11_0", "e1_J11_1", "s1_J11_0", "s1_J11_1"],
}

GREEN_PHASES  = {
    0: "GGGgrrrrGGGgrrrr",
    1: "rrrrGGGgrrrrGGGg",
}
YELLOW_PHASES = {
    0: "yyyyrrrryyyyrrrr",
    1: "rrrryyyyrrrryyyy",
}

N_TLS       = len(TLS_IDS)
N_ACTIONS   = len(GREEN_PHASES)
N_LANES_PER = 4
OBS_PER_TLS = N_LANES_PER * 3 + N_ACTIONS
OBS_SIZE    = N_TLS * OBS_PER_TLS


class SumoGridEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, use_gui=USE_GUI):
        super().__init__()
        self.use_gui       = use_gui
        self.step_count    = 0
        self.in_yellow     = [False] * N_TLS
        self.yellow_steps  = [0]    * N_TLS
        self.current_phase = [0]    * N_TLS
        self.observation_space = spaces.Box(
            low=np.zeros(OBS_SIZE, dtype=np.float32),
            high=np.ones(OBS_SIZE, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete([N_ACTIONS] * N_TLS)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        try:
            traci.close()
        except Exception:
            pass
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = [sumo_binary, "-c", SUMO_CONFIG, "--no-step-log", "--waiting-time-memory", "1000"]
        traci.start(sumo_cmd)
        self.step_count    = 0
        self.in_yellow     = [False] * N_TLS
        self.yellow_steps  = [0]    * N_TLS
        self.current_phase = [0]    * N_TLS
        return self._get_observation(), {}

    def step(self, actions):
        actions = list(actions)
        for i, tls_id in enumerate(TLS_IDS):
            action = int(actions[i])
            if action != self.current_phase[i] and not self.in_yellow[i]:
                self._apply_phase(tls_id, self.current_phase[i], yellow=True)
                self.in_yellow[i]    = True
                self.yellow_steps[i] = YELLOW_DURATION
            if self.in_yellow[i]:
                self.yellow_steps[i] -= 1
                if self.yellow_steps[i] <= 0:
                    self.in_yellow[i]     = False
                    self.current_phase[i] = action
                    self._apply_phase(tls_id, self.current_phase[i], yellow=False)
            else:
                self._apply_phase(tls_id, action, yellow=False)
                self.current_phase[i] = action
        traci.simulationStep()
        self.step_count += 1
        obs      = self._get_observation()
        reward   = self._compute_reward()
        done     = (self.step_count >= MAX_STEPS or traci.simulation.getMinExpectedNumber() == 0)
        info     = {
            "step": self.step_count,
            "phases": self.current_phase.copy(),
            "total_waiting": self._total_waiting_time(),
            "vehicle_count": traci.vehicle.getIDCount(),
        }
        return obs, reward, done, False, info

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    def render(self, mode="human"):
        phases_str = " | ".join(f"{tls}:Ph{self.current_phase[i]}" for i, tls in enumerate(TLS_IDS))
        print(f"Step: {self.step_count:4d} | {phases_str} | Vehicles: {traci.vehicle.getIDCount():3d} | Waiting: {self._total_waiting_time():.1f}s")

    def _apply_phase(self, tls_id, phase_idx, yellow=False):
        try:
            state = (YELLOW_PHASES if yellow else GREEN_PHASES).get(phase_idx)
            traci.trafficlight.setRedYellowGreenState(tls_id, state)
        except traci.exceptions.TraCIException:
            try:
                traci.trafficlight.setPhase(tls_id, phase_idx * 2)
            except Exception:
                pass

    def _get_observation(self):
        obs = []
        for i, tls_id in enumerate(TLS_IDS):
            for lane_id in TLS_LANES[tls_id]:
                try:
                    length     = traci.lane.getLength(lane_id)
                    capacity   = max(length / 7.5, 1.0)
                    halted     = traci.lane.getLastStepHaltingNumber(lane_id)
                    n_vehs     = traci.lane.getLastStepVehicleNumber(lane_id)
                    mean_speed = traci.lane.getLastStepMeanSpeed(lane_id)
                    max_speed  = max(traci.lane.getMaxSpeed(lane_id), 1.0)
                    queue      = float(np.clip(halted     / capacity, 0.0, 1.0))
                    density    = float(np.clip(n_vehs     / capacity, 0.0, 1.0))
                    norm_speed = float(np.clip(mean_speed / max_speed, 0.0, 1.0))
                except traci.exceptions.TraCIException:
                    queue, density, norm_speed = 0.0, 0.0, 0.0
                obs.extend([queue, density, norm_speed])
            phase_onehot = np.zeros(N_ACTIONS, dtype=np.float32)
            phase_onehot[self.current_phase[i]] = 1.0
            obs.extend(phase_onehot.tolist())
        return np.array(obs, dtype=np.float32)

    def _compute_reward(self):
        total_halted = 0
        for tls_id in TLS_IDS:
            for lane in TLS_LANES[tls_id]:
                try:
                    total_halted += traci.lane.getLastStepHaltingNumber(lane)
                except Exception:
                    pass
        total_wait = self._total_waiting_time()
        arrived    = traci.simulation.getArrivedNumber()
        return float(-0.5 * total_halted - 0.01 * total_wait + 2.0 * arrived)

    def _total_waiting_time(self):
        total = 0.0
        for vid in traci.vehicle.getIDList():
            try:
                total += traci.vehicle.getAccumulatedWaitingTime(vid)
            except Exception:
                pass
        return total


def train():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.callbacks import CheckpointCallback

    print("=" * 60)
    print("  SUMO 2x2 Grid RL - PPO Training")
    print("=" * 60)

    env = SumoGridEnv(use_gui=False)
    print("[INFO] Checking environment...")
    check_env(env, warn=True)
    print("[INFO] Environment check passed!\n")
    env.close()

    os.makedirs("./grid_models", exist_ok=True)
    os.makedirs("./grid_logs",   exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=10_000,
        save_path="./grid_models/",
        name_prefix="ppo_grid",
    )

    env.reset()

    # Continue from existing model OR start fresh
    existing_model = "./grid_models/ppo_grid_final.zip"
    if os.path.exists(existing_model):
        print("[INFO] Found existing model — continuing training...\n")
        model = PPO.load("./grid_models/ppo_grid_final", env=env)
        model.ent_coef      = 0.05
        model.learning_rate = 3e-4
    else:
        print("[INFO] No existing model — starting fresh...\n")
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.05,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log="./grid_tensorboard/",
        )

    print("[INFO] Starting training...\n")
    model.learn(
        total_timesteps=200_000,
        callback=[checkpoint_cb],
        progress_bar=True,
        reset_num_timesteps=False,
    )

    model.save("./grid_models/ppo_grid_final")
    print("\n[INFO] Training complete! Model saved -> ./grid_models/ppo_grid_final")
    env.close()
    return model


def evaluate(model_path="./grid_models/ppo_grid_final", use_gui=True):
    from stable_baselines3 import PPO

    print(f"\n[INFO] Loading model: {model_path}")
    model = PPO.load(model_path)

    env = SumoGridEnv(use_gui=use_gui)
    obs, _ = env.reset()

    total_reward = 0.0
    total_waited = 0.0
    steps        = 0
    done         = False

    print("[INFO] Running evaluation...\n")
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        total_waited += info["total_waiting"]
        steps        += 1
        if steps % 100 == 0:
            env.render()

    print("\n" + "=" * 50)
    print(f"  Steps            : {steps}")
    print(f"  Total reward     : {total_reward:.2f}")
    print(f"  Avg waiting/step : {total_waited / max(steps, 1):.2f}s")
    print("=" * 50)
    env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SUMO 2x2 Grid RL")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--model", default="./grid_models/ppo_grid_final")
    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        evaluate(model_path=args.model, use_gui=True)