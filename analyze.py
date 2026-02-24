import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ==============================
# CHECK SUMO_HOME
# ==============================
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

# ==============================
# CONFIGURATION  (only edit these)
# ==============================
SUMO_CONFIG     = "simulation.sumocfg"
USE_GUI         = False
MAX_STEPS       = 3600
YELLOW_DURATION = 3


# ══════════════════════════════════════════════════════════════
#  AUTO-DISCOVERY HELPERS
# ══════════════════════════════════════════════════════════════

def discover_incoming_lanes(tls_id):
    controlled_links = traci.trafficlight.getControlledLanes(tls_id)
    seen = set()
    lanes = []
    for lane in controlled_links:
        if lane not in seen and not lane.startswith(":"):
            seen.add(lane)
            lanes.append(lane)
    return lanes


def discover_phases(tls_id):
    logics = traci.trafficlight.getAllProgramLogics(tls_id)
    if not logics:
        raise RuntimeError(f"No program logic found for TLS: {tls_id}")

    logic  = logics[0]
    phases = logic.phases

    green_phases  = {}
    yellow_phases = {}
    phase_indices = {}
    action_idx    = 0

    for i, phase in enumerate(phases):
        state      = phase.state
        has_green  = 'G' in state or 'g' in state
        has_yellow = 'y' in state or 'Y' in state

        if has_green and not has_yellow:
            green_phases[action_idx]  = state
            yellow_state = state.replace('G', 'y').replace('g', 'y')
            yellow_phases[action_idx] = yellow_state
            phase_indices[action_idx] = i
            action_idx += 1

    if not green_phases:
        raise RuntimeError("No green phases found! Check your .net.xml traffic light program.")

    print(f"[ENV] Auto-discovered {len(green_phases)} green phases:")
    for idx, state in green_phases.items():
        print(f"      Action {idx} -> GREEN:  {state}")
        print(f"      Action {idx} -> YELLOW: {yellow_phases[idx]}")

    return green_phases, yellow_phases, phase_indices


# ══════════════════════════════════════════════════════════════
#  SUMO TRAFFIC SIGNAL ENVIRONMENT
# ══════════════════════════════════════════════════════════════

class SumoTrafficEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, use_gui=USE_GUI):
        super().__init__()

        self.use_gui        = use_gui
        self.tls_id         = None
        self.incoming_lanes = []
        self.green_phases   = {}
        self.yellow_phases  = {}
        self.phase_indices  = {}
        self.n_actions      = 0

        self.step_count     = 0
        self.current_phase  = 0
        self.in_yellow      = False
        self.yellow_steps   = 0

        self._init_spaces()

    def _init_spaces(self):
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = ["sumo", "-c", SUMO_CONFIG, "--no-step-log"]
        traci.start(sumo_cmd)
        traci.simulationStep()

        tls_list = traci.trafficlight.getIDList()
        if not tls_list:
            traci.close()
            raise RuntimeError("No traffic lights found in simulation!")

        tls_id = tls_list[0]
        lanes  = discover_incoming_lanes(tls_id)
        green, yellow, pidx = discover_phases(tls_id)
        traci.close()

        self._default_tls_id        = tls_id
        self._default_lanes         = lanes
        self._default_green_phases  = green
        self._default_yellow_phases = yellow
        self._default_phase_indices = pidx
        self._default_n_actions     = len(green)

        n_lanes   = len(lanes)
        n_actions = len(green)
        obs_size  = n_lanes * 3 + n_actions

        print(f"\n[ENV] TLS ID        : {tls_id}")
        print(f"[ENV] Incoming lanes: {n_lanes} -> {lanes}")
        print(f"[ENV] Actions       : {n_actions}")
        print(f"[ENV] Obs size      : {obs_size}\n")

        self.observation_space = spaces.Box(
            low   = np.zeros(obs_size, dtype=np.float32),
            high  = np.ones(obs_size,  dtype=np.float32),
            dtype = np.float32,
        )
        self.action_space = spaces.Discrete(n_actions)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        try:
            traci.close()
        except Exception:
            pass

        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = [
            sumo_binary,
            "-c", SUMO_CONFIG,
            "--no-step-log",
            "--waiting-time-memory", "1000",
        ]
        traci.start(sumo_cmd)

        self.tls_id         = self._default_tls_id
        self.incoming_lanes = self._default_lanes
        self.green_phases   = self._default_green_phases
        self.yellow_phases  = self._default_yellow_phases
        self.phase_indices  = self._default_phase_indices
        self.n_actions      = self._default_n_actions

        self.step_count    = 0
        self.current_phase = 0
        self.in_yellow     = False
        self.yellow_steps  = 0

        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action), f"Invalid action: {action}"

        if action != self.current_phase and not self.in_yellow:
            self._apply_phase(self.current_phase, yellow=True)
            self.in_yellow    = True
            self.yellow_steps = YELLOW_DURATION

        if self.in_yellow:
            self.yellow_steps -= 1
            if self.yellow_steps <= 0:
                self.in_yellow     = False
                self.current_phase = action
                self._apply_phase(self.current_phase, yellow=False)
        else:
            self._apply_phase(action, yellow=False)
            self.current_phase = action

        traci.simulationStep()
        self.step_count += 1

        obs       = self._get_observation()
        reward    = self._compute_reward()
        done      = (self.step_count >= MAX_STEPS or
                     traci.simulation.getMinExpectedNumber() == 0)
        truncated = False

        info = {
            "step"         : self.step_count,
            "phase"        : self.current_phase,
            "total_waiting": self._total_waiting_time(),
            "vehicle_count": traci.vehicle.getIDCount(),
        }

        return obs, reward, done, truncated, info

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    def render(self, mode="human"):
        print(
            f"Step: {self.step_count:4d} | "
            f"Phase: {self.current_phase} | "
            f"Vehicles: {traci.vehicle.getIDCount():3d} | "
            f"Waiting: {self._total_waiting_time():.1f}s"
        )

    def _apply_phase(self, phase_idx, yellow=False):
        try:
            if yellow:
                state = self.yellow_phases.get(phase_idx, self.yellow_phases.get(0, "yyyy"))
            else:
                state = self.green_phases.get(phase_idx, self.green_phases.get(0, "GGGG"))
            traci.trafficlight.setRedYellowGreenState(self.tls_id, state)
        except traci.exceptions.TraCIException:
            try:
                sumo_idx = self.phase_indices.get(phase_idx, phase_idx * 2)
                traci.trafficlight.setPhase(self.tls_id, sumo_idx)
            except Exception:
                pass

    def _get_observation(self):
        features = []
        for lane_id in self.incoming_lanes:
            try:
                length     = traci.lane.getLength(lane_id)
                capacity   = max(length / 7.5, 1.0)
                halted     = traci.lane.getLastStepHaltingNumber(lane_id)
                n_vehs     = traci.lane.getLastStepVehicleNumber(lane_id)
                mean_speed = traci.lane.getLastStepMeanSpeed(lane_id)
                max_speed  = max(traci.lane.getMaxSpeed(lane_id), 1.0)
                queue      = float(np.clip(halted    / capacity, 0.0, 1.0))
                density    = float(np.clip(n_vehs    / capacity, 0.0, 1.0))
                norm_speed = float(np.clip(mean_speed / max_speed, 0.0, 1.0))
            except traci.exceptions.TraCIException:
                queue, density, norm_speed = 0.0, 0.0, 0.0
            features.extend([queue, density, norm_speed])

        phase_onehot = np.zeros(self.n_actions, dtype=np.float32)
        phase_onehot[self.current_phase] = 1.0

        obs = np.array(features, dtype=np.float32)
        obs = np.concatenate([obs, phase_onehot])
        return obs

    def _compute_reward(self):
        total_halted = sum(
            traci.lane.getLastStepHaltingNumber(l)
            for l in self.incoming_lanes
            if self._lane_exists(l)
        )
        total_wait = self._total_waiting_time()
        arrived    = traci.simulation.getArrivedNumber()

        reward = (
            - 0.5  * total_halted
            - 0.01 * total_wait
            + 2.0  * arrived
        )
        return float(reward)

    def _total_waiting_time(self):
        total = 0.0
        for vid in traci.vehicle.getIDList():
            try:
                total += traci.vehicle.getAccumulatedWaitingTime(vid)
            except Exception:
                pass
        return total

    def _lane_exists(self, lane_id):
        try:
            traci.lane.getLength(lane_id)
            return True
        except traci.exceptions.TraCIException:
            return False


# ══════════════════════════════════════════════════════════════
#  TRAIN
# ══════════════════════════════════════════════════════════════

def train():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

    print("=" * 60)
    print("  SUMO Traffic Signal RL - PPO Training")
    print("=" * 60)

    env = SumoTrafficEnv(use_gui=False)

    print("[INFO] Checking environment...")
    check_env(env, warn=True)
    print("[INFO] Environment check passed!\n")

    # Close env's SUMO connection before creating eval_env
    env.close()

    os.makedirs("./models", exist_ok=True)
    os.makedirs("./logs",   exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq   = 10_000,
        save_path   = "./models/",
        name_prefix = "ppo_sumo",
    )

    eval_env = SumoTrafficEnv(use_gui=False)
    eval_env.close()   # close eval_env's init connection too
    env.reset()        # reopen env for actual training
    eval_cb  = EvalCallback(
        eval_env,
        best_model_save_path = "./models/best/",
        log_path             = "./logs/",
        eval_freq            = 10_000,
        n_eval_episodes      = 3,
        deterministic        = True,
        render               = False,
    )

    model = PPO(
        policy          = "MlpPolicy",
        env             = env,
        learning_rate   = 3e-4,
        n_steps         = 2048,
        batch_size      = 64,
        n_epochs        = 10,
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.01,
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        verbose         = 1,
        tensorboard_log = "./tensorboard_logs/",
    )

    print("[INFO] Starting training...\n")
    model.learn(
        total_timesteps = 200_000,
        callback        = [checkpoint_cb, eval_cb],
        progress_bar    = True,
    )

    model.save("./models/ppo_sumo_final")
    print("\n[INFO] Training complete! Model saved -> ./models/ppo_sumo_final")

    env.close()
    eval_env.close()
    return model


# ══════════════════════════════════════════════════════════════
#  EVALUATE
# ══════════════════════════════════════════════════════════════

def evaluate(model_path="./models/ppo_sumo_final", use_gui=True):
    from stable_baselines3 import PPO

    print(f"\n[INFO] Loading model: {model_path}")
    model = PPO.load(model_path)

    env = SumoTrafficEnv(use_gui=use_gui)
    obs, _ = env.reset()

    total_reward = 0.0
    total_waited = 0.0
    steps        = 0
    done         = False

    print("[INFO] Running evaluation...\n")
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(int(action))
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


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SUMO RL Traffic Signal Control")
    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        default="train",
        help="train: PPO training  |  eval: run trained agent in GUI",
    )
    parser.add_argument(
        "--model",
        default="./models/ppo_sumo_final",
        help="Path to saved model (eval mode only)",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        evaluate(model_path=args.model, use_gui=True)