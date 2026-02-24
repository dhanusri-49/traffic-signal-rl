# 🚦 Traffic Signal Control using Reinforcement Learning

> An AI-powered traffic signal control system built with SUMO simulation and PPO Reinforcement Learning that reduces vehicle waiting time by up to **92.2%** compared to fixed-timer signals.

---

## 📊 Results

| Scenario | Fixed-Timer Wait | RL Agent Wait | Improvement |
|:---|:---:|:---:|:---:|
| Single Intersection | 328.79s | 25.58s | **92.2% ✅** |
| 2x2 Grid Network | 209.00s | 40.57s | **80.6% ✅** |

---

## 🧠 How It Works

```
SUMO Simulation
      ↓
   TraCI (Python-SUMO bridge)
      ↓
 Gymnasium Environment
  • State  → queue length, density, speed per lane
  • Action → which phase to activate (green/red)
  • Reward → penalise waiting, reward throughput
      ↓
   PPO Agent (Stable-Baselines3)
      ↓
 Trained Model → controls real traffic lights
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|:---|:---|
| SUMO | Urban traffic simulation |
| TraCI | Python ↔ SUMO interface |
| Stable-Baselines3 | PPO reinforcement learning |
| Gymnasium | RL environment wrapper |
| Matplotlib | Results visualisation |
| Python 3.13 | Core language |

---

## 📁 Project Structure

```
traffic-signal-rl/
│
├── 📄 analyze.py           # Single intersection — RL env + PPO training
├── 📄 grid_analyze.py      # 2x2 Grid — RL env + PPO training
├── 📄 baseline.py          # Fixed-timer baseline comparison
├── 📄 discover.py          # SUMO network discovery helper
├── 📄 plot_results.py      # Training & results graphs
│
├── 🗺️ map.nod.xml          # Network nodes (intersections)
├── 🗺️ map.edge.xml         # Network edges (roads)
├── 🗺️ map.rou.xml          # Vehicle routes & flows
└── ⚙️ simulation.sumocfg   # SUMO simulation config
```

---

## 🚀 Setup & Installation

### 1. Install SUMO
Download from [sumo.dlr.de](https://sumo.dlr.de) and set environment variable:
```bash
setx SUMO_HOME "C:\Program Files (x86)\Eclipse\Sumo"
```

### 2. Install Python dependencies
```bash
pip install stable-baselines3[extra] gymnasium numpy matplotlib
```

### 3. Build the network
```bash
netconvert --node-files=map.nod.xml --edge-files=map.edge.xml --output-file=map.net.xml --no-turnarounds --tls.default-type actuated
```

---

## ▶️ How to Run

### Single Intersection
```bash
# Train the agent
python analyze.py --mode train

# Evaluate in SUMO GUI
python analyze.py --mode eval --model ./models/best/best_model
```

### 2x2 Grid Network
```bash
# Train the agent
python grid_analyze.py --mode train

# Evaluate in SUMO GUI
python grid_analyze.py --mode eval
```

### Baseline Comparison
```bash
python baseline.py
```

### Generate Results Graph
```bash
python plot_results.py
```

---

## 📈 Training Progress (Single Intersection)

```
Timestep       0  →  Reward: -13,600   (random agent)
Timestep  50,000  →  Reward:  -2,600   (learning)
Timestep 100,000  →  Reward:    -952   (improving)
Timestep 150,000  →  Reward:     -88   (near convergence)
Timestep 180,000  →  Reward:   +194    (best model ⭐)
Timestep 200,000  →  Reward:     +10   (final model)
```

---

## 🗺️ Network Layouts

### Single Intersection
```
        North
          |
West ── Center ── East
          |
        South
```

### 2x2 Grid
```
      North0    North1
        |           |
West0 - J00 ----- J01 - East0
              |           |
West1 - J10 ----- J11 - East1
        |           |
      South0    South1
```

## 👤 Author

**Dhanusri**
GitHub: [@dhanusri-49](https://github.com/dhanusri-49)

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).
