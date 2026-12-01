# Partially Observable Pac-Man AI Agent

An intelligent Pac-Man game and AI research platform powered by a **Partially Observable AI Agent** using **POMDP concepts**, **Bayesian belief-state tracking**, **autonomous pathfinding**, **ghost prediction**, and **intelligent decision-making**.

---

## Project Overview

A **Partially Observable AI Agent** operates in an environment where it cannot see the complete game state at once. Unlike full-information Pac-Man bots that read exact global ghost coordinates, this agent perceives only a local neighborhood around Pac-Man bounded by a limited vision radius and wall line-of-sight (LOS) occlusion.

To play effectively under incomplete information, the agent:
- Maintains an incremental memory of explored corridors, walls, and observed pellets.
- Tracks probability distributions (**belief states**) over where hidden ghosts may be located.
- Uses **Bayesian inference** to update those belief states whenever new observations arrive.
- Plans risk-aware **A\* routes** toward pellets and unexplored frontiers while avoiding high-danger corridors.

---

## Key Features

- **Classic Pac-Man Gameplay**: Symmetric 21×21 maze with wraparound tunnels, 204 pellets (including 4 power pellets), 4 distinct ghosts, lives, score tracking, and synthesized retro sound effects.
- **Autonomous AI Gameplay**: Plays full games independently without accessing hidden ghost positions.
- **Human-Controlled Gameplay**: Smooth keyboard control (`Arrow Keys` / `WASD`) with live partial-observability visualization.
- **Partial Observation & Limited Vision**: Configurable vision radius (`2–7` tiles) with raycast Line-of-Sight wall occlusion.
- **Belief-State Tracking & Bayesian Ghost Estimation**: Per-ghost HMM forward filtering producing diffused danger heatmaps and MAP hidden ghost estimates.
- **A\* Pathfinding & Intelligent Ghost Avoidance**: Multi-goal risk-aware A\* combined with escape-corridor evaluation and power-pellet counterplay.
- **Optional Q-Learning Policy**: Modular reinforcement learning layer using belief-derived state features and reward shaping.
- **AI Decision-Making Dashboard & Real-Time Observation Visualization**: Multi-page futuristic UI (`Overview`, `Game Simulation`, `AI Brain`, `Belief State`, `Path Planning`, `Performance Analytics`, `Settings`, `About Project`).
- **Performance Analytics**: Real game score, survival statistics, 4-algorithm comparison benchmarks, and 4-panel Matplotlib charts.

---

## Technology Stack

- **Python 3.11+**
- **Pygame** (`pygame>=2.5.0`) — Game loop, multi-page AI dashboard, interactive controls, and stereo/mono audio synthesis
- **NumPy** (`numpy>=1.24.0`) — Bayesian probability grids, danger-map computations, and waveform synthesis
- **Matplotlib** (`matplotlib>=3.7.0`) — Automated performance analytics visualization

---

## Installation Guide

```powershell
git clone https://github.com/vanshikaupadhyay909-dot/partially-observable-pacman-ai.git

cd partially-observable-pacman-ai

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

python main.py
```

### Additional CLI Options

```powershell
# Launch directly into Game Simulation in AI or Human mode
python main.py --page simulation --mode ai
python main.py --page simulation --mode human

# Enable optional Q-Learning with custom observation radius
python main.py --mode ai --q-learning --radius 5

# Run a 5-game headless AI evaluation benchmark and export Matplotlib graphs
python main.py --benchmark 5
```

---

## Project Architecture

1. **Game Environment (`maze.py`, `pacman.py`, `ghosts.py`, `game.py`)**  
   Simulates the 21×21 maze, pellet consumption, power-pellet frightened states, smooth sub-tile movement, and four autonomous ghost personalities (Blinky, Pinky, Inky, Clyde).
2. **Observation System (`game.py -> _build_observation`)**  
   Enforces strict partial observability by constructing an `Observation` containing only tiles, pellets, walls, and ghosts inside Pac-Man's active line-of-sight FOV.
3. **Belief-State Estimation (`belief_state.py`)**  
   Maintains a 21×21 probability grid for each ghost and propagates probability mass across valid corridors during movement.
4. **Bayesian Inference (`belief_state.py -> BeliefStateTracker.update`)**  
   Applies Bayes' rule at every observation tick: observed ghosts collapse belief to `1.0`, while empty visible cells suppress probability mass (`FALSE_NEGATIVE_RATE`) and renormalize across unobserved regions.
5. **Path Planning (`pathfinding.py -> AStarPathfinder`)**  
   Executes multi-goal risk-aware A\* minimizing `steps + danger_weight * danger_map[r, c]` over discovered pellets or unexplored frontier cells, alongside escape-route branching counts.
6. **Action Selection (`ai_agent.py`, `q_learning.py`)**  
   Combines hierarchical decision rules (threat evasion, frightened-ghost hunt, safe pellet A\*, frontier exploration) with optional tabular Q-learning and emits real-time reasoning strings.
7. **Performance Evaluation (`analytics.py`, `ui_page_analytics.py`)**  
   Records per-game score, pellets, survival time, exploration %, decision latency, and ghost evasions, enabling live Human vs AI and multi-algorithm comparisons (`Random`, `A* Only`, `POMDP AI`, `POMDP+QL`).

---

## Folder Structure

```text
partially-observable-pacman-ai/
├── assets/
│   └── screenshots/          # Real application screenshots
├── main.py                   # Entry point & CLI options
├── config.py                 # Maze layout sizing, UI palette, AI & RL constants
├── maze.py                   # 21x21 maze topology, pellets & tunnels
├── pacman.py                 # Pac-Man character & animation
├── ghosts.py                 # 4 autonomous ghost behaviors
├── ai_agent.py               # Partially Observable AI Agent & telemetry
├── belief_state.py           # Bayesian HMM belief filter & danger map
├── pathfinding.py            # Risk-aware A* & escape corridor analysis
├── q_learning.py             # Modular tabular Q-learning agent
├── dashboard.py              # Compact AI observation dashboard module
├── analytics.py              # Metrics tracker & Matplotlib chart generator
├── game.py                   # Pygame simulation loop, sensor, audio & UI shell
├── ui_theme.py               # UI theme, vector icons & reusable widgets
├── ui_page_simulation.py     # Game Simulation & AI Control Center view
├── ui_pages_ai.py            # AI Brain, Belief State & Path Planning views
├── ui_page_analytics.py      # Performance Analytics & Benchmark view
├── ui_pages_info.py          # Overview, Settings & About Project views
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore configuration
└── README.md                 # Project documentation
```

---

## Screenshots

### Main Game Screen & Overview
![Main Game Screen](assets/screenshots/overview_dashboard.png)

### AI Dashboard & Gameplay
![AI Dashboard & Gameplay](assets/screenshots/pacman_gameplay.png)

### AI Decision-Making (AI Brain Pipeline)
![AI Decision-Making](assets/screenshots/ai_brain.png)

### Belief-State Heatmap
![Belief-State Heatmap](assets/screenshots/belief_state_heatmap.png)

### Path Planning Visualization
![Path Planning Visualization](assets/screenshots/path_planning.png)

### Performance Analytics
![Performance Analytics](assets/screenshots/performance_analytics.png)

---

## Future Scope

- **Advanced POMDP Solvers**: Implement POMCP (Monte Carlo Tree Search over belief states) for deeper multi-step lookahead under uncertainty.
- **Deep Reinforcement Learning**: Scale beyond tabular Q-learning using Deep Q-Networks (DQN) or Actor-Critic architectures fed with belief-state tensors.
- **Improved Ghost Prediction**: Incorporate learned transition models conditioned on Pac-Man's inferred heading instead of uniform random-walk priors.

---

## Contributors

- **Vanshika Upadhyay** ([@vanshikaupadhyay909-dot](https://github.com/vanshikaupadhyay909-dot))
