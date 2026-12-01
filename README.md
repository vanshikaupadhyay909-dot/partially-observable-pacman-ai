# Partially Observable Pac-Man AI Agent

An intelligent Pac-Man simulation and AI research platform powered by a **Partially Observable AI Agent** using **Bayesian belief-state tracking**, **risk-aware A\* pathfinding**, **autonomous decision-making**, and an optional **Q-learning reinforcement learning policy**.

---

## Project Overview

In classical Pac-Man AI demos, agents often cheat by reading the global coordinates of every ghost and wall on the map. In contrast, this project models Pac-Man as a **Partially Observable Markov Decision Process (POMDP)** agent operating under strict perceptual constraints:

- The agent only perceives tiles, pellets, walls, and ghosts inside a **limited observation radius** (`4` tiles by default) with **wall line-of-sight (LOS) occlusion**.
- Hidden ghosts outside the visible field of view are **never exposed** to the AI agent.
- The agent incrementally builds an internal memory of explored cells, known walls, and observed pellets, maintains **Bayesian probability grids** over unseen ghost locations, and computes safe, adaptive routes in real time.

---

## Features

- **Autonomous Pac-Man Gameplay**: Plays complete games independently from spawn to victory or game-over.
- **Strict Partial Observability**: Sensor isolation ensures only visible cells and visible ghosts inside the active FOV reach the agent.
- **Limited Vision System**: Configurable Manhattan vision radius (`2–7` tiles) with raycast Line-of-Sight wall occlusion.
- **Bayesian Belief-State Estimation**: Hidden Markov Model (HMM) forward filtering (`prediction + negative/positive observation likelihood`) across all 4 ghosts.
- **Hidden Ghost Position Prediction**: Diffused short-horizon danger maps and Maximum A Posteriori (MAP) estimated coordinates with live confidence percentages.
- **Risk-Aware A\* Pathfinding**: Multi-goal A\* over discovered paths and frontier cells minimizing `steps + danger_weight * belief_danger[r, c]`, plus escape-corridor branching analysis.
- **Intelligent Decision-Making**: Hierarchical strategy selection across threat evasion, power-pellet counterplay, frightened-ghost hunting, safe pellet collection, and frontier exploration (with optional tabular Q-learning).
- **Interactive AI Dashboard**: Modern futuristic laboratory interface with multi-page navigation (`Overview`, `Game Simulation`, `AI Brain`, `Belief State`, `Path Planning`, `Performance Analytics`, `Settings`, `About Project`).
- **Real-Time AI Decision Visualization**: Live 6-stage cognitive pipeline, timestamped decision event log, interactive belief-state heatmap with history scrubber, and animated A\* search/route overlays.
- **Performance Analytics**: Real session metrics, 4-algorithm comparison benchmarks (`Random`, `A* Only`, `POMDP AI`, `POMDP+QL`), and automated 4-panel Matplotlib exports.
- **Manual and Autonomous Game Modes**: Seamless live switching between Manual Human Control (`Arrow Keys` / `WASD`) and Autonomous AI Mode, with stereo/mono synthesized arcade sound effects.

---

## Technology Stack

- **Python 3.11+**
- **Pygame** (`pygame>=2.5.0`) — Real-time rendering, multi-page AI lab UI, input handling, and synthesized audio
- **NumPy** (`numpy>=1.24.0`) — Vectorized Bayesian probability grids, danger maps, and audio waveform synthesis
- **Matplotlib** (`matplotlib>=3.7.0`) — Automated 4-panel performance analytics chart generation

---

## Installation Instructions

```bash
git clone https://github.com/vanshikaupadhyay909-dot/partially-observable-pacman-ai.git

cd partially-observable-pacman-ai

python -m venv venv
```

**Windows (PowerShell / CMD):**

```powershell
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Install dependencies:**

```bash
pip install -r requirements.txt
```

**Run the application:**

```bash
python main.py
```

### Additional Launch Options

```bash
# Start directly on the Game Simulation page in AI or Human mode
python main.py --page simulation --mode ai
python main.py --page simulation --mode human

# Enable Q-Learning with a custom observation radius
python main.py --mode ai --q-learning --radius 5

# Run a 5-game headless AI benchmark and export Matplotlib graphs
python main.py --benchmark 5
```

---

## AI Architecture

The agent executes a six-stage partially observable cognitive loop on every decision step:

1. **Environment Observation (`game.py -> _build_observation`)**  
   Builds an `Observation` containing only tiles within `observation_radius` not occluded by walls. Ghosts outside `visible_cells` are excluded.
2. **Belief-State Update (`belief_state.py -> BeliefStateTracker`)**  
   Propagates each ghost's spatial probability grid $b_g(r, c)$ across adjacent non-wall corridors (Markov transition), then applies Bayesian observation likelihoods—collapsing to `1.0` when observed or suppressing visible empty cells (`FALSE_NEGATIVE_RATE`) and renormalizing when unobserved.
3. **Ghost Position Estimation (`belief_state.py`)**  
   Computes the combined ghost presence $1 - \prod_g (1 - b_g)$, diffuses 1-step and 2-step risk into `danger_map`, and extracts MAP estimated coordinates and confidence levels for hidden ghosts.
4. **Path Planning (`pathfinding.py -> AStarPathfinder`)**  
   Runs multi-goal risk-aware A\* over discovered pellets or unexplored frontier cells, penalizing high-danger belief regions and counting safe escape corridors (`count_escape_routes`).
5. **Action Selection (`ai_agent.py`, `q_learning.py`)**  
   Selects the optimal direction via hierarchical safety/objective evaluation (evasion → power hunt → safe pellet A\* → frontier exploration), optionally refined by tabular Q-learning.
6. **Environment Feedback (`q_learning.py`, `analytics.py`)**  
   Processes pellet, power-pellet, ghost-eat, collision, and proximity rewards (`+10`, `+50`, `+100`, `-200`, `+2`, `-20`) and logs real telemetry for live dashboard and Matplotlib analytics.

---

## Project Structure

```text
partially-observable-pacman-ai/
├── assets/
│   └── screenshots/          # Application screenshots for documentation
├── main.py                   # CLI & application entry point
├── config.py                 # Grid dimensions, theme, speeds, AI & RL hyperparameters
├── maze.py                   # 21x21 classic Pac-Man maze, pellets, tunnels, topology
├── pacman.py                 # Pac-Man entity, smooth sub-tile movement & animations
├── ghosts.py                 # 4 autonomous ghosts (Blinky, Pinky, Inky, Clyde)
├── ai_agent.py               # Observation dataclass & PartiallyObservableAIAgent
├── belief_state.py           # Bayesian HMM belief filter & diffused danger map
├── pathfinding.py            # Risk-aware multi-goal A* & escape route analyzer
├── q_learning.py             # Modular tabular Q-learning reinforcement learning layer
├── dashboard.py              # Standalone compact AI observation dashboard component
├── analytics.py              # Session metrics, algorithm comparison & Matplotlib charts
├── game.py                   # Pygame simulation loop, partial sensor, audio & UI shell
├── ui_theme.py               # Futuristic AI lab theme, vector icons & reusable widgets
├── ui_page_simulation.py     # Two-column Game Simulation & AI Control Center view
├── ui_pages_ai.py            # AI Brain, Belief State Heatmap & Path Planning views
├── ui_page_analytics.py      # Interactive Performance Analytics & Algorithm Comparison
├── ui_pages_info.py          # Overview Dashboard, Settings & About Project views
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
```

---

## Screenshots

### Main Dashboard (Overview)
![Main Dashboard](assets/screenshots/overview_dashboard.png)

### Pac-Man Gameplay & AI Control Center
![Pac-Man Gameplay](assets/screenshots/pacman_gameplay.png)

### AI Brain Visualization
![AI Brain Visualization](assets/screenshots/ai_brain.png)

### Belief-State Heatmap
![Belief-State Heatmap](assets/screenshots/belief_state_heatmap.png)

### Path Planning Visualization
![Path Planning Visualization](assets/screenshots/path_planning.png)

### Performance Analytics
![Performance Analytics](assets/screenshots/performance_analytics.png)

---

## Future Improvements

- **Approximate POMDP Planners**: Monte Carlo Tree Search over Belief States (POMCP) for multi-step lookahead under uncertainty.
- **Deep Reinforcement Learning**: Replace tabular Q-learning with Deep Q-Networks (DQN) or PPO operating on belief-tensor inputs.
- **Cooperative Multi-Agent Ghost AI**: Coordinated ghost encirclement strategies with shared communication constraints.
- **Curriculum & Custom Maze Editor**: Procedural maze generation and difficulty scaling for robustness benchmarking.

---

## Contributors

- **Vanshika Upadhyay** ([@vanshikaupadhyay909-dot](https://github.com/vanshikaupadhyay909-dot))
