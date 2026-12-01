"""Partially Observable Autonomous AI Agent for Pac-Man."""

from __future__ import annotations

from datetime import datetime
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from belief_state import BeliefStateTracker, EstimatedGhost
from config import (
    CRITICAL_DANGER_THRESHOLD,
    DANGER_COST_WEIGHT,
    HIGH_DANGER_THRESHOLD,
    AIConfig,
)
from maze import DIRECTIONS, OPPOSITE_DIR, Coord
from pathfinding import AStarPathfinder
from q_learning import QLearningAgent, StateTuple


@dataclass
class Observation:
    """Strictly partial observation exposed to the AI agent.

    Hidden ghosts outside `visible_cells` and unexplored map tiles are NOT included.
    """
    pacman_pos: Coord
    pacman_dir: str
    visible_cells: Set[Coord]
    visible_walls: Set[Coord]
    visible_paths: Set[Coord]
    visible_pellets: Set[Coord]
    visible_power_pellets: Set[Coord]
    visible_ghosts: List[Tuple[str, Coord, bool, bool]]  # (id, pos, frightened, eaten)
    lives: int
    score: int
    power_timer: float
    ate_pellet: bool = False
    ate_power_pellet: bool = False
    ate_ghost_count: int = 0
    died: bool = False


@dataclass
class AIDecisionDebug:
    """Snapshot of the AI's internal state for the dashboard and analytics."""
    selected_action: str = "LEFT"
    next_planned_action: str = "LEFT"
    decision_strategy: str = "Initializing"
    explanation: str = "Initializing partial observation sensors..."
    target_cell: Optional[Coord] = None
    planned_path: List[Coord] = field(default_factory=list)
    planned_path_cost: float = 0.0
    alternative_path: List[Coord] = field(default_factory=list)
    alternative_cost: float = float("inf")
    astar_explored: Set[Coord] = field(default_factory=set)
    visible_cells: Set[Coord] = field(default_factory=set)
    explored_cells: Set[Coord] = field(default_factory=set)
    known_walls: Set[Coord] = field(default_factory=set)
    known_pellets: Set[Coord] = field(default_factory=set)
    visible_ghosts: List[Tuple[str, Coord, bool, bool]] = field(default_factory=list)
    estimated_ghosts: List[EstimatedGhost] = field(default_factory=list)
    danger_map: Optional[np.ndarray] = None
    combined_presence: Optional[np.ndarray] = None
    decision_time_ms: float = 0.0
    escape_routes: int = 0
    exploration_pct: float = 0.0
    successful_evasions: int = 0
    q_last_reward: float = 0.0
    estimated_danger: float = 0.0
    confidence: float = 1.0
    visible_object_count: int = 0
    observed_pellet_count: int = 0
    stage_metrics: Dict[str, str] = field(default_factory=dict)
    active_stage: str = "Observation"


@dataclass
class BeliefHistoryEntry:
    """Historical snapshot of real belief state & observations for timeline inspection."""
    step: int
    timestamp: str
    pacman_pos: Coord
    visible_cells: Set[Coord]
    explored_cells: Set[Coord]
    danger_map: np.ndarray
    estimated_ghosts: List[EstimatedGhost]
    visible_ghosts: List[Tuple[str, Coord, bool, bool]]
    explanation: str


class PartiallyObservableAIAgent:
    """Autonomous Pac-Man AI using Bayesian belief state, risk-aware A*, and optional Q-learning."""

    def __init__(
        self,
        rows: int,
        cols: int,
        tunnel_row: int,
        ai_config: AIConfig,
        total_walkable_hint: int = 213,
        q_table_path: Optional[str] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.tunnel_row = tunnel_row
        self.ai_config = ai_config
        self.total_walkable_hint = max(1, total_walkable_hint)

        self.belief_tracker = BeliefStateTracker(rows, cols, tunnel_row)
        self.pathfinder = AStarPathfinder(rows, cols, tunnel_row)
        self.q_agent = QLearningAgent(q_table_path=q_table_path)

        # Agent's persistent partial map memory
        self.explored_cells: Set[Coord] = set()
        self.known_walls: Set[Coord] = set()
        self.known_pellets: Set[Coord] = set()
        self.known_power_pellets: Set[Coord] = set()
        self.visit_counts: Dict[Coord, int] = {}

        # Tracking & analytics
        self.last_pos: Optional[Coord] = None
        self.last_target: Optional[Coord] = None
        self.last_target_dist: Optional[int] = None
        self.prev_ql_state: Optional[StateTuple] = None
        self.prev_ql_action: Optional[str] = None

        self.decision_times_ms: List[float] = []
        self.successful_evasions: int = 0
        self._in_danger_streak: bool = False
        self._danger_cooldown: int = 0

        self.step_counter: int = 0
        self.decision_log: Deque[Tuple[str, str, str]] = deque(maxlen=80)
        self.belief_history: Deque[BeliefHistoryEntry] = deque(maxlen=60)
        self._last_logged_expl: str = ""
        self._last_logged_vis_ghosts: Set[str] = set()
        self._rng = random.Random()

        self.debug = AIDecisionDebug()

    def _log_event(self, message: str, level: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.decision_log.append((ts, message, level))

    def reset_game(self) -> None:
        """Reset episode memory and beliefs for a brand-new game."""
        self.belief_tracker.reset()
        self.explored_cells.clear()
        self.known_walls.clear()
        self.known_pellets.clear()
        self.known_power_pellets.clear()
        self.visit_counts.clear()

        self.last_pos = None
        self.last_target = None
        self.last_target_dist = None
        self.prev_ql_state = None
        self.prev_ql_action = None
        self.q_agent.reset_episode()

        self.decision_times_ms.clear()
        self.successful_evasions = 0
        self._in_danger_streak = False
        self._danger_cooldown = 0
        self.step_counter = 0
        self.decision_log.clear()
        self.belief_history.clear()
        self._last_logged_expl = ""
        self._last_logged_vis_ghosts = set()
        self.debug = AIDecisionDebug()
        self._log_event("AI simulation initialized under partial observability.", "info")

    def notify_respawn(self) -> None:
        """Reset short-term belief spike after losing a life."""
        self.belief_tracker.reset()
        self.prev_ql_state = None
        self.prev_ql_action = None
        self._in_danger_streak = False

    def _update_memory(self, obs: Observation) -> None:
        """Update explored map, walls, and pellet memory solely from Observation."""
        self.known_walls.update(obs.visible_walls)
        self.explored_cells.update(obs.visible_paths)
        self.explored_cells.add(obs.pacman_pos)

        # Update pellet memory in currently visible cells
        for cell in obs.visible_cells:
            if cell in obs.visible_pellets:
                self.known_pellets.add(cell)
            else:
                self.known_pellets.discard(cell)

            if cell in obs.visible_power_pellets:
                self.known_power_pellets.add(cell)
            else:
                self.known_power_pellets.discard(cell)

        # Ensure current tile pellet is marked collected
        self.known_pellets.discard(obs.pacman_pos)
        self.known_power_pellets.discard(obs.pacman_pos)

        if obs.pacman_pos != self.last_pos:
            self.visit_counts[obs.pacman_pos] = self.visit_counts.get(obs.pacman_pos, 0) + 1

    def _compute_ablation_danger_map(self, obs: Observation) -> np.ndarray:
        """Fallback danger map when Belief State tracking is disabled."""
        dmap = np.zeros((self.rows, self.cols), dtype=np.float64)
        for _, g_pos, fright, eaten in obs.visible_ghosts:
            if eaten or (fright and obs.power_timer > 1.2):
                continue
            for r in range(self.rows):
                for c in range(self.cols):
                    if (r, c) in self.known_walls:
                        continue
                    dist = self.pathfinder.manhattan((r, c), g_pos)
                    if dist == 0:
                        dmap[r, c] = 1.0
                    elif dist == 1:
                        dmap[r, c] = max(dmap[r, c], 0.75)
                    elif dist == 2:
                        dmap[r, c] = max(dmap[r, c], 0.45)
        return dmap

    def _build_ql_state(
        self,
        pos: Coord,
        target: Optional[Coord],
        danger_map: np.ndarray,
        power_timer: float,
        escape_routes: int,
    ) -> StateTuple:
        target_dir = "NONE"
        if target is not None and target != pos:
            dr = target[0] - pos[0]
            dc = target[1] - pos[1]
            if pos[0] == self.tunnel_row and abs(dc) > self.cols // 2:
                dc = -1 if dc > 0 else 1
            if abs(dr) >= abs(dc):
                target_dir = "DOWN" if dr > 0 else "UP"
            else:
                target_dir = "RIGHT" if dc > 0 else "LEFT"

        quad: List[int] = []
        for d_name in ("UP", "DOWN", "LEFT", "RIGHT"):
            dr, dc = DIRECTIONS[d_name]
            nr = pos[0] + dr
            nc = (pos[1] + dc) % self.cols if nr == self.tunnel_row else pos[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.known_walls:
                quad.append(self.q_agent.danger_bucket(float(danger_map[nr, nc])))
            else:
                quad.append(2)

        powered = 1 if power_timer > 1.0 else 0
        esc_bucket = 0 if escape_routes <= 2 else (1 if escape_routes <= 5 else 2)
        return (target_dir, (quad[0], quad[1], quad[2], quad[3]), powered, esc_bucket)

    def _get_frontier_cells(self) -> Set[Coord]:
        """Unexplored cells adjacent to known walkable explored cells."""
        frontier: Set[Coord] = set()
        for cell in self.explored_cells:
            for _, nxt in self.pathfinder.get_known_neighbors(cell, self.known_walls):
                if nxt not in self.explored_cells and nxt not in self.known_walls:
                    frontier.add(nxt)
        return frontier

    def _choose_evasion_action(
        self,
        pos: Coord,
        cur_dir: str,
        valid_neighbors: List[Tuple[str, Coord]],
        danger_map: np.ndarray,
        visible_threats: List[Coord],
    ) -> Tuple[str, List[Coord], Optional[Coord], str]:
        """Select safest evasion route maximizing distance from threats and escape options."""
        # First check if a known power pellet is very close and safer than fleeing
        if self.known_power_pellets and self.ai_config.use_astar:
            pp_path, pp_cost = self.pathfinder.find_path(
                pos,
                self.known_power_pellets,
                self.known_walls,
                danger_map=danger_map,
                danger_weight=DANGER_COST_WEIGHT * 0.9,
                explored_cells=self.explored_cells,
            )
            if pp_path and len(pp_path) <= 6 and pp_cost < 35.0:
                d_choice = self.pathfinder.direction_towards(pos, pp_path[0])
                if d_choice:
                    return (
                        d_choice,
                        pp_path,
                        pp_path[-1],
                        "Ghost danger nearby! Heading to Power Pellet to turn the tables.",
                    )

        # Otherwise find safe high-escape destination cells among explored cells
        safe_targets: List[Coord] = []
        for cell in self.explored_cells:
            d_dist = self.pathfinder.manhattan(pos, cell)
            if 3 <= d_dist <= 9 and float(danger_map[cell[0], cell[1]]) < HIGH_DANGER_THRESHOLD:
                esc = self.pathfinder.count_escape_routes(cell, self.known_walls, danger_map, depth=2)
                if esc >= 3:
                    safe_targets.append(cell)

        if self.ai_config.use_astar and safe_targets:
            # Avoid stepping directly onto visible ghosts
            blocked = set(visible_threats)
            path, _ = self.pathfinder.find_path(
                pos,
                safe_targets,
                self.known_walls,
                danger_map=danger_map,
                danger_weight=DANGER_COST_WEIGHT * 2.0,
                blocked_cells=blocked,
                explored_cells=self.explored_cells,
            )
            if path:
                d_choice = self.pathfinder.direction_towards(pos, path[0])
                if d_choice:
                    max_d = max(float(danger_map[n[0], n[1]]) for _, n in valid_neighbors)
                    if visible_threats:
                        expl = "Ghost detected nearby! Changing route toward safe corridor."
                    else:
                        expl = f"High danger probability ({max_d:.2f}). Searching alternative route."
                    return d_choice, path, path[-1], expl

        # Fallback: score immediate valid neighbors
        best_dir = valid_neighbors[0][0]
        best_next = valid_neighbors[0][1]
        best_score = -1e9
        for d_name, nxt in valid_neighbors:
            d_val = float(danger_map[nxt[0], nxt[1]])
            esc = self.pathfinder.count_escape_routes(nxt, self.known_walls, danger_map, depth=3)
            threat_dist = (
                min(self.pathfinder.manhattan(nxt, g) for g in visible_threats)
                if visible_threats
                else 6
            )
            pellet_bonus = 2.5 if nxt in self.known_pellets else 0.0
            rev_penalty = 1.5 if d_name == OPPOSITE_DIR.get(cur_dir) else 0.0
            visit_pen = 0.8 * min(5, self.visit_counts.get(nxt, 0))
            score = (
                -130.0 * d_val
                + 15.0 * min(threat_dist, 7)
                + 5.0 * esc
                + pellet_bonus
                - rev_penalty
                - visit_pen
            )
            if score > best_score:
                best_score = score
                best_dir = d_name
                best_next = nxt

        expl = (
            "Ghost detected nearby! Taking immediate evasive maneuver."
            if visible_threats
            else "High belief danger nearby. Evading probable ghost corridor."
        )
        return best_dir, [best_next], best_next, expl

    def decide(self, obs: Observation, is_new_tile: bool = True) -> str:
        """Observe partial state, update belief state, and decide next direction."""
        t0 = time.perf_counter()

        self._update_memory(obs)
        pos = obs.pacman_pos

        # Update Bayesian Belief State
        if self.ai_config.use_belief_state:
            self.belief_tracker.update(
                visible_cells=obs.visible_cells,
                visible_ghosts=obs.visible_ghosts,
                known_walls=self.known_walls,
                power_timer=obs.power_timer,
                do_predict=is_new_tile,
            )
            danger_map = self.belief_tracker.danger_map
            combined_presence = self.belief_tracker.combined_presence
        else:
            danger_map = self._compute_ablation_danger_map(obs)
            combined_presence = danger_map

        visible_ghost_ids = {gid for gid, _, _, _ in obs.visible_ghosts}
        estimated_ghosts = (
            self.belief_tracker.get_estimated_ghosts(visible_ghost_ids)
            if self.ai_config.use_belief_state
            else []
        )

        valid_neighbors = self.pathfinder.get_known_neighbors(pos, self.known_walls)
        if not valid_neighbors:
            valid_neighbors = [("LEFT", pos)]

        valid_actions = [d for d, _ in valid_neighbors]
        escape_routes = self.pathfinder.count_escape_routes(pos, self.known_walls, danger_map, depth=3)

        # Classify visible ghosts
        visible_threats = [
            g_pos
            for _, g_pos, fright, eaten in obs.visible_ghosts
            if not eaten and not (fright and obs.power_timer > 1.2)
        ]
        visible_prey = [
            g_pos
            for _, g_pos, fright, eaten in obs.visible_ghosts
            if not eaten and fright and obs.power_timer > 1.8
        ]

        min_threat_dist = (
            min(self.pathfinder.manhattan(pos, gp) for gp in visible_threats)
            if visible_threats
            else 99
        )
        max_adj_danger = max(float(danger_map[n[0], n[1]]) for _, n in valid_neighbors)
        cur_danger = float(danger_map[pos[0], pos[1]])

        # Track successful ghost evasions
        if min_threat_dist <= 3 or cur_danger >= HIGH_DANGER_THRESHOLD:
            self._in_danger_streak = True
            self._danger_cooldown = 4
        elif self._in_danger_streak:
            if self._danger_cooldown > 0:
                self._danger_cooldown -= 1
            else:
                self.successful_evasions += 1
                self._in_danger_streak = False

        # Core Hierarchical Decision Engine
        planned_path: List[Coord] = []
        target_cell: Optional[Coord] = None
        explanation = ""
        heuristic_action = valid_actions[0]

        in_immediate_danger = (min_threat_dist <= 4) or (
            max_adj_danger >= CRITICAL_DANGER_THRESHOLD and min_threat_dist < 99
        ) or (cur_danger >= CRITICAL_DANGER_THRESHOLD)

        if in_immediate_danger:
            heuristic_action, planned_path, target_cell, explanation = self._choose_evasion_action(
                pos, obs.pacman_dir, valid_neighbors, danger_map, visible_threats
            )
        elif visible_prey and self.ai_config.use_astar:
            # Chase frightened ghost safely!
            path, _ = self.pathfinder.find_path(
                pos,
                visible_prey,
                self.known_walls,
                danger_map=danger_map,
                danger_weight=DANGER_COST_WEIGHT * 0.6,
                blocked_cells=set(visible_threats),
                explored_cells=self.explored_cells,
            )
            if path:
                d_choice = self.pathfinder.direction_towards(pos, path[0])
                if d_choice:
                    heuristic_action = d_choice
                    planned_path = path
                    target_cell = path[-1]
                    explanation = f"Power mode active! Pursuing frightened ghost at {target_cell}."
        if not explanation:
            # Pellet collection or Frontier exploration
            all_known_pellets = self.known_pellets | self.known_power_pellets
            if all_known_pellets:
                if self.ai_config.use_astar:
                    path, cost = self.pathfinder.find_path(
                        pos,
                        all_known_pellets,
                        self.known_walls,
                        danger_map=danger_map,
                        danger_weight=DANGER_COST_WEIGHT,
                        blocked_cells=set(visible_threats),
                        explored_cells=self.explored_cells,
                    )
                    if path:
                        d_choice = self.pathfinder.direction_towards(pos, path[0])
                        if d_choice:
                            heuristic_action = d_choice
                            planned_path = path
                            target_cell = path[-1]
                            if not visible_threats and self.ai_config.use_belief_state and max_adj_danger >= 0.14:
                                explanation = (
                                    f"Ghost not visible. Estimating via belief state; "
                                    f"safe A* route to pellet {target_cell}."
                                )
                            else:
                                explanation = (
                                    f"Pellet detected at {target_cell}. "
                                    f"Calculating shortest safe A* path ({len(path)} steps)."
                                )
                else:
                    # Greedy fallback when A* module is toggled off
                    best_pellet = min(all_known_pellets, key=lambda p: self.pathfinder.manhattan(pos, p))
                    best_d = valid_actions[0]
                    best_s = 1e9
                    for d_name, nxt in valid_neighbors:
                        s = self.pathfinder.manhattan(nxt, best_pellet) + 25.0 * float(danger_map[nxt[0], nxt[1]])
                        if s < best_s:
                            best_s = s
                            best_d = d_name
                            planned_path = [nxt]
                    heuristic_action = best_d
                    target_cell = best_pellet
                    explanation = f"A* disabled: Greedy move toward pellet {best_pellet}."

            if not explanation:
                frontier = self._get_frontier_cells()
                if frontier and self.ai_config.use_astar:
                    path, _ = self.pathfinder.find_path(
                        pos,
                        frontier,
                        self.known_walls,
                        danger_map=danger_map,
                        danger_weight=DANGER_COST_WEIGHT,
                        blocked_cells=set(visible_threats),
                        explored_cells=self.explored_cells,
                    )
                    if path:
                        d_choice = self.pathfinder.direction_towards(pos, path[0])
                        if d_choice:
                            heuristic_action = d_choice
                            planned_path = path
                            target_cell = path[-1]
                            if self.ai_config.use_belief_state and not visible_threats:
                                explanation = (
                                    f"Ghosts hidden. Estimating via belief state & "
                                    f"exploring frontier {target_cell}."
                                )
                            else:
                                explanation = f"Exploring unknown maze frontier toward {target_cell}."

            if not explanation:
                # Final safe tie-breaking fallback (least visited & lowest danger)
                best_dir = valid_neighbors[0][0]
                best_nxt = valid_neighbors[0][1]
                best_score = 1e9
                for d_name, nxt in valid_neighbors:
                    sc = (
                        35.0 * float(danger_map[nxt[0], nxt[1]])
                        + 1.5 * self.visit_counts.get(nxt, 0)
                        + (2.0 if d_name == OPPOSITE_DIR.get(obs.pacman_dir) else 0.0)
                    )
                    if sc < best_score:
                        best_score = sc
                        best_dir = d_name
                        best_nxt = nxt
                heuristic_action = best_dir
                planned_path = [best_nxt]
                target_cell = best_nxt
                explanation = "Navigating maze safely using local belief probabilities."

        # Optional Q-Learning Integration
        selected_action = heuristic_action
        if self.ai_config.use_q_learning:
            ql_state = self._build_ql_state(pos, target_cell, danger_map, obs.power_timer, escape_routes)
            if self.prev_ql_state is not None and self.prev_ql_action is not None and is_new_tile:
                moved_closer = False
                if self.last_target is not None and self.last_target_dist is not None:
                    cur_d = self.pathfinder.manhattan(pos, self.last_target)
                    moved_closer = cur_d < self.last_target_dist
                reward = self.q_agent.compute_reward(
                    ate_pellet=obs.ate_pellet,
                    ate_power_pellet=obs.ate_power_pellet,
                    ate_ghost_count=obs.ate_ghost_count,
                    died=obs.died,
                    moved_closer=moved_closer,
                    cell_danger=cur_danger,
                )
                self.q_agent.update(
                    self.prev_ql_state,
                    self.prev_ql_action,
                    reward,
                    ql_state,
                    valid_actions,
                    done=obs.died,
                )

            selected_action = self.q_agent.select_action(
                ql_state, valid_actions, heuristic_action=heuristic_action, training=True
            )
            self.prev_ql_state = ql_state
            self.prev_ql_action = selected_action
            if selected_action != heuristic_action:
                explanation = f"[Q-Learning] Selected {selected_action} (R={self.q_agent.last_reward:+.1f}). {explanation}"

        self.last_pos = pos
        self.last_target = target_cell
        self.last_target_dist = (
            self.pathfinder.manhattan(pos, target_cell) if target_cell is not None else None
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.decision_times_ms.append(elapsed_ms)

        exploration_pct = min(100.0, 100.0 * len(self.explored_cells) / self.total_walkable_hint)

        # Random baseline override (used only when explicitly benchmarking Random Agent)
        if self.ai_config.use_random_baseline and valid_actions:
            non_rev = [a for a in valid_actions if a != OPPOSITE_DIR.get(obs.pacman_dir)]
            selected_action = self._rng.choice(non_rev if non_rev else valid_actions)
            explanation = "Random Agent baseline: uniformly sampling valid direction."

        # Read-only path planning telemetry (alternative route & A* explored nodes)
        alt_path: List[Coord] = []
        alt_cost = float("inf")
        if self.ai_config.use_astar and target_cell is not None and len(planned_path) >= 2:
            alt_path, alt_cost = self.pathfinder.find_alternative_route(
                start=pos,
                goals=[target_cell],
                known_walls=self.known_walls,
                primary_path=planned_path,
                danger_map=danger_map,
                danger_weight=DANGER_COST_WEIGHT,
                blocked_cells=set(visible_threats),
                explored_cells=self.explored_cells,
            )

        next_planned_action = selected_action
        if len(planned_path) >= 2:
            nxt_step_dir = self.pathfinder.direction_towards(planned_path[0], planned_path[1])
            if nxt_step_dir:
                next_planned_action = nxt_step_dir

        if in_immediate_danger:
            strategy = "Threat Evasion"
        elif visible_prey:
            strategy = "Power Ghost Hunt"
        elif self.known_pellets or self.known_power_pellets:
            strategy = "Safe Pellet A*" if self.ai_config.use_astar else "Greedy Pellet"
        else:
            strategy = "Frontier Exploration"
        if self.ai_config.use_q_learning and selected_action != heuristic_action:
            strategy = "Q-Learning Policy"

        max_belief_conf = max((eg.confidence for eg in estimated_ghosts), default=0.0)
        est_danger_val = max(cur_danger, max_adj_danger)
        confidence = max(0.15, min(0.99, 1.0 - 0.55 * est_danger_val))

        visible_obj_count = (
            len(obs.visible_pellets)
            + len(obs.visible_power_pellets)
            + len(obs.visible_ghosts)
            + len(obs.visible_walls)
        )
        obs_pellet_count = len(obs.visible_pellets) + len(obs.visible_power_pellets)

        stage_metrics = {
            "Observation": f"{len(obs.visible_cells)} tiles | {obs_pellet_count} pellets | {len(obs.visible_ghosts)} ghosts",
            "Belief Update": (
                f"Max P={max_belief_conf*100:.0f}% | Danger={est_danger_val*100:.0f}%"
                if self.ai_config.use_belief_state
                else "Belief module disabled"
            ),
            "State Evaluation": f"{escape_routes} escape routes | Risk={est_danger_val:.2f}",
            "Path Planning": f"{len(self.pathfinder.last_explored_nodes)} nodes | Cost={self.pathfinder.last_path_cost:.1f}",
            "Action Selection": f"{selected_action} ({strategy})",
            "Environment Feedback": f"Score={obs.score} | Q_R={self.q_agent.last_reward:+.1f}",
        }

        if in_immediate_danger:
            active_stage = "Path Planning" if planned_path else "Action Selection"
        elif obs.ate_pellet or obs.ate_power_pellet or obs.ate_ghost_count > 0 or obs.died:
            active_stage = "Environment Feedback"
        elif visible_threats:
            active_stage = "State Evaluation"
        elif self.ai_config.use_astar and planned_path:
            active_stage = "Path Planning"
        else:
            active_stage = "Belief Update"

        # Log genuine AI events on tile transitions or state changes
        if is_new_tile or self.step_counter == 0:
            self.step_counter += 1
            if self.step_counter == 1:
                self._log_event(f"Observation received ({len(obs.visible_cells)} visible tiles).", "info")

            if visible_ghost_ids != self._last_logged_vis_ghosts:
                newly_seen = visible_ghost_ids - self._last_logged_vis_ghosts
                for gid in sorted(newly_seen):
                    self._log_event(f"Ghost {gid.title()} detected inside vision radius!", "warn")
                self._last_logged_vis_ghosts = set(visible_ghost_ids)

            if est_danger_val >= CRITICAL_DANGER_THRESHOLD and explanation != self._last_logged_expl:
                self._log_event(f"Danger probability spiked ({est_danger_val:.2f}); rerouting.", "danger")
            elif obs.ate_power_pellet:
                self._log_event("Power pellet collected! Ghosts vulnerable.", "success")
            elif obs.ate_ghost_count > 0:
                self._log_event(f"Ate {obs.ate_ghost_count} frightened ghost(s) (+{100*obs.ate_ghost_count}).", "success")
            elif obs.died:
                self._log_event("Collision occurred! Belief state reset after respawn.", "danger")
            elif explanation != self._last_logged_expl and self.step_counter % 2 == 0:
                self._log_event(explanation, "info")

            self._last_logged_expl = explanation

            # Save belief state snapshot for interactive history slider
            self.belief_history.append(
                BeliefHistoryEntry(
                    step=self.step_counter,
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    pacman_pos=pos,
                    visible_cells=set(obs.visible_cells),
                    explored_cells=set(self.explored_cells),
                    danger_map=danger_map.copy(),
                    estimated_ghosts=list(estimated_ghosts),
                    visible_ghosts=list(obs.visible_ghosts),
                    explanation=explanation,
                )
            )

        self.debug = AIDecisionDebug(
            selected_action=selected_action,
            next_planned_action=next_planned_action,
            decision_strategy=strategy,
            explanation=explanation,
            target_cell=target_cell,
            planned_path=planned_path,
            planned_path_cost=self.pathfinder.last_path_cost if planned_path else 0.0,
            alternative_path=alt_path,
            alternative_cost=alt_cost,
            astar_explored=set(self.pathfinder.last_explored_nodes),
            visible_cells=set(obs.visible_cells),
            explored_cells=set(self.explored_cells),
            known_walls=set(self.known_walls),
            known_pellets=set(self.known_pellets | self.known_power_pellets),
            visible_ghosts=list(obs.visible_ghosts),
            estimated_ghosts=estimated_ghosts,
            danger_map=danger_map.copy(),
            combined_presence=combined_presence.copy(),
            decision_time_ms=elapsed_ms,
            escape_routes=escape_routes,
            exploration_pct=exploration_pct,
            successful_evasions=self.successful_evasions,
            q_last_reward=self.q_agent.last_reward,
            estimated_danger=est_danger_val,
            confidence=confidence,
            visible_object_count=visible_obj_count,
            observed_pellet_count=obs_pellet_count,
            stage_metrics=stage_metrics,
            active_stage=active_stage,
        )
        return selected_action
