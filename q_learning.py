"""Tabular Q-Learning Reinforcement Learning module for Pac-Man."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from config import (
    HIGH_DANGER_THRESHOLD,
    QL_ALPHA,
    QL_EPSILON_DECAY,
    QL_EPSILON_MIN,
    QL_EPSILON_START,
    QL_GAMMA,
    REWARD_CLOSER_TO_TARGET,
    REWARD_DANGEROUS_CELL,
    REWARD_DIE,
    REWARD_EAT_GHOST,
    REWARD_PELLET,
    REWARD_POWER_PELLET,
    REWARD_STEP,
)


StateTuple = Tuple[str, Tuple[int, int, int, int], int, int]


class QLearningAgent:
    """Modular Q-Learning agent operating strictly on partially observable features."""

    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

    def __init__(
        self,
        alpha: float = QL_ALPHA,
        gamma: float = QL_GAMMA,
        epsilon: float = QL_EPSILON_START,
        epsilon_min: float = QL_EPSILON_MIN,
        epsilon_decay: float = QL_EPSILON_DECAY,
        q_table_path: Optional[str] = None,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table_path = q_table_path

        self.q_table: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {a: 0.0 for a in self.ACTIONS}
        )
        self.rng = random.Random()
        self.last_reward: float = 0.0
        self.episode_reward: float = 0.0
        self.total_updates: int = 0

        if q_table_path and os.path.exists(q_table_path):
            self.load(q_table_path)

    @staticmethod
    def encode_state(state: StateTuple) -> str:
        target_dir, danger_quad, powered, escape_bucket = state
        return f"{target_dir}|{danger_quad[0]}{danger_quad[1]}{danger_quad[2]}{danger_quad[3]}|{powered}|{escape_bucket}"

    @staticmethod
    def danger_bucket(danger_val: float) -> int:
        if danger_val >= HIGH_DANGER_THRESHOLD * 1.4:
            return 2
        if danger_val >= 0.12:
            return 1
        return 0

    def reset_episode(self) -> None:
        self.last_reward = 0.0
        self.episode_reward = 0.0

    def get_q_values(self, state: StateTuple) -> Dict[str, float]:
        key = self.encode_state(state)
        return self.q_table[key]

    def select_action(
        self,
        state: StateTuple,
        valid_actions: List[str],
        heuristic_action: Optional[str] = None,
        training: bool = True,
    ) -> str:
        if not valid_actions:
            return "LEFT"

        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)

        q_vals = self.get_q_values(state)
        # Check if all Q-values for valid actions are uninitialized (0.0)
        all_zero = all(abs(q_vals[a]) < 1e-6 for a in valid_actions)
        if all_zero and heuristic_action in valid_actions:
            return heuristic_action

        best_q = max(q_vals[a] for a in valid_actions)
        best_actions = [a for a in valid_actions if abs(q_vals[a] - best_q) < 1e-6]
        if heuristic_action in best_actions:
            return heuristic_action
        return self.rng.choice(best_actions)

    def compute_reward(
        self,
        ate_pellet: bool,
        ate_power_pellet: bool,
        ate_ghost_count: int,
        died: bool,
        moved_closer: bool,
        cell_danger: float,
    ) -> float:
        reward = REWARD_STEP
        if ate_pellet:
            reward += REWARD_PELLET
        if ate_power_pellet:
            reward += REWARD_POWER_PELLET
        if ate_ghost_count > 0:
            reward += REWARD_EAT_GHOST * ate_ghost_count
        if died:
            reward += REWARD_DIE
        if moved_closer:
            reward += REWARD_CLOSER_TO_TARGET
        if cell_danger >= HIGH_DANGER_THRESHOLD:
            reward += REWARD_DANGEROUS_CELL
        return reward

    def update(
        self,
        state: StateTuple,
        action: str,
        reward: float,
        next_state: Optional[StateTuple],
        next_valid_actions: List[str],
        done: bool,
    ) -> None:
        s_key = self.encode_state(state)
        cur_q = self.q_table[s_key][action]

        if done or next_state is None or not next_valid_actions:
            target = reward
        else:
            ns_q = self.get_q_values(next_state)
            max_next = max(ns_q[a] for a in next_valid_actions)
            target = reward + self.gamma * max_next

        self.q_table[s_key][action] = cur_q + self.alpha * (target - cur_q)
        self.last_reward = reward
        self.episode_reward += reward
        self.total_updates += 1

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: Optional[str] = None) -> None:
        out_path = path or self.q_table_path
        if not out_path:
            return
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        payload = {
            "epsilon": self.epsilon,
            "total_updates": self.total_updates,
            "q_table": dict(self.q_table),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.epsilon = float(payload.get("epsilon", self.epsilon))
            self.total_updates = int(payload.get("total_updates", 0))
            loaded = payload.get("q_table", {})
            for k, v in loaded.items():
                self.q_table[k] = {a: float(v.get(a, 0.0)) for a in self.ACTIONS}
        except (OSError, ValueError, TypeError):
            pass
