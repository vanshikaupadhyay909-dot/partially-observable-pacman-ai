"""Bayesian Belief State Tracking for Partially Observable Ghost Localization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import FALSE_NEGATIVE_RATE
from maze import DIRECTIONS, Coord


GHOST_IDS = ("blinky", "pinky", "inky", "clyde")


@dataclass
class EstimatedGhost:
    """Estimated location and confidence for a hidden ghost."""
    ghost_id: str
    map_pos: Coord
    confidence: float
    is_visible: bool
    frightened: bool


class BeliefStateTracker:
    """Maintains per-ghost Bayesian probability grids under partial observability."""

    def __init__(self, rows: int, cols: int, tunnel_row: int = 10) -> None:
        self.rows = rows
        self.cols = cols
        self.tunnel_row = tunnel_row

        self.beliefs: Dict[str, np.ndarray] = {}
        self.last_seen_pos: Dict[str, Optional[Coord]] = {}
        self.last_seen_age: Dict[str, int] = {}
        self.ghost_frightened: Dict[str, bool] = {}
        self.ghost_eaten: Dict[str, bool] = {}

        self.combined_presence = np.zeros((rows, cols), dtype=np.float64)
        self.danger_map = np.zeros((rows, cols), dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Reset all ghost belief distributions to a uniform prior."""
        uniform = np.full((self.rows, self.cols), 1.0 / (self.rows * self.cols), dtype=np.float64)
        for gid in GHOST_IDS:
            self.beliefs[gid] = uniform.copy()
            self.last_seen_pos[gid] = None
            self.last_seen_age[gid] = 999
            self.ghost_frightened[gid] = False
            self.ghost_eaten[gid] = False
        self._recompute_danger_map(set(), power_timer=0.0)

    def _neighbors(self, r: int, c: int, known_walls: Set[Coord]) -> List[Coord]:
        res: List[Coord] = []
        for dr, dc in DIRECTIONS.values():
            nr = r + dr
            nc = c + dc
            if nr == self.tunnel_row:
                nc = nc % self.cols
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if (nr, nc) not in known_walls:
                    res.append((nr, nc))
        return res

    def _predict_single(self, b: np.ndarray, known_walls: Set[Coord]) -> np.ndarray:
        """Forward Markov transition step: b_pred(s') = sum_s P(s'|s) b(s)."""
        nxt = np.zeros_like(b)
        nonzero = np.argwhere(b > 1e-6)
        for r_idx, c_idx in nonzero:
            r, c = int(r_idx), int(c_idx)
            prob = float(b[r, c])
            if (r, c) in known_walls:
                continue
            nbrs = self._neighbors(r, c, known_walls)
            if not nbrs:
                nxt[r, c] += prob
                continue
            stay_prob = 0.20 * prob
            move_prob = (0.80 * prob) / len(nbrs)
            nxt[r, c] += stay_prob
            for nr, nc in nbrs:
                nxt[nr, nc] += move_prob

        total = float(nxt.sum())
        if total > 1e-12:
            nxt /= total
        return nxt

    def update(
        self,
        visible_cells: Set[Coord],
        visible_ghosts: List[Tuple[str, Coord, bool, bool]],
        known_walls: Set[Coord],
        power_timer: float,
        do_predict: bool = True,
    ) -> None:
        """Perform Bayesian predict + observation update for all ghosts.

        Args:
            visible_cells: Set of cells currently inside Pac-Man's observation FOV.
            visible_ghosts: List of (ghost_id, pos, is_frightened, is_eaten) inside FOV.
            known_walls: Walls discovered by the agent so far.
            power_timer: Remaining power pellet duration.
            do_predict: Whether to propagate motion transition before measurement update.
        """
        visible_by_id = {gid: (pos, fright, eaten) for gid, pos, fright, eaten in visible_ghosts}

        for gid in GHOST_IDS:
            b = self.beliefs[gid]

            if do_predict:
                b = self._predict_single(b, known_walls)

            if gid in visible_by_id:
                pos, fright, eaten = visible_by_id[gid]
                b.fill(0.0)
                b[pos[0], pos[1]] = 1.0
                self.last_seen_pos[gid] = pos
                self.last_seen_age[gid] = 0
                self.ghost_frightened[gid] = fright
                self.ghost_eaten[gid] = eaten
            else:
                self.last_seen_age[gid] += 1
                if power_timer <= 0.0:
                    self.ghost_frightened[gid] = False
                    self.ghost_eaten[gid] = False

                # Negative observation likelihood: ghost was NOT detected in visible_cells
                likelihood = np.ones((self.rows, self.cols), dtype=np.float64)
                for wr, wc in known_walls:
                    likelihood[wr, wc] = 0.0
                for vr, vc in visible_cells:
                    if (vr, vc) not in known_walls:
                        likelihood[vr, vc] = FALSE_NEGATIVE_RATE

                b = b * likelihood
                total = float(b.sum())
                if total > 1e-12:
                    b /= total
                else:
                    # Fallback uniform over non-wall, non-visible cells
                    fallback = np.ones((self.rows, self.cols), dtype=np.float64)
                    for wr, wc in known_walls:
                        fallback[wr, wc] = 0.0
                    for vr, vc in visible_cells:
                        fallback[vr, vc] = 0.0
                    s = float(fallback.sum())
                    b = fallback / s if s > 0 else np.full_like(fallback, 1.0 / (self.rows * self.cols))

            self.beliefs[gid] = b

        self._recompute_danger_map(known_walls, power_timer)

    def _recompute_danger_map(self, known_walls: Set[Coord], power_timer: float) -> None:
        """Combine active ghost beliefs into spatial presence and diffused danger maps."""
        not_present = np.ones((self.rows, self.cols), dtype=np.float64)
        for gid in GHOST_IDS:
            if self.ghost_eaten[gid]:
                continue
            if self.ghost_frightened[gid] and power_timer > 1.2:
                continue
            not_present *= np.clip(1.0 - self.beliefs[gid], 0.0, 1.0)

        self.combined_presence = np.clip(1.0 - not_present, 0.0, 1.0)

        # Diffuse short-horizon danger (1-step and 2-step risk around probable ghosts)
        danger = self.combined_presence.copy()
        step1 = np.zeros_like(danger)
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in known_walls:
                    continue
                max_n = 0.0
                for nr, nc in self._neighbors(r, c, known_walls):
                    if self.combined_presence[nr, nc] > max_n:
                        max_n = float(self.combined_presence[nr, nc])
                step1[r, c] = max_n

        step2 = np.zeros_like(danger)
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in known_walls:
                    continue
                max_n = 0.0
                for nr, nc in self._neighbors(r, c, known_walls):
                    if step1[nr, nc] > max_n:
                        max_n = float(step1[nr, nc])
                step2[r, c] = max_n

        self.danger_map = np.clip(danger + 0.55 * step1 + 0.25 * step2, 0.0, 1.0)
        for wr, wc in known_walls:
            self.danger_map[wr, wc] = 0.0

    def get_cell_danger(self, pos: Coord) -> float:
        return float(self.danger_map[pos[0], pos[1]])

    def get_estimated_ghosts(self, visible_ghost_ids: Set[str]) -> List[EstimatedGhost]:
        """Return MAP estimate and confidence for each ghost."""
        estimates: List[EstimatedGhost] = []
        for gid in GHOST_IDS:
            b = self.beliefs[gid]
            flat_idx = int(np.argmax(b))
            r, c = divmod(flat_idx, self.cols)
            conf = float(b[r, c])
            estimates.append(
                EstimatedGhost(
                    ghost_id=gid,
                    map_pos=(r, c),
                    confidence=conf,
                    is_visible=(gid in visible_ghost_ids),
                    frightened=self.ghost_frightened[gid],
                )
            )
        return estimates
