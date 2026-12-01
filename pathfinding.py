"""Risk-aware A* Pathfinding and Escape Route Analysis over Partial Maps."""

from __future__ import annotations

import heapq
from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from config import DANGER_COST_WEIGHT, HIGH_DANGER_THRESHOLD
from maze import DIRECTIONS, Coord


class AStarPathfinder:
    """Computes risk-aware shortest paths using only the agent's known map and beliefs."""

    def __init__(self, rows: int, cols: int, tunnel_row: int = 10) -> None:
        self.rows = rows
        self.cols = cols
        self.tunnel_row = tunnel_row
        self.last_explored_nodes: Set[Coord] = set()
        self.last_path_cost: float = 0.0

    def manhattan(self, a: Coord, b: Coord) -> int:
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        if a[0] == self.tunnel_row or b[0] == self.tunnel_row:
            dc = min(dc, self.cols - dc)
        return dr + dc

    def get_known_neighbors(
        self,
        pos: Coord,
        known_walls: Set[Coord],
        blocked_cells: Optional[Set[Coord]] = None,
    ) -> List[Tuple[str, Coord]]:
        r, c = pos
        neighbors: List[Tuple[str, Coord]] = []
        for d_name, (dr, dc) in DIRECTIONS.items():
            nr = r + dr
            nc = c + dc
            if nr == self.tunnel_row:
                nc = nc % self.cols
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                nxt = (nr, nc)
                if nxt not in known_walls and (blocked_cells is None or nxt not in blocked_cells):
                    neighbors.append((d_name, nxt))
        return neighbors

    def find_path(
        self,
        start: Coord,
        goals: Iterable[Coord],
        known_walls: Set[Coord],
        danger_map: Optional[np.ndarray] = None,
        danger_weight: float = DANGER_COST_WEIGHT,
        blocked_cells: Optional[Set[Coord]] = None,
        explored_cells: Optional[Set[Coord]] = None,
        unexplored_penalty: float = 0.2,
        record_stats: bool = True,
    ) -> Tuple[List[Coord], float]:
        """Multi-goal risk-aware A* returning (path_from_next_step, total_cost).

        Note: Unexplored cells are traversable (optimistic frontier assumption)
        with a small tie-breaker cost so known safe routes are preferred when equal.
        """
        goal_list = list(goals)
        if not goal_list:
            if record_stats:
                self.last_explored_nodes = set()
                self.last_path_cost = float("inf")
            return [], float("inf")
        goal_set = set(goal_list)
        if start in goal_set:
            if record_stats:
                self.last_explored_nodes = {start}
                self.last_path_cost = 0.0
            return [], 0.0

        def heuristic(node: Coord) -> float:
            # Admissible tunnel-aware Manhattan distance to nearest goal
            best = 1e9
            for g in goal_list:
                d = self.manhattan(node, g)
                if d < best:
                    best = d
                    if best <= 1:
                        break
            return float(best)

        open_heap: List[Tuple[float, float, Coord]] = []
        heapq.heappush(open_heap, (heuristic(start), 0.0, start))

        g_score: Dict[Coord, float] = {start: 0.0}
        came_from: Dict[Coord, Optional[Coord]] = {start: None}
        closed: Set[Coord] = set()

        while open_heap:
            _, cur_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current in goal_set:
                # Reconstruct path excluding start
                path: List[Coord] = []
                node: Optional[Coord] = current
                while node is not None and node != start:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                if record_stats:
                    self.last_explored_nodes = set(closed)
                    self.last_path_cost = cur_g
                return path, cur_g

            closed.add(current)

            for _, nxt in self.get_known_neighbors(current, known_walls, blocked_cells):
                if nxt in closed:
                    continue
                step_cost = 1.0
                if danger_map is not None:
                    step_cost += danger_weight * float(danger_map[nxt[0], nxt[1]])
                if explored_cells is not None and nxt not in explored_cells:
                    step_cost += unexplored_penalty

                tentative_g = cur_g + step_cost
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = current
                    f_val = tentative_g + heuristic(nxt)
                    heapq.heappush(open_heap, (f_val, tentative_g, nxt))

        if record_stats:
            self.last_explored_nodes = set(closed)
            self.last_path_cost = float("inf")
        return [], float("inf")

    def find_alternative_route(
        self,
        start: Coord,
        goals: Iterable[Coord],
        known_walls: Set[Coord],
        primary_path: List[Coord],
        danger_map: Optional[np.ndarray] = None,
        danger_weight: float = DANGER_COST_WEIGHT,
        blocked_cells: Optional[Set[Coord]] = None,
        explored_cells: Optional[Set[Coord]] = None,
    ) -> Tuple[List[Coord], float]:
        """Compute secondary alternative route by avoiding the primary path's first step."""
        if not primary_path:
            return [], float("inf")
        alt_blocked = set(blocked_cells) if blocked_cells else set()
        alt_blocked.add(primary_path[0])
        return self.find_path(
            start=start,
            goals=goals,
            known_walls=known_walls,
            danger_map=danger_map,
            danger_weight=danger_weight,
            blocked_cells=alt_blocked,
            explored_cells=explored_cells,
            record_stats=False,
        )

    def count_escape_routes(
        self,
        start: Coord,
        known_walls: Set[Coord],
        danger_map: Optional[np.ndarray] = None,
        depth: int = 3,
        blocked_cells: Optional[Set[Coord]] = None,
    ) -> int:
        """Count reachable safe cells within `depth` steps to evaluate escape options."""
        queue: deque[Tuple[Coord, int]] = deque([(start, 0)])
        visited: Set[Coord] = {start}
        safe_count = 0

        while queue:
            cur, d = queue.popleft()
            if d >= depth:
                continue
            for _, nxt in self.get_known_neighbors(cur, known_walls, blocked_cells):
                if nxt in visited:
                    continue
                if danger_map is not None and float(danger_map[nxt[0], nxt[1]]) >= HIGH_DANGER_THRESHOLD * 1.6:
                    continue
                visited.add(nxt)
                safe_count += 1
                queue.append((nxt, d + 1))

        return safe_count

    def direction_towards(self, src: Coord, dst: Coord) -> Optional[str]:
        """Return the cardinal direction from src to adjacent dst."""
        dr = dst[0] - src[0]
        dc = dst[1] - src[1]
        if src[0] == self.tunnel_row and abs(dc) > 1:
            dc = -1 if dc > 0 else 1
        for d_name, (ddr, ddc) in DIRECTIONS.items():
            if (dr, dc) == (ddr, ddc):
                return d_name
        return None
