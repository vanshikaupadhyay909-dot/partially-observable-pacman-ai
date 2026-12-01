"""Autonomous Ghost entities with distinct pursuit personalities."""

from __future__ import annotations

import math
import random
from enum import Enum
from typing import Dict, List, Optional, Tuple

from config import (
    GHOST_COLORS,
    GHOST_EATEN_SPEED,
    GHOST_FRIGHTENED_SPEED,
    GHOST_SPEED,
)
from maze import DIRECTIONS, OPPOSITE_DIR, Coord, Maze
from pacman import PacMan


class GhostState(Enum):
    CHASE = "chase"
    SCATTER = "scatter"
    FRIGHTENED = "frightened"
    EATEN = "eaten"


class Ghost:
    """Single autonomous ghost with smooth movement and target selection."""

    def __init__(
        self,
        ghost_id: str,
        name: str,
        spawn: Coord,
        scatter_target: Coord,
        maze: Maze,
        release_delay: float = 0.0,
    ) -> None:
        self.ghost_id = ghost_id
        self.name = name
        self.color = GHOST_COLORS[ghost_id]
        self.spawn = spawn
        self.scatter_target = scatter_target
        self.maze = maze
        self.release_delay = release_delay

        self.row_f: float = float(spawn[0])
        self.col_f: float = float(spawn[1])
        self.direction: str = "UP"
        self.state: GhostState = GhostState.CHASE
        self.frightened_timer: float = 0.0
        self.release_timer: float = release_delay
        self.last_decision_tile: Optional[Coord] = None
        self.rng = random.Random()

    @property
    def tile(self) -> Coord:
        return (int(round(self.row_f)), int(round(self.col_f)) % self.maze.cols)

    @property
    def is_frightened(self) -> bool:
        return self.state == GhostState.FRIGHTENED

    @property
    def is_eaten(self) -> bool:
        return self.state == GhostState.EATEN

    def reset(self) -> None:
        self.row_f = float(self.spawn[0])
        self.col_f = float(self.spawn[1])
        self.direction = "UP"
        self.state = GhostState.CHASE
        self.frightened_timer = 0.0
        self.release_timer = self.release_delay
        self.last_decision_tile = None

    def set_frightened(self, duration: float) -> None:
        if self.state != GhostState.EATEN:
            self.state = GhostState.FRIGHTENED
            self.frightened_timer = duration
            # Classic Pac-Man reversal on frightened trigger
            opp = OPPOSITE_DIR.get(self.direction)
            if opp:
                self.direction = opp
            self.last_decision_tile = None

    def set_eaten(self) -> None:
        self.state = GhostState.EATEN
        self.frightened_timer = 0.0
        self.last_decision_tile = None

    def _has_line_of_sight(self, target: Coord) -> bool:
        """Check straight or close visibility from ghost to Pac-Man."""
        r0, c0 = self.tile
        r1, c1 = target
        if self.maze.manhattan_distance((r0, c0), (r1, c1)) > 9:
            return False
        steps = max(abs(r1 - r0), abs(c1 - c0))
        if steps == 0:
            return True
        for i in range(1, steps):
            t = i / steps
            rr = int(round(r0 + (r1 - r0) * t))
            cc = int(round(c0 + (c1 - c0) * t))
            if self.maze.is_wall(rr, cc):
                return False
        return True

    def _compute_target(self, pacman: PacMan, blinky_tile: Coord, mode_scatter: bool) -> Coord:
        cur_tile = self.tile
        # If inside ghost house and released, exit through the gate
        if cur_tile in self.maze.ghost_house_cells and self.state != GhostState.EATEN:
            return self.maze.ghost_exit_target

        if self.state == GhostState.EATEN:
            return (10, 10)

        if mode_scatter:
            return self.scatter_target

        p_tile = pacman.tile
        p_dr, p_dc = DIRECTIONS.get(pacman.direction, (0, 0))

        if self.ghost_id == "blinky":
            # Red Ghost: Chases Pac-Man directly when visible/nearby, else patrols scatter/center
            if self._has_line_of_sight(p_tile) or self.maze.manhattan_distance(cur_tile, p_tile) <= 7:
                return p_tile
            return self.scatter_target

        if self.ghost_id == "pinky":
            # Pink Ghost: Predicts Pac-Man's movement (4 tiles ahead)
            tr = max(1, min(self.maze.rows - 2, p_tile[0] + p_dr * 4))
            tc = max(1, min(self.maze.cols - 2, p_tile[1] + p_dc * 4))
            return (tr, tc)

        if self.ghost_id == "inky":
            # Blue Ghost: Flanking pursuit using Blinky's position relative to 2 tiles ahead
            ahead_r = p_tile[0] + p_dr * 2
            ahead_c = p_tile[1] + p_dc * 2
            tr = ahead_r + (ahead_r - blinky_tile[0])
            tc = ahead_c + (ahead_c - blinky_tile[1])
            tr = max(1, min(self.maze.rows - 2, tr))
            tc = max(1, min(self.maze.cols - 2, tc))
            return (tr, tc)

        # Orange Ghost (Clyde): Distance-based + semi-random behavior
        dist = self.maze.manhattan_distance(cur_tile, p_tile)
        if dist > 6:
            return p_tile
        if self.rng.random() < 0.35:
            return (self.rng.randint(1, self.maze.rows - 2), self.rng.randint(1, self.maze.cols - 2))
        return self.scatter_target

    def _choose_direction(self, target: Coord) -> str:
        cur_tile = self.tile
        allow_gate = (cur_tile in self.maze.ghost_house_cells) or (self.state == GhostState.EATEN)
        neighbors = self.maze.get_neighbors(cur_tile, allow_gate=allow_gate)

        # Prevent re-entering ghost house unless eaten
        if self.state != GhostState.EATEN and cur_tile not in self.maze.ghost_house_cells:
            neighbors = [(d, nxt) for d, nxt in neighbors if nxt not in self.maze.ghost_house_cells]

        if not neighbors:
            return self.direction

        opp = OPPOSITE_DIR.get(self.direction)
        non_reverse = [(d, nxt) for d, nxt in neighbors if d != opp]
        candidates = non_reverse if non_reverse else neighbors

        if self.state == GhostState.FRIGHTENED:
            # Random movement away/unpredictable while frightened
            return self.rng.choice(candidates)[0]

        best_dir = candidates[0][0]
        best_dist = float("inf")
        for d, nxt in candidates:
            dist = self.maze.manhattan_distance(nxt, target)
            # Small tie-break preference for current direction
            if d == self.direction:
                dist -= 0.05
            if dist < best_dist:
                best_dist = dist
                best_dir = d
        return best_dir

    def update(self, dt: float, pacman: PacMan, blinky_tile: Coord, mode_scatter: bool) -> None:
        if self.release_timer > 0.0 and self.state != GhostState.EATEN:
            self.release_timer = max(0.0, self.release_timer - dt)
            return

        if self.state == GhostState.FRIGHTENED:
            self.frightened_timer -= dt
            if self.frightened_timer <= 0.0:
                self.state = GhostState.CHASE
                self.frightened_timer = 0.0
        elif self.state == GhostState.EATEN:
            if self.tile == (10, 10) or self.tile in {(10, 9), (10, 11)}:
                self.state = GhostState.CHASE

        if self.state == GhostState.EATEN:
            speed = GHOST_EATEN_SPEED
        elif self.state == GhostState.FRIGHTENED:
            speed = GHOST_FRIGHTENED_SPEED
        else:
            speed = GHOST_SPEED

        step = speed * dt
        cur_tile = self.tile
        center_r = float(cur_tile[0])
        center_c = float(cur_tile[1])
        if cur_tile[0] == self.maze.tunnel_row and cur_tile[1] == 0 and self.col_f > self.maze.cols - 1.0:
            center_c = float(self.maze.cols)

        dist_to_center = math.hypot(self.row_f - center_r, self.col_f - center_c)

        if dist_to_center <= max(step * 1.15, 0.12) and self.last_decision_tile != cur_tile:
            self.row_f = center_r
            self.col_f = center_c % self.maze.cols
            target = self._compute_target(pacman, blinky_tile, mode_scatter)
            self.direction = self._choose_direction(target)
            self.last_decision_tile = cur_tile

        dr, dc = DIRECTIONS[self.direction]
        new_r = self.row_f + dr * step
        new_c = self.col_f + dc * step

        # Ensure ghost doesn't walk into a wall if direction was blocked
        allow_gate = (cur_tile in self.maze.ghost_house_cells) or (self.state == GhostState.EATEN)
        nr, nc = self.maze.wrap_coord(cur_tile[0] + dr, cur_tile[1] + dc)
        if not self.maze.is_walkable(nr, nc, allow_gate=allow_gate):
            self.row_f = center_r
            self.col_f = center_c % self.maze.cols
            target = self._compute_target(pacman, blinky_tile, mode_scatter)
            self.direction = self._choose_direction(target)
            self.last_decision_tile = cur_tile
            return

        self.row_f = new_r
        if int(round(self.row_f)) == self.maze.tunnel_row:
            self.col_f = new_c % self.maze.cols
        else:
            self.col_f = max(0.0, min(float(self.maze.cols - 1), new_c))

        if self.tile != cur_tile:
            self.last_decision_tile = None


class GhostManager:
    """Manages all four autonomous ghosts and scatter/chase waves."""

    def __init__(self, maze: Maze) -> None:
        self.maze = maze
        spawns = maze.ghost_spawns
        self.ghosts: List[Ghost] = [
            Ghost("blinky", "Blinky", spawns[0], (1, maze.cols - 2), maze, release_delay=0.0),
            Ghost("pinky", "Pinky", spawns[1], (1, 1), maze, release_delay=1.5),
            Ghost("inky", "Inky", spawns[2], (maze.rows - 2, maze.cols - 2), maze, release_delay=3.0),
            Ghost("clyde", "Clyde", spawns[3], (maze.rows - 2, 1), maze, release_delay=4.5),
        ]
        self.wave_timer: float = 0.0

    def reset(self) -> None:
        for g in self.ghosts:
            g.reset()
        self.wave_timer = 0.0

    def trigger_frightened(self, duration: float) -> None:
        for g in self.ghosts:
            g.set_frightened(duration)

    def update(self, dt: float, pacman: PacMan) -> None:
        self.wave_timer += dt
        # Alternate 14s chase / 5s scatter waves
        cycle = self.wave_timer % 19.0
        mode_scatter = cycle >= 14.0
        blinky_tile = self.ghosts[0].tile
        for g in self.ghosts:
            g.update(dt, pacman, blinky_tile, mode_scatter)
