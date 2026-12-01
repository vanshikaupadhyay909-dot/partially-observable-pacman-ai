"""Pac-Man entity with smooth sub-tile movement, direction buffering, and animation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

from config import FRIGHTENED_DURATION, INITIAL_LIVES, PACMAN_SPEED
from maze import DIRECTIONS, OPPOSITE_DIR, Coord, Maze


class PacMan:
    """Playable or AI-controlled Pac-Man character."""

    def __init__(self, maze: Maze) -> None:
        self.maze = maze
        self.lives = INITIAL_LIVES
        self.score = 0
        self.power_timer = 0.0
        self.speed = PACMAN_SPEED

        self.row_f: float = float(maze.pacman_spawn[0])
        self.col_f: float = float(maze.pacman_spawn[1])
        self.direction: str = "LEFT"
        self.next_direction: Optional[str] = "LEFT"
        self.moving: bool = False

        # Mouth animation state
        self.mouth_angle: float = 0.25
        self.anim_time: float = 0.0
        self.invulnerable_timer: float = 0.0

    @property
    def tile(self) -> Coord:
        """Current integer tile (row, col), wrapped for tunnel."""
        r = int(round(self.row_f))
        c = int(round(self.col_f)) % self.maze.cols
        return (r, c)

    @property
    def is_powered(self) -> bool:
        return self.power_timer > 0.0

    def reset_position(self) -> None:
        """Reset Pac-Man to spawn after death or new level."""
        sr, sc = self.maze.pacman_spawn
        self.row_f = float(sr)
        self.col_f = float(sc)
        self.direction = "LEFT"
        self.next_direction = "LEFT"
        self.moving = False
        self.power_timer = 0.0
        self.invulnerable_timer = 1.2

    def full_reset(self) -> None:
        """Reset score, lives, and position for a new game."""
        self.lives = INITIAL_LIVES
        self.score = 0
        self.reset_position()

    def set_desired_direction(self, direction: Optional[str]) -> None:
        """Buffer the next direction to take when available."""
        if direction in DIRECTIONS:
            self.next_direction = direction

    def activate_power(self) -> None:
        self.power_timer = FRIGHTENED_DURATION

    def _can_move(self, tile: Coord, direction: str) -> bool:
        dr, dc = DIRECTIONS[direction]
        nr, nc = self.maze.wrap_coord(tile[0] + dr, tile[1] + dc)
        return self.maze.is_walkable(nr, nc, allow_gate=False)

    def update(self, dt: float) -> Tuple[bool, Coord]:
        """Advance Pac-Man position and timers.

        Returns:
            (entered_new_tile, current_tile)
        """
        prev_tile = self.tile

        if self.power_timer > 0.0:
            self.power_timer = max(0.0, self.power_timer - dt)
        if self.invulnerable_timer > 0.0:
            self.invulnerable_timer = max(0.0, self.invulnerable_timer - dt)

        step = self.speed * dt

        # Immediate 180-degree reversal is always allowed
        if (
            self.next_direction
            and self.next_direction == OPPOSITE_DIR.get(self.direction)
        ):
            self.direction = self.next_direction

        cur_tile = self.tile
        center_r = float(cur_tile[0])
        center_c = float(cur_tile[1])
        if cur_tile[0] == self.maze.tunnel_row and cur_tile[1] == 0 and self.col_f > self.maze.cols - 1.0:
            center_c = float(self.maze.cols)
        dist_to_center = math.hypot(self.row_f - center_r, self.col_f - center_c)

        # Snap/turn check near tile center
        if dist_to_center <= max(step * 1.15, 0.12):
            if self.next_direction and self._can_move(cur_tile, self.next_direction):
                if self.next_direction != self.direction:
                    self.row_f = center_r
                    self.col_f = center_c
                    self.direction = self.next_direction
                self.moving = True
            elif self._can_move(cur_tile, self.direction):
                self.moving = True
            else:
                self.row_f = center_r
                self.col_f = center_c
                self.moving = False

        if self.moving:
            dr, dc = DIRECTIONS[self.direction]
            new_r = self.row_f + dr * step
            new_c = self.col_f + dc * step

            # Prevent overshooting into a wall ahead
            if dr != 0:
                ahead_tile = (int(math.floor(new_r + (0.5 if dr > 0 else -0.5) + 0.5 * dr)), cur_tile[1])
                if not self._can_move(cur_tile, self.direction):
                    new_r = center_r
                    self.moving = False
                elif (dr > 0 and self.row_f <= center_r < new_r) or (dr < 0 and self.row_f >= center_r > new_r):
                    # Check turn right as we pass center
                    if self.next_direction and self.next_direction != self.direction and self._can_move(cur_tile, self.next_direction):
                        new_r = center_r
                        self.col_f = center_c
                        self.direction = self.next_direction
            if dc != 0:
                if not self._can_move(cur_tile, self.direction):
                    new_c = center_c
                    self.moving = False
                elif (dc > 0 and self.col_f <= center_c < new_c) or (dc < 0 and self.col_f >= center_c > new_c):
                    if self.next_direction and self.next_direction != self.direction and self._can_move(cur_tile, self.next_direction):
                        new_c = center_c
                        self.row_f = center_r
                        self.direction = self.next_direction

            self.row_f = new_r
            if int(round(self.row_f)) == self.maze.tunnel_row:
                self.col_f = new_c % self.maze.cols
            else:
                self.col_f = max(0.0, min(float(self.maze.cols - 1), new_c))

        # Smooth chomp animation
        if self.moving:
            self.anim_time += dt * 10.0
            self.mouth_angle = 0.08 + 0.34 * (0.5 + 0.5 * math.sin(self.anim_time))
        else:
            self.mouth_angle = 0.22

        new_tile = self.tile
        return (new_tile != prev_tile, new_tile)
