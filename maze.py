"""Maze representation, classic Pac-Man layout, pellets, and topology helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# Classic 21x21 symmetric Pac-Man maze
# '#' = Wall, '.' = Pellet, 'o' = Power Pellet, ' ' = Empty path,
# '-' = Ghost House Gate, 'G' = Ghost Spawn, 'P' = Pac-Man Spawn
CLASSIC_MAZE_LAYOUT: List[str] = [
    "#####################",  # 0
    "#o........#........o#",  # 1
    "#.##.###..#..###.##.#",  # 2
    "#.##.###..#..###.##.#",  # 3
    "#...................#",  # 4
    "#.##.#.#######.#.##.#",  # 5
    "#....#....#....#....#",  # 6
    "####.###..#..###.####",  # 7
    "####.#.........#.####",  # 8
    "####.#.##---##.#.####",  # 9
    "    ...#G G G#...    ",  # 10 (horizontal wrap tunnel + ghost house)
    "####.#.#######.#.####",  # 11
    "####.#.........#.####",  # 12
    "####.#.#######.#.####",  # 13
    "#.........#.........#",  # 14
    "#.##.###..#..###.##.#",  # 15
    "#o.#......P......#.o#",  # 16
    "##.#.#.#######.#.#.##",  # 17
    "#....#....#....#....#",  # 18
    "#...................#",  # 19
    "#####################",  # 20
]

Coord = Tuple[int, int]  # (row, col)

DIRECTIONS: Dict[str, Coord] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

OPPOSITE_DIR: Dict[str, str] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


class Maze:
    """Represents the Pac-Man maze grid, pellets, tunnels, and spawn locations."""

    def __init__(self, layout: Optional[List[str]] = None) -> None:
        self.layout = layout or CLASSIC_MAZE_LAYOUT
        self.rows = len(self.layout)
        self.cols = len(self.layout[0])

        self.walls = np.zeros((self.rows, self.cols), dtype=bool)
        self.gates: Set[Coord] = set()
        self.ghost_house_cells: Set[Coord] = set()
        self.tunnel_row: int = 10

        self.initial_pellets: Set[Coord] = set()
        self.initial_power_pellets: Set[Coord] = set()
        self.pellets: Set[Coord] = set()
        self.power_pellets: Set[Coord] = set()

        self.pacman_spawn: Coord = (16, 10)
        self.ghost_spawns: List[Coord] = []
        self.ghost_exit_target: Coord = (8, 10)

        self._parse_layout()
        self.walkable_cells: Set[Coord] = {
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if not self.walls[r, c] and (r, c) not in self.gates
        }
        self.total_pellet_count = len(self.initial_pellets) + len(self.initial_power_pellets)

    def _parse_layout(self) -> None:
        for r, row_str in enumerate(self.layout):
            if len(row_str) != self.cols:
                raise ValueError(f"Maze row {r} has length {len(row_str)}, expected {self.cols}")
            for c, ch in enumerate(row_str):
                pos = (r, c)
                if ch == "#":
                    self.walls[r, c] = True
                elif ch == "-":
                    self.gates.add(pos)
                    self.ghost_house_cells.add(pos)
                elif ch == "G":
                    self.ghost_spawns.append(pos)
                    self.ghost_house_cells.add(pos)
                elif ch == "P":
                    self.pacman_spawn = pos
                elif ch == ".":
                    self.initial_pellets.add(pos)
                elif ch == "o":
                    self.initial_power_pellets.add(pos)

        # Include interior spaces of ghost house
        for c in range(8, 13):
            if not self.walls[10, c]:
                self.ghost_house_cells.add((10, c))

        if len(self.ghost_spawns) < 4:
            # Ensure 4 ghost spawn slots exist
            self.ghost_spawns = [(10, 9), (10, 10), (10, 11), (8, 10)]
        else:
            # Put Blinky just outside gate, others inside house
            self.ghost_spawns = [
                (8, 10),
                self.ghost_spawns[0],
                self.ghost_spawns[1],
                self.ghost_spawns[2],
            ]

        self.reset()

    def reset(self) -> None:
        """Restore all pellets and power pellets for a new game."""
        self.pellets = set(self.initial_pellets)
        self.power_pellets = set(self.initial_power_pellets)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def wrap_coord(self, row: int, col: int) -> Coord:
        """Wrap horizontal tunnel coordinates."""
        if row == self.tunnel_row:
            return (row, col % self.cols)
        return (row, col)

    def is_wall(self, row: int, col: int) -> bool:
        if row == self.tunnel_row:
            col = col % self.cols
        if not self.in_bounds(row, col):
            return True
        return bool(self.walls[row, col])

    def is_gate(self, row: int, col: int) -> bool:
        return (row, col) in self.gates

    def is_walkable(self, row: int, col: int, allow_gate: bool = False) -> bool:
        if row == self.tunnel_row:
            col = col % self.cols
        if not self.in_bounds(row, col):
            return False
        if self.walls[row, col]:
            return False
        if not allow_gate and (row, col) in self.gates:
            return False
        return True

    def get_neighbors(self, pos: Coord, allow_gate: bool = False) -> List[Tuple[str, Coord]]:
        """Return valid (direction_name, next_coord) pairs from pos."""
        r, c = pos
        result: List[Tuple[str, Coord]] = []
        for d_name, (dr, dc) in DIRECTIONS.items():
            nr, nc = self.wrap_coord(r + dr, c + dc)
            if self.is_walkable(nr, nc, allow_gate=allow_gate):
                result.append((d_name, (nr, nc)))
        return result

    def is_intersection(self, pos: Coord) -> bool:
        """Return True if pos has >= 3 walkable neighbors or is a corner turn."""
        neighbors = self.get_neighbors(pos, allow_gate=False)
        if len(neighbors) >= 3:
            return True
        if len(neighbors) == 2:
            dirs = {d for d, _ in neighbors}
            if dirs != {"LEFT", "RIGHT"} and dirs != {"UP", "DOWN"}:
                return True
        return False

    def eat_pellet_at(self, pos: Coord) -> str:
        """Consume pellet at pos if present. Returns 'pellet', 'power', or 'none'."""
        if pos in self.pellets:
            self.pellets.remove(pos)
            return "pellet"
        if pos in self.power_pellets:
            self.power_pellets.remove(pos)
            return "power"
        return "none"

    def remaining_pellets(self) -> int:
        return len(self.pellets) + len(self.power_pellets)

    def manhattan_distance(self, a: Coord, b: Coord) -> int:
        """Tunnel-aware Manhattan distance heuristic."""
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        if a[0] == self.tunnel_row or b[0] == self.tunnel_row:
            dc = min(dc, self.cols - dc)
        return dr + dc
