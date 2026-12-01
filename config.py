"""Configuration constants, colors, maze settings, and AI hyperparameters."""

from dataclasses import dataclass


# Maze Dimensions (21 cols x 21 rows)
MAZE_COLS = 21
MAZE_ROWS = 21
TILE_SIZE = 26

# Window Layout (Responsive default + legacy constants kept for compatibility)
DEFAULT_WINDOW_WIDTH = 1360
DEFAULT_WINDOW_HEIGHT = 820
MIN_WINDOW_WIDTH = 1020
MIN_WINDOW_HEIGHT = 680

TOP_BAR_HEIGHT = 58
SIDEBAR_WIDTH = 216
SIDEBAR_COMPACT_WIDTH = 68
BOTTOM_BAR_HEIGHT = 68
BOARD_PADDING = 14
BOARD_PIXEL_WIDTH = MAZE_COLS * TILE_SIZE
BOARD_PIXEL_HEIGHT = MAZE_ROWS * TILE_SIZE
BOARD_PANEL_WIDTH = BOARD_PIXEL_WIDTH + BOARD_PADDING * 2
BOARD_PANEL_HEIGHT = BOARD_PIXEL_HEIGHT + BOARD_PADDING * 2
DASHBOARD_WIDTH = 560
PANEL_GAP = 12

WINDOW_WIDTH = DEFAULT_WINDOW_WIDTH
WINDOW_HEIGHT = DEFAULT_WINDOW_HEIGHT

# Timing & Speeds
FPS = 60
PACMAN_SPEED = 4.2  # tiles per second
GHOST_SPEED = 3.5   # tiles per second
GHOST_FRIGHTENED_SPEED = 2.2
GHOST_EATEN_SPEED = 6.5
FRIGHTENED_DURATION = 7.0  # seconds

# Scoring & Rules
INITIAL_LIVES = 3
PELLET_SCORE = 10
POWER_PELLET_SCORE = 50
GHOST_EAT_SCORE = 100

# Partial Observability & AI Parameters
DEFAULT_OBSERVATION_RADIUS = 4  # Manhattan / Euclidean vision radius in tiles
USE_LINE_OF_SIGHT = True        # Walls block vision rays (realistic partial observability)
FALSE_NEGATIVE_RATE = 0.01      # Small epsilon for Bayesian filter numerical stability

# Decision & Pathfinding Weights
DANGER_COST_WEIGHT = 32.0
HIGH_DANGER_THRESHOLD = 0.28
CRITICAL_DANGER_THRESHOLD = 0.50
GHOST_PROXIMITY_DANGER_RADIUS = 3

# Q-Learning Hyperparameters & Rewards
QL_ALPHA = 0.15
QL_GAMMA = 0.92
QL_EPSILON_START = 0.25
QL_EPSILON_MIN = 0.03
QL_EPSILON_DECAY = 0.9995

REWARD_PELLET = 10.0
REWARD_POWER_PELLET = 50.0
REWARD_EAT_GHOST = 100.0
REWARD_DIE = -200.0
REWARD_CLOSER_TO_TARGET = 2.0
REWARD_DANGEROUS_CELL = -20.0
REWARD_STEP = -0.2

# Modern Dark Theme Palette
COLOR_BG = (11, 15, 25)
COLOR_PANEL = (18, 24, 38)
COLOR_PANEL_ALT = (25, 33, 52)
COLOR_BORDER = (46, 61, 92)
COLOR_TEXT = (232, 238, 248)
COLOR_TEXT_MUTED = (148, 163, 184)
COLOR_ACCENT = (56, 189, 248)
COLOR_SUCCESS = (34, 197, 94)
COLOR_WARNING = (250, 204, 21)
COLOR_DANGER = (239, 68, 68)
COLOR_PURPLE = (168, 85, 247)

# Maze & Entity Colors
COLOR_MAZE_BG = (8, 12, 22)
COLOR_WALL_FILL = (22, 42, 92)
COLOR_WALL_BORDER = (59, 130, 246)
COLOR_GATE = (244, 114, 182)
COLOR_PELLET = (253, 224, 171)
COLOR_POWER_PELLET = (255, 245, 200)
COLOR_PACMAN = (250, 204, 21)

GHOST_COLORS = {
    "blinky": (239, 68, 68),    # Red
    "pinky": (244, 114, 182),   # Pink
    "inky": (34, 211, 238),     # Blue / Cyan
    "clyde": (251, 146, 60),    # Orange
}
COLOR_GHOST_FRIGHTENED = (37, 99, 235)
COLOR_GHOST_FLASH = (241, 245, 249)

# Dashboard / Partial Observability Visualization Colors
COLOR_UNEXPLORED = (22, 27, 40)
COLOR_EXPLORED = (45, 62, 90)
COLOR_VISIBLE = (22, 101, 52)
COLOR_PLANNED_PATH = (56, 189, 248)
COLOR_TARGET_PELLET = (250, 204, 21)
COLOR_ESTIMATED_GHOST = (249, 115, 22)
COLOR_DANGEROUS_CELL = (220, 38, 38)


@dataclass
class AIConfig:
    """Runtime toggles for modular AI components."""
    observation_radius: int = DEFAULT_OBSERVATION_RADIUS
    use_line_of_sight: bool = USE_LINE_OF_SIGHT
    use_belief_state: bool = True
    use_astar: bool = True
    use_q_learning: bool = False
    show_ai_overlay: bool = True
    use_random_baseline: bool = False
    beginner_mode: bool = False
    show_debug_hidden_ghosts: bool = False
    sim_speed: float = 1.0
