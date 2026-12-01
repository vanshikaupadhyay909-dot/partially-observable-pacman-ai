"""Main Pac-Man Game Engine, Sensor Builder, Multi-Page Futuristic AI Shell, and Renderer."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pygame

from ai_agent import Observation, PartiallyObservableAIAgent
from analytics import AnalyticsTracker, GameMetrics
from config import (
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    FPS,
    FRIGHTENED_DURATION,
    GHOST_EAT_SCORE,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    PELLET_SCORE,
    POWER_PELLET_SCORE,
    SIDEBAR_COMPACT_WIDTH,
    SIDEBAR_WIDTH,
    TOP_BAR_HEIGHT,
    AIConfig,
)
from ghosts import GhostManager
from maze import Coord, Maze
from pacman import PacMan
from ui_page_analytics import render_analytics_page
from ui_page_simulation import render_simulation_page
from ui_pages_ai import (
    render_ai_brain_page,
    render_belief_state_page,
    render_path_planning_page,
)
from ui_pages_info import (
    render_about_page,
    render_overview_page,
    render_settings_page,
)
from ui_theme import (
    BG_CARD,
    BG_CARD_HOVER,
    BG_DEEP,
    BG_NAV,
    BG_SURFACE,
    BORDER_SUBTLE,
    ELECTRIC_PURPLE,
    NEON_CYAN,
    PACMAN_YELLOW,
    STATUS_AMBER,
    STATUS_GREEN,
    STATUS_RED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    InteractiveRect,
    ThemeFonts,
    ToastManager,
    draw_badge,
    draw_button,
    draw_card,
    draw_icon,
    draw_tooltip,
)


NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("overview", "Overview", "overview"),
    ("simulation", "Game Simulation", "simulation"),
    ("brain", "AI Brain", "brain"),
    ("belief", "Belief State", "belief"),
    ("path", "Path Planning", "path"),
    ("analytics", "Performance Analytics", "analytics"),
    ("settings", "Settings", "settings"),
    ("about", "About Project", "about"),
]


class SoundEffects:
    """Synthesizes retro arcade sound effects via NumPy (gracefully optional)."""

    def __init__(self, enabled: bool = True) -> None:
        self.available = False
        self.muted = not enabled
        self.sounds: Dict[str, pygame.mixer.Sound] = {}
        try:
            # FIX START: Stereo audio array correction
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            # FIX END
            self.available = True
            self.sounds["pellet"] = self._tone(540, 0.045, 0.14)
            self.sounds["power"] = self._sweep(320, 760, 0.18, 0.20)
            self.sounds["eat_ghost"] = self._sweep(480, 1180, 0.22, 0.24)
            self.sounds["death"] = self._sweep(520, 130, 0.42, 0.25)
            self.sounds["victory"] = self._sweep(440, 1320, 0.45, 0.22)
        except pygame.error:
            self.available = False

    @property
    def enabled(self) -> bool:
        return self.available and not self.muted

    def set_enabled(self, flag: bool) -> None:
        self.muted = not flag

    # FIX START: Stereo audio array correction
    @staticmethod
    def _get_mixer_params() -> Tuple[int, int]:
        """Ensure mixer is initialized and return (sample_rate, channels)."""
        mixer_info = pygame.mixer.get_init()
        if mixer_info is None:
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            mixer_info = pygame.mixer.get_init()
        if mixer_info is None:
            raise pygame.error("Pygame mixer failed to initialize.")
        freq, _, channels = mixer_info
        return int(freq), int(channels)

    @staticmethod
    def _to_mixer_sound(samples_1d: np.ndarray, channels: int) -> pygame.mixer.Sound:
        """Format 1D int16 samples to match mono (N,) or stereo (N, 2) mixer."""
        mono = np.ascontiguousarray(samples_1d, dtype=np.int16)
        if channels >= 2:
            stereo = np.column_stack((mono, mono))
            if channels > 2:
                stereo = np.tile(mono[:, np.newaxis], (1, channels))
            formatted = np.ascontiguousarray(stereo, dtype=np.int16)
        else:
            formatted = mono
        return pygame.sndarray.make_sound(formatted)

    @classmethod
    def _tone(cls, freq: float, duration: float, volume: float) -> pygame.mixer.Sound:
        sr, channels = cls._get_mixer_params()
        n = max(1, int(sr * duration))
        t = np.linspace(0.0, duration, n, False)
        wave = np.sin(2.0 * np.pi * freq * t) * np.linspace(1.0, 0.1, n)
        samples = (wave * 32767 * volume).astype(np.int16)
        return cls._to_mixer_sound(samples, channels)

    @classmethod
    def _sweep(cls, f0: float, f1: float, duration: float, volume: float) -> pygame.mixer.Sound:
        sr, channels = cls._get_mixer_params()
        n = max(1, int(sr * duration))
        t = np.linspace(0.0, duration, n, False)
        freqs = np.linspace(f0, f1, n)
        phase = 2.0 * np.pi * np.cumsum(freqs) / sr
        wave = np.sin(phase) * np.linspace(1.0, 0.08, n)
        samples = (wave * 32767 * volume).astype(np.int16)
        return cls._to_mixer_sound(samples, channels)
    # FIX END

    def play(self, name: str) -> None:
        if self.enabled and name in self.sounds:
            self.sounds[name].play()


class PacManGame:
    """Complete playable & autonomous Partially Observable Pac-Man Research Platform."""

    def __init__(
        self,
        headless: bool = False,
        initial_mode: str = "AI",
        sound_enabled: bool = True,
        ai_config: Optional[AIConfig] = None,
        output_dir: str = "outputs",
        initial_page: str = "overview",
    ) -> None:
        self.headless = headless
        self.output_dir = output_dir
        self.mode = initial_mode.upper()  # "HUMAN" or "AI"
        if self.mode not in ("HUMAN", "AI"):
            self.mode = "AI"

        self.ai_config = ai_config or AIConfig()
        self.maze = Maze()
        self.pacman = PacMan(self.maze)
        self.ghost_manager = GhostManager(self.maze)
        self.analytics = AnalyticsTracker(output_dir=output_dir)
        self.ai_agent = PartiallyObservableAIAgent(
            rows=self.maze.rows,
            cols=self.maze.cols,
            tunnel_row=self.maze.tunnel_row,
            ai_config=self.ai_config,
            total_walkable_hint=len(self.maze.walkable_cells),
            q_table_path=os.path.join(output_dir, "q_table.json"),
        )

        # Navigation & UX state
        self.active_page = initial_page
        self.nav_indicator_y: float = 0.0
        self.page_fade_timer: float = 0.0
        self.init_loading_timer: float = 0.0
        self.anim_ticks: float = 0.0
        self.belief_history_index: int = -1  # -1 = LIVE
        self.fullscreen: bool = False
        self.toasts = ToastManager()
        self.interactive_rects: List[InteractiveRect] = []
        self._dragging_slider: Optional[InteractiveRect] = None

        # Simulation state
        self.running = True
        self.started = False
        self.paused = False
        self.game_over = False
        self.victory = False
        self.show_graph_modal = False

        self.survival_time = 0.0
        self.total_moves = 0
        self.deaths = 0
        self.pellets_collected = 0
        self.high_score = 0
        self.human_explored: Set[Coord] = set()
        self.last_metrics: Optional[GameMetrics] = None
        self.graph_image_path: Optional[str] = None
        self.graph_surface: Optional[pygame.Surface] = None

        # Step event trackers for Q-learning & toast triggers
        self._step_ate_pellet = False
        self._step_ate_power = False
        self._step_ate_ghosts = 0
        self._step_died = False
        self._ai_initialized_tick = False

        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.fonts: Optional[ThemeFonts] = None
        self.sfx = SoundEffects(enabled=(sound_enabled and not headless))

        if not self.headless:
            self._init_pygame()

    def _init_pygame(self) -> None:
        pygame.init()
        pygame.display.set_caption("POMDP PAC-MAN AI — Autonomous Simulation & Research Lab")
        self.screen = pygame.display.set_mode(
            (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT),
            pygame.RESIZABLE,
        )
        self.clock = pygame.time.Clock()
        self.fonts = ThemeFonts()

    def reset_game(self, trigger_loader: bool = False) -> None:
        """Start or reset a Pac-Man simulation episode."""
        self.maze.reset()
        self.pacman.full_reset()
        self.ghost_manager.reset()
        self.ai_agent.reset_game()

        self.started = True
        self.paused = False
        self.game_over = False
        self.victory = False
        self.show_graph_modal = False
        self.survival_time = 0.0
        self.total_moves = 0
        self.deaths = 0
        self.pellets_collected = 0
        self.human_explored = {self.pacman.tile}
        self.last_metrics = None
        self.belief_history_index = -1

        self._step_ate_pellet = False
        self._step_ate_power = False
        self._step_ate_ghosts = 0
        self._step_died = False
        self._ai_initialized_tick = False

        if trigger_loader and not self.headless:
            self.init_loading_timer = 0.35

        self._check_pellet_consumption()
        if not self.headless:
            self.toasts.push(f"Simulation started ({self.mode} Mode)", NEON_CYAN)

    def switch_page(self, page_id: str) -> None:
        if page_id != self.active_page:
            self.active_page = page_id
            self.page_fade_timer = 0.16
            self.show_graph_modal = False

    # ------------------------------------------------------------------
    # Partial Observability Sensor (Strictly isolated from hidden ghosts)
    # ------------------------------------------------------------------
    def _has_line_of_sight(self, origin: Coord, target: Coord) -> bool:
        r0, c0 = origin
        r1, c1 = target
        dc = c1 - c0
        if r0 == self.maze.tunnel_row and r1 == self.maze.tunnel_row and abs(dc) > self.maze.cols // 2:
            dc = dc - self.maze.cols if dc > 0 else dc + self.maze.cols

        steps = max(abs(r1 - r0), abs(dc))
        if steps <= 1:
            return True
        for i in range(1, steps):
            t = i / steps
            rr = int(round(r0 + (r1 - r0) * t))
            cc = int(round(c0 + dc * t))
            if rr == self.maze.tunnel_row:
                cc = cc % self.maze.cols
            if self.maze.is_wall(rr, cc):
                return False
        return True

    def _build_observation(self) -> Observation:
        """Build a strictly partial Observation around Pac-Man's position."""
        origin = self.pacman.tile
        radius = self.ai_config.observation_radius

        visible_cells: Set[Coord] = set()
        visible_walls: Set[Coord] = set()
        visible_paths: Set[Coord] = set()
        visible_pellets: Set[Coord] = set()
        visible_power_pellets: Set[Coord] = set()

        for r in range(max(0, origin[0] - radius), min(self.maze.rows, origin[0] + radius + 1)):
            for dc in range(-radius, radius + 1):
                c = (origin[1] + dc) % self.maze.cols if r == self.maze.tunnel_row else origin[1] + dc
                if not self.maze.in_bounds(r, c):
                    continue
                if self.maze.manhattan_distance(origin, (r, c)) > radius:
                    continue
                if self.ai_config.use_line_of_sight and not self._has_line_of_sight(origin, (r, c)):
                    continue

                pos = (r, c)
                visible_cells.add(pos)
                if self.maze.walls[r, c]:
                    visible_walls.add(pos)
                else:
                    visible_paths.add(pos)
                    if pos in self.maze.pellets:
                        visible_pellets.add(pos)
                    if pos in self.maze.power_pellets:
                        visible_power_pellets.add(pos)

        visible_ghosts: List[Tuple[str, Coord, bool, bool]] = []
        for g in self.ghost_manager.ghosts:
            gtile = g.tile
            if gtile in visible_cells:
                visible_ghosts.append((g.ghost_id, gtile, g.is_frightened, g.is_eaten))

        return Observation(
            pacman_pos=origin,
            pacman_dir=self.pacman.direction,
            visible_cells=visible_cells,
            visible_walls=visible_walls,
            visible_paths=visible_paths,
            visible_pellets=visible_pellets,
            visible_power_pellets=visible_power_pellets,
            visible_ghosts=visible_ghosts,
            lives=self.pacman.lives,
            score=self.pacman.score,
            power_timer=self.pacman.power_timer,
            ate_pellet=self._step_ate_pellet,
            ate_power_pellet=self._step_ate_power,
            ate_ghost_count=self._step_ate_ghosts,
            died=self._step_died,
        )

    # ------------------------------------------------------------------
    # Simulation Step & Collisions
    # ------------------------------------------------------------------
    def _check_pellet_consumption(self) -> None:
        tile = self.pacman.tile
        kind = self.maze.eat_pellet_at(tile)
        if kind == "pellet":
            self.pacman.score += PELLET_SCORE
            self.pellets_collected += 1
            self._step_ate_pellet = True
            self.sfx.play("pellet")
        elif kind == "power":
            self.pacman.score += POWER_PELLET_SCORE
            self.pellets_collected += 1
            self.pacman.activate_power()
            self.ghost_manager.trigger_frightened(FRIGHTENED_DURATION)
            self._step_ate_power = True
            self.sfx.play("power")
            if not self.headless:
                self.toasts.push("Power Pellet! Ghosts are vulnerable (+50)", PACMAN_YELLOW)

        if self.pacman.score > self.high_score:
            self.high_score = self.pacman.score

    def _check_ghost_collisions(self) -> None:
        pr, pc = self.pacman.row_f, self.pacman.col_f
        for g in self.ghost_manager.ghosts:
            if g.is_eaten:
                continue
            dr = abs(pr - g.row_f)
            dc = abs(pc - g.col_f)
            if int(round(pr)) == self.maze.tunnel_row:
                dc = min(dc, self.maze.cols - dc)
            if math.hypot(dr, dc) < 0.62:
                if g.is_frightened:
                    g.set_eaten()
                    self.pacman.score += GHOST_EAT_SCORE
                    if self.pacman.score > self.high_score:
                        self.high_score = self.pacman.score
                    self._step_ate_ghosts += 1
                    self.sfx.play("eat_ghost")
                    if not self.headless:
                        self.toasts.push(f"Ate {g.name}! (+{GHOST_EAT_SCORE})", STATUS_GREEN)
                elif self.pacman.invulnerable_timer <= 0.0:
                    self.deaths += 1
                    self.pacman.lives -= 1
                    self._step_died = True
                    self.sfx.play("death")
                    if self.pacman.lives <= 0:
                        self.game_over = True
                        self._finalize_episode(won=False)
                        if not self.headless:
                            self.toasts.push("Game Over — Metrics saved to Analytics.", STATUS_RED)
                    else:
                        self.pacman.reset_position()
                        self.ghost_manager.reset()
                        self.ai_agent.notify_respawn()
                        if not self.headless:
                            self.toasts.push(f"Caught by {g.name}! Lives left: {self.pacman.lives}", STATUS_AMBER)
                    break

    def _current_mode_tag(self) -> str:
        if self.mode == "HUMAN":
            return "HUMAN"
        if self.ai_config.use_random_baseline:
            return "RANDOM"
        if not self.ai_config.use_belief_state and self.ai_config.use_astar:
            return "ASTAR"
        if self.ai_config.use_q_learning:
            return "AI+QL"
        return "AI"

    def _finalize_episode(self, won: bool) -> None:
        mode_tag = self._current_mode_tag()
        avg_dec = (
            float(np.mean(self.ai_agent.decision_times_ms))
            if self.ai_agent.decision_times_ms and self.mode != "HUMAN"
            else 0.0
        )
        explored_n = len(self.ai_agent.explored_cells) if self.mode != "HUMAN" else len(self.human_explored)
        exp_pct = min(100.0, 100.0 * explored_n / max(1, len(self.maze.walkable_cells)))

        metrics = GameMetrics(
            mode=mode_tag,
            total_score=self.pacman.score,
            pellets_collected=self.pellets_collected,
            total_pellets=self.maze.total_pellet_count,
            total_moves=self.total_moves,
            survival_time_sec=self.survival_time,
            deaths=self.deaths,
            avg_decision_time_ms=avg_dec,
            exploration_pct=exp_pct,
            successful_evasions=self.ai_agent.successful_evasions if self.mode != "HUMAN" else 0,
            won=won,
        )
        self.last_metrics = metrics
        self.analytics.add_record(metrics)
        self.graph_image_path = self.analytics.generate_performance_graphs()
        self.graph_surface = None
        if self.ai_config.use_q_learning and self.mode != "HUMAN":
            self.ai_agent.q_agent.save()

    def step(self, dt: float) -> None:
        """Advance one simulation frame."""
        if not self.started or self.paused or self.game_over or self.victory:
            return

        self.survival_time += dt

        if self.mode == "AI" and not self._ai_initialized_tick:
            obs = self._build_observation()
            action = self.ai_agent.decide(obs, is_new_tile=True)
            self.pacman.set_desired_direction(action)
            self._ai_initialized_tick = True

        entered_new_tile, cur_tile = self.pacman.update(dt)
        if entered_new_tile:
            self.total_moves += 1
            self.human_explored.add(cur_tile)

        self._check_pellet_consumption()
        self.ghost_manager.update(dt, self.pacman)
        self._check_ghost_collisions()

        if self.game_over:
            return

        if self.maze.remaining_pellets() == 0:
            self.victory = True
            self.sfx.play("victory")
            self._finalize_episode(won=True)
            if not self.headless:
                self.toasts.push("Victory! All pellets cleared!", STATUS_GREEN)
            return

        if self.mode == "AI":
            if entered_new_tile or not self.pacman.moving or self._step_died:
                obs = self._build_observation()
                action = self.ai_agent.decide(obs, is_new_tile=entered_new_tile)
                self.pacman.set_desired_direction(action)
                self._step_ate_pellet = False
                self._step_ate_power = False
                self._step_ate_ghosts = 0
                self._step_died = False
        else:
            obs = self._build_observation()
            self.human_explored.update(obs.visible_paths)
            self.ai_agent.debug.visible_cells = obs.visible_cells
            self.ai_agent.debug.explored_cells = set(self.human_explored)
            self.ai_agent.debug.visible_ghosts = obs.visible_ghosts
            self._step_ate_pellet = False
            self._step_ate_power = False
            self._step_ate_ghosts = 0
            self._step_died = False

    def run_headless_episode(self, max_seconds: float = 95.0, dt: float = 1.0 / 30.0) -> GameMetrics:
        """Run a full automated AI episode without rendering for testing & benchmarks."""
        self.reset_game(trigger_loader=False)
        steps = int(max_seconds / dt)
        for _ in range(steps):
            self.step(dt)
            if self.game_over or self.victory:
                break
        if self.last_metrics is None:
            self._finalize_episode(won=self.victory)
        assert self.last_metrics is not None
        return self.last_metrics

    def run_algorithm_comparison_suite(self) -> None:
        """Execute real headless episodes for Random, A*, POMDP, and POMDP+QL agents."""
        configs = [
            ("Random", AIConfig(observation_radius=self.ai_config.observation_radius, use_belief_state=False, use_astar=False, use_q_learning=False, use_random_baseline=True)),
            ("A* Only", AIConfig(observation_radius=self.ai_config.observation_radius, use_belief_state=False, use_astar=True, use_q_learning=False)),
            ("POMDP AI", AIConfig(observation_radius=self.ai_config.observation_radius, use_belief_state=True, use_astar=True, use_q_learning=False)),
            ("POMDP+QL", AIConfig(observation_radius=self.ai_config.observation_radius, use_belief_state=True, use_astar=True, use_q_learning=True)),
        ]
        for label, cfg in configs:
            runner = PacManGame(
                headless=True,
                initial_mode="AI",
                sound_enabled=False,
                ai_config=cfg,
                output_dir=self.output_dir,
            )
            # Share analytics tracker so records save cleanly together
            runner.analytics = self.analytics
            runner.run_headless_episode(max_seconds=55.0, dt=1.0 / 30.0)
        self.graph_image_path = self.analytics.generate_performance_graphs()
        self.graph_surface = None
        if not self.headless:
            self.toasts.push("Completed real 4-algorithm benchmark & updated charts!", ELECTRIC_PURPLE)

    # ------------------------------------------------------------------
    # Input & UI Actions
    # ------------------------------------------------------------------
    def _toggle_fullscreen(self) -> None:
        if self.screen is None:
            return
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(
                (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT),
                pygame.RESIZABLE,
            )

    def _handle_ui_action(self, action_id: str, payload: object = None) -> None:
        if action_id.startswith("nav_"):
            self.switch_page(action_id[4:])
        elif action_id == "goto_simulation":
            self.switch_page("simulation")
            if not self.started:
                self.reset_game(trigger_loader=True)
        elif action_id == "goto_brain":
            self.switch_page("brain")
        elif action_id == "goto_settings":
            self.switch_page("settings")
        elif action_id == "sim_start":
            self.reset_game(trigger_loader=True)
        elif action_id == "toggle_pause":
            if not self.started:
                self.reset_game(trigger_loader=True)
            else:
                self.paused = not self.paused
                self.toasts.push("Simulation Paused" if self.paused else "Simulation Resumed", STATUS_AMBER)
        elif action_id == "restart":
            self.reset_game(trigger_loader=True)
        elif action_id == "toggle_mode":
            self.mode = "HUMAN" if self.mode == "AI" else "AI"
            self.toasts.push(f"Switched to {self.mode} Mode", PACMAN_YELLOW if self.mode == "HUMAN" else NEON_CYAN)
        elif action_id == "set_speed" and isinstance(payload, (int, float)):
            self.ai_config.sim_speed = float(payload)
            self.toasts.push(f"Simulation Speed: {payload:g}x", ELECTRIC_PURPLE)
        elif action_id == "set_radius" and isinstance(payload, int):
            self.ai_config.observation_radius = payload
            self.toasts.push(f"Observation Radius: {payload} tiles", NEON_CYAN)
        elif action_id == "toggle_los":
            self.ai_config.use_line_of_sight = not self.ai_config.use_line_of_sight
        elif action_id == "toggle_belief":
            self.ai_config.use_belief_state = not self.ai_config.use_belief_state
            self.toasts.push(f"Bayesian Belief State: {'ON' if self.ai_config.use_belief_state else 'OFF'}", NEON_CYAN)
        elif action_id == "toggle_astar":
            self.ai_config.use_astar = not self.ai_config.use_astar
        elif action_id == "toggle_ql":
            self.ai_config.use_q_learning = not self.ai_config.use_q_learning
            self.toasts.push(f"Q-Learning: {'ON' if self.ai_config.use_q_learning else 'OFF'}", ELECTRIC_PURPLE)
        elif action_id == "toggle_overlay":
            self.ai_config.show_ai_overlay = not self.ai_config.show_ai_overlay
        elif action_id == "toggle_beginner":
            self.ai_config.beginner_mode = not self.ai_config.beginner_mode
            self.toasts.push(f"Beginner Explanation Mode: {'ON' if self.ai_config.beginner_mode else 'OFF'}", STATUS_GREEN)
        elif action_id == "toggle_debug_ghosts":
            self.ai_config.show_debug_hidden_ghosts = not self.ai_config.show_debug_hidden_ghosts
        elif action_id == "toggle_sound":
            self.sfx.set_enabled(not self.sfx.enabled)
            self.toasts.push(f"Sound: {'ON' if self.sfx.enabled else 'OFF'}", NEON_CYAN)
        elif action_id == "toggle_fullscreen":
            self._toggle_fullscreen()
        elif action_id == "belief_live":
            self.belief_history_index = -1
        elif action_id == "scrub_belief_history" and isinstance(payload, pygame.Rect):
            self._scrub_belief_slider(payload, pygame.mouse.get_pos()[0])
        elif action_id == "run_algo_benchmark":
            self.run_algorithm_comparison_suite()
        elif action_id == "export_graphs":
            if self.analytics.records:
                self.graph_image_path = self.analytics.generate_performance_graphs()
                self.graph_surface = None
                self.show_graph_modal = True
                self.toasts.push("Matplotlib graphs exported & opened!", STATUS_GREEN)
            else:
                self.toasts.push("Run at least 1 game or benchmark first!", STATUS_AMBER)
        elif action_id == "clear_history":
            self.analytics.clear_history()
            self.toasts.push("Cleared session analytics history.", STATUS_RED)
        elif action_id == "close_modal":
            self.show_graph_modal = False

    def _scrub_belief_slider(self, track: pygame.Rect, mouse_x: int) -> None:
        n = len(self.ai_agent.belief_history)
        if n <= 1:
            self.belief_history_index = -1
            return
        frac = max(0.0, min(1.0, (mouse_x - track.x) / max(1, track.width)))
        idx = int(round(frac * (n - 1)))
        self.belief_history_index = -1 if idx >= n - 1 else idx

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.VIDEORESIZE and not self.fullscreen:
                w = max(MIN_WINDOW_WIDTH, event.w)
                h = max(MIN_WINDOW_HEIGHT, event.h)
                self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.show_graph_modal:
                        self.show_graph_modal = False
                    elif self.fullscreen:
                        self._toggle_fullscreen()
                    else:
                        self.running = False
                elif event.key == pygame.K_F11:
                    self._toggle_fullscreen()
                elif event.key == pygame.K_SPACE:
                    self._handle_ui_action("toggle_pause")
                elif event.key == pygame.K_r:
                    self._handle_ui_action("restart")
                elif event.key == pygame.K_m:
                    self._handle_ui_action("toggle_mode")
                elif pygame.K_1 <= event.key <= pygame.K_8:
                    idx = event.key - pygame.K_1
                    self.switch_page(NAV_ITEMS[idx][0])

                if self.mode == "HUMAN":
                    if event.key in (pygame.K_UP, pygame.K_w):
                        self.pacman.set_desired_direction("UP")
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        self.pacman.set_desired_direction("DOWN")
                    elif event.key in (pygame.K_LEFT, pygame.K_a):
                        self.pacman.set_desired_direction("LEFT")
                    elif event.key in (pygame.K_RIGHT, pygame.K_d):
                        self.pacman.set_desired_direction("RIGHT")

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                # Check top-most interactive hits in reverse draw order
                for item in reversed(self.interactive_rects):
                    if item.rect.collidepoint(mx, my):
                        if item.action_id == "scrub_belief_history":
                            self._dragging_slider = item
                        self._handle_ui_action(item.action_id, item.payload)
                        break

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self._dragging_slider = None

            if event.type == pygame.MOUSEMOTION and self._dragging_slider is not None:
                if isinstance(self._dragging_slider.payload, pygame.Rect):
                    self._scrub_belief_slider(self._dragging_slider.payload, event.pos[0])

    # ------------------------------------------------------------------
    # Shell Chrome & Rendering
    # ------------------------------------------------------------------
    def _draw_top_bar(self, surface: pygame.Surface, mouse_pos: Tuple[int, int]) -> None:
        assert self.fonts is not None
        sw, _ = surface.get_size()
        bar = pygame.Rect(0, 0, sw, TOP_BAR_HEIGHT)
        pygame.draw.rect(surface, BG_NAV, bar)
        pygame.draw.line(surface, BORDER_SUBTLE, (0, bar.bottom - 1), (sw, bar.bottom - 1), 1)

        # Pac-Man inspired neon logo
        draw_icon(surface, "simulation", 26, bar.centery, 22, PACMAN_YELLOW)
        pygame.draw.circle(surface, NEON_CYAN, (26, bar.centery), 14, width=1)
        surface.blit(self.fonts.h1.render("POMDP PAC-MAN AI", True, TEXT_PRIMARY), (48, 16))

        # Status Indicator
        if self.paused:
            st_txt, st_col = "SIMULATION PAUSED", STATUS_AMBER
        elif self.mode == "AI":
            st_txt, st_col = "AI SYSTEM ONLINE", STATUS_GREEN
        else:
            st_txt, st_col = "HUMAN OPERATOR ACTIVE", PACMAN_YELLOW

        x_badge = 258
        w1 = draw_badge(surface, self.fonts.small, x_badge, 18, st_txt, st_col, dot=True)
        mode_lbl = f"MODE: {self.mode}"
        draw_badge(surface, self.fonts.small, x_badge + w1 + 10, 18, mode_lbl, NEON_CYAN if self.mode == "AI" else PACMAN_YELLOW)

        # Right-side utility buttons: Beginner Toggle, Sound, Settings, Fullscreen
        rx = sw - 16
        fs_rect = pygame.Rect(rx - 34, 13, 34, 32)
        draw_button(surface, self.fonts, fs_rect, "", accent=NEON_CYAN, active=self.fullscreen, hovered=fs_rect.collidepoint(mouse_pos), icon="fullscreen")
        self.interactive_rects.append(InteractiveRect(fs_rect, "toggle_fullscreen", "Toggle Fullscreen (F11)."))

        snd_rect = pygame.Rect(fs_rect.x - 42, 13, 34, 32)
        draw_button(surface, self.fonts, snd_rect, "", accent=NEON_CYAN, active=self.sfx.enabled, hovered=snd_rect.collidepoint(mouse_pos), icon="sound_on" if self.sfx.enabled else "sound_off")
        self.interactive_rects.append(InteractiveRect(snd_rect, "toggle_sound", "Toggle arcade sound effects."))

        set_rect = pygame.Rect(snd_rect.x - 42, 13, 34, 32)
        draw_button(surface, self.fonts, set_rect, "", accent=ELECTRIC_PURPLE, active=(self.active_page == "settings"), hovered=set_rect.collidepoint(mouse_pos), icon="settings")
        self.interactive_rects.append(InteractiveRect(set_rect, "goto_settings", "Open AI & Visual Settings."))

        beg_rect = pygame.Rect(set_rect.x - 134, 13, 124, 32)
        draw_button(
            surface,
            self.fonts,
            beg_rect,
            "Beginner Mode",
            accent=STATUS_GREEN,
            active=self.ai_config.beginner_mode,
            hovered=beg_rect.collidepoint(mouse_pos),
        )
        self.interactive_rects.append(InteractiveRect(beg_rect, "toggle_beginner", "Toggle beginner-friendly AI explanations across all pages."))

    def _draw_sidebar(self, surface: pygame.Surface, mouse_pos: Tuple[int, int]) -> int:
        assert self.fonts is not None
        sw, sh = surface.get_size()
        compact = sw < 1140
        sb_w = SIDEBAR_COMPACT_WIDTH if compact else SIDEBAR_WIDTH
        sb_rect = pygame.Rect(0, TOP_BAR_HEIGHT, sb_w, sh - TOP_BAR_HEIGHT)
        pygame.draw.rect(surface, BG_NAV, sb_rect)
        pygame.draw.line(surface, BORDER_SUBTLE, (sb_rect.right - 1, sb_rect.top), (sb_rect.right - 1, sb_rect.bottom), 1)

        # Animated active indicator target
        active_idx = next((i for i, (pid, _, _) in enumerate(NAV_ITEMS) if pid == self.active_page), 0)
        target_y = float(TOP_BAR_HEIGHT + 18 + active_idx * 46)
        if self.nav_indicator_y == 0.0:
            self.nav_indicator_y = target_y
        else:
            self.nav_indicator_y += (target_y - self.nav_indicator_y) * 0.28

        pygame.draw.rect(surface, NEON_CYAN, pygame.Rect(2, int(self.nav_indicator_y) + 6, 3, 26), border_radius=2)

        for idx, (pid, label, icn) in enumerate(NAV_ITEMS):
            iy = TOP_BAR_HEIGHT + 18 + idx * 46
            item_rect = pygame.Rect(10, iy, sb_w - 20, 38)
            is_act = pid == self.active_page
            is_hov = item_rect.collidepoint(mouse_pos)

            if is_act:
                pygame.draw.rect(surface, (16, 33, 56), item_rect, border_radius=8)
                pygame.draw.rect(surface, NEON_CYAN, item_rect, width=1, border_radius=8)
            elif is_hov:
                pygame.draw.rect(surface, BG_CARD_HOVER, item_rect, border_radius=8)

            icon_col = NEON_CYAN if is_act else (TEXT_PRIMARY if is_hov else TEXT_SECONDARY)
            draw_icon(surface, icn, item_rect.x + 18, item_rect.centery, 15, icon_col)
            if not compact:
                txt_col = TEXT_PRIMARY if (is_act or is_hov) else TEXT_SECONDARY
                surface.blit(self.fonts.h3.render(label, True, txt_col), (item_rect.x + 38, item_rect.y + 10))

            self.interactive_rects.append(InteractiveRect(item_rect, f"nav_{pid}", f"Switch to {label} ({idx + 1})."))

        if not compact:
            foot = self.fonts.mono_sm.render("v2.0 | POMDP Lab", True, TEXT_MUTED)
            surface.blit(foot, (16, sh - 26))

        return sb_w

    def _draw_end_overlay(self, surface: pygame.Surface) -> None:
        assert self.fonts is not None
        sw, sh = surface.get_size()
        overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
        overlay.fill((5, 9, 18, 195))
        surface.blit(overlay, (0, 0))

        box = pygame.Rect(sw // 2 - 260, sh // 2 - 200, 520, 400)
        accent = STATUS_GREEN if self.victory else STATUS_RED
        draw_card(surface, box, bg=BG_SURFACE, glow=accent, radius=12)

        heading = "VICTORY! ALL PELLETS COLLECTED" if self.victory else "SIMULATION ENDED"
        h_surf = self.fonts.h1.render(heading, True, accent)
        surface.blit(h_surf, (box.centerx - h_surf.get_width() // 2, box.y + 22))

        m = self.last_metrics
        if m:
            lines = [
                f"Agent Mode:           {m.mode}",
                f"Total Score:          {m.total_score}",
                f"Pellets Collected:    {m.pellets_collected} / {m.total_pellets}",
                f"Survival Time:        {m.survival_time_sec:.2f} s",
                f"Deaths:               {m.deaths}",
                f"Avg Decision Time:    {m.avg_decision_time_ms:.3f} ms",
                f"Maze Exploration:     {m.exploration_pct:.1f}%",
                f"Ghost Evasions:       {m.successful_evasions}",
            ]
            cy = box.y + 72
            for ln in lines:
                surface.blit(self.fonts.mono.render(ln, True, TEXT_PRIMARY), (box.x + 52, cy))
                cy += 27

        mouse_pos = pygame.mouse.get_pos()
        r_btn = pygame.Rect(box.x + 52, box.bottom - 60, 190, 38)
        a_btn = pygame.Rect(box.right - 242, box.bottom - 60, 190, 38)
        draw_button(surface, self.fonts, r_btn, "Play Again (R)", accent=NEON_CYAN, hovered=r_btn.collidepoint(mouse_pos), icon="restart", primary=True)
        draw_button(surface, self.fonts, a_btn, "View Analytics", accent=ELECTRIC_PURPLE, hovered=a_btn.collidepoint(mouse_pos), icon="analytics")
        self.interactive_rects.append(InteractiveRect(r_btn, "restart", "Start a new episode."))
        self.interactive_rects.append(InteractiveRect(a_btn, "nav_analytics", "Inspect full performance charts."))

    def _draw_graph_modal(self, surface: pygame.Surface) -> None:
        assert self.fonts is not None
        sw, sh = surface.get_size()
        overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
        overlay.fill((5, 9, 18, 210))
        surface.blit(overlay, (0, 0))

        box = pygame.Rect(70, 50, sw - 140, sh - 100)
        draw_card(surface, box, bg=BG_SURFACE, glow=NEON_CYAN, radius=12)

        if self.graph_surface is None and self.graph_image_path and os.path.exists(self.graph_image_path):
            loaded = pygame.image.load(self.graph_image_path)
            self.graph_surface = pygame.transform.smoothscale(loaded, (box.width - 28, box.height - 64))
        if self.graph_surface:
            surface.blit(self.graph_surface, (box.x + 14, box.y + 14))

        cls_btn = pygame.Rect(box.centerx - 80, box.bottom - 42, 160, 30)
        draw_button(surface, self.fonts, cls_btn, "Close Preview (Esc)", accent=PACMAN_YELLOW, hovered=cls_btn.collidepoint(pygame.mouse.get_pos()))
        self.interactive_rects.append(InteractiveRect(cls_btn, "close_modal", "Close graph modal."))

    def render(self) -> None:
        if self.screen is None or self.fonts is None:
            return
        self.interactive_rects = []
        mouse_pos = pygame.mouse.get_pos()
        sw, sh = self.screen.get_size()

        self.screen.fill(BG_DEEP)
        sb_w = self._draw_sidebar(self.screen, mouse_pos)
        self._draw_top_bar(self.screen, mouse_pos)

        content_area = pygame.Rect(sb_w, TOP_BAR_HEIGHT, sw - sb_w, sh - TOP_BAR_HEIGHT)

        # Render Active Page
        if self.active_page == "overview":
            self.interactive_rects.extend(
                render_overview_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.analytics.get_overview_stats(),
                    self.ai_config,
                    mouse_pos,
                    self.anim_ticks,
                )
            )
        elif self.active_page == "simulation":
            self.interactive_rects.extend(
                render_simulation_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.maze,
                    self.pacman,
                    self.ghost_manager,
                    self.ai_config,
                    self.ai_agent.debug,
                    self.mode,
                    self.paused,
                    self.started,
                    self.survival_time,
                    self.pellets_collected,
                    len(self.human_explored),
                    mouse_pos,
                    self.anim_ticks,
                )
            )
            if self.game_over or self.victory:
                self._draw_end_overlay(self.screen)
        elif self.active_page == "brain":
            self.interactive_rects.extend(
                render_ai_brain_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.ai_agent,
                    self.ai_config,
                    mouse_pos,
                )
            )
        elif self.active_page == "belief":
            ctrls, _ = render_belief_state_page(
                self.screen,
                content_area,
                self.fonts,
                self.maze,
                self.ai_agent,
                self.ghost_manager,
                self.ai_config,
                self.belief_history_index,
                mouse_pos,
            )
            self.interactive_rects.extend(ctrls)
        elif self.active_page == "path":
            self.interactive_rects.extend(
                render_path_planning_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.maze,
                    self.pacman,
                    self.ai_agent,
                    self.ai_config,
                    mouse_pos,
                    self.anim_ticks,
                )
            )
        elif self.active_page == "analytics":
            self.interactive_rects.extend(
                render_analytics_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.analytics,
                    mouse_pos,
                )
            )
        elif self.active_page == "settings":
            self.interactive_rects.extend(
                render_settings_page(
                    self.screen,
                    content_area,
                    self.fonts,
                    self.ai_config,
                    self.sfx.enabled,
                    mouse_pos,
                )
            )
        elif self.active_page == "about":
            self.interactive_rects.extend(render_about_page(self.screen, content_area, self.fonts))

        # Smooth page transition fade
        if self.page_fade_timer > 0.0:
            alpha = int(min(180, (self.page_fade_timer / 0.16) * 140))
            fade = pygame.Surface(content_area.size, pygame.SRCALPHA)
            fade.fill((*BG_DEEP, alpha))
            self.screen.blit(fade, content_area.topleft)

        # AI Initialization Loading Animation overlay
        if self.init_loading_timer > 0.0:
            prog = 1.0 - (self.init_loading_timer / 0.35)
            l_box = pygame.Rect(content_area.centerx - 160, content_area.centery - 42, 320, 84)
            draw_card(self.screen, l_box, bg=BG_CARD, glow=NEON_CYAN)
            lbl = self.fonts.h3.render("INITIALIZING POMDP BELIEF ENGINE...", True, NEON_CYAN)
            self.screen.blit(lbl, (l_box.centerx - lbl.get_width() // 2, l_box.y + 18))
            bar_bg = pygame.Rect(l_box.x + 24, l_box.y + 48, l_box.width - 48, 10)
            pygame.draw.rect(self.screen, BG_DEEP, bar_bg, border_radius=5)
            pygame.draw.rect(self.screen, NEON_CYAN, pygame.Rect(bar_bg.x, bar_bg.y, max(8, int(bar_bg.width * prog)), 10), border_radius=5)

        if self.show_graph_modal:
            self._draw_graph_modal(self.screen)

        self.toasts.draw(self.screen, self.fonts)

        # Hover tooltip (show on hovered interactive control, especially helpful in Beginner Mode)
        hovered_tip = ""
        for item in reversed(self.interactive_rects):
            if item.rect.collidepoint(mouse_pos) and item.tooltip:
                hovered_tip = item.tooltip
                break
        if hovered_tip:
            draw_tooltip(self.screen, self.fonts, hovered_tip, mouse_pos)

        pygame.display.flip()

    def run(self) -> None:
        """Run the interactive Pygame main loop."""
        # Prime an initial observation snapshot so AI Brain / Belief / Path pages have live state immediately
        self.reset_game(trigger_loader=False)
        if self.mode == "AI":
            obs = self._build_observation()
            action = self.ai_agent.decide(obs, is_new_tile=True)
            self.pacman.set_desired_direction(action)
            self._ai_initialized_tick = True
        self.started = False  # Land cleanly on Overview until user clicks Start Simulation or switches to Game Simulation

        assert self.clock is not None
        while self.running:
            dt = min(0.05, self.clock.tick(FPS) / 1000.0)
            self.anim_ticks += dt
            if self.page_fade_timer > 0.0:
                self.page_fade_timer = max(0.0, self.page_fade_timer - dt)
            if self.init_loading_timer > 0.0:
                self.init_loading_timer = max(0.0, self.init_loading_timer - dt)
            self.toasts.update(dt)

            self._handle_events()
            # Auto-start simulation if user navigates directly to Game Simulation
            if self.active_page == "simulation" and not self.started:
                self.reset_game(trigger_loader=True)

            if not self.show_graph_modal and self.init_loading_timer <= 0.0:
                # Apply speed multiplier cleanly via substeps to keep collision accuracy
                sim_dt = dt * self.ai_config.sim_speed
                if sim_dt > 0.03:
                    half = sim_dt * 0.5
                    self.step(half)
                    self.step(half)
                else:
                    self.step(sim_dt)

            self.render()
        pygame.quit()
