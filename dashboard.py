"""Pygame AI Observation, Belief Heatmap, and Decision Dashboard."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pygame

from ai_agent import AIDecisionDebug
from config import (
    COLOR_ACCENT,
    COLOR_BORDER,
    COLOR_DANGER,
    COLOR_DANGEROUS_CELL,
    COLOR_ESTIMATED_GHOST,
    COLOR_EXPLORED,
    COLOR_PANEL,
    COLOR_PANEL_ALT,
    COLOR_PLANNED_PATH,
    COLOR_PURPLE,
    COLOR_SUCCESS,
    COLOR_TARGET_PELLET,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COLOR_UNEXPLORED,
    COLOR_VISIBLE,
    COLOR_WARNING,
    GHOST_COLORS,
    AIConfig,
)
from maze import Maze


def _wrap_text(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if font.size(trial)[0] <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class AIDashboard:
    """Renders the right-side Partial Observability & Belief-State Dashboard."""

    def __init__(self, rect: pygame.Rect, maze: Maze) -> None:
        self.rect = rect
        self.maze = maze
        self.font_title = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_section = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 12)
        self.font_mono = pygame.font.SysFont("consolas", 12)
        self.font_small = pygame.font.SysFont("segoeui", 11)

    def draw(
        self,
        surface: pygame.Surface,
        mode_name: str,
        ai_config: AIConfig,
        debug: AIDecisionDebug,
        pacman_tile: Tuple[int, int],
        score: int,
        survival_time: float,
        human_explored_count: int,
        comparison_summary: Optional[Dict[str, str]] = None,
    ) -> None:
        # Outer dashboard container
        pygame.draw.rect(surface, COLOR_PANEL, self.rect, border_radius=10)
        pygame.draw.rect(surface, COLOR_BORDER, self.rect, width=1, border_radius=10)

        x0 = self.rect.x + 12
        y0 = self.rect.y + 10
        inner_w = self.rect.width - 24

        # 1. Header & Mode Pill
        title_surf = self.font_title.render("AI OBSERVATION & BELIEF DASHBOARD", True, COLOR_TEXT)
        surface.blit(title_surf, (x0, y0))

        badge_y = y0 + 24
        ai_mode_label = self._describe_ai_mode(mode_name, ai_config)
        self._draw_pill(surface, x0, badge_y, ai_mode_label, COLOR_ACCENT)
        rad_label = f"FOV Radius: {ai_config.observation_radius} tiles ({'LOS' if ai_config.use_line_of_sight else 'Radial'})"
        self._draw_pill(surface, x0 + 235, badge_y, rad_label, COLOR_PURPLE)

        # 2. Middle Split: Left = Belief Heatmap, Right = Telemetry & Ghosts
        mid_y = badge_y + 30
        heatmap_box = pygame.Rect(x0, mid_y, 224, 246)
        self._draw_card(surface, heatmap_box)
        self._draw_belief_heatmap(surface, heatmap_box, debug, pacman_tile, mode_name)

        right_x = heatmap_box.right + 10
        right_w = inner_w - heatmap_box.width - 10

        # Telemetry Card
        tel_box = pygame.Rect(right_x, mid_y, right_w, 124)
        self._draw_card(surface, tel_box)
        self._draw_telemetry(surface, tel_box, debug, score, survival_time, human_explored_count, mode_name)

        # Ghosts Card
        ghost_box = pygame.Rect(right_x, tel_box.bottom + 8, right_w, 114)
        self._draw_card(surface, ghost_box)
        self._draw_ghost_tracking(surface, ghost_box, debug, mode_name, ai_config)

        # 3. Decision Explanation Card
        expl_y = heatmap_box.bottom + 10
        expl_box = pygame.Rect(x0, expl_y, inner_w, 86)
        self._draw_card(surface, expl_box)
        self._draw_explanation(surface, expl_box, debug, mode_name)

        # 4. Legend & Comparison Snapshot Card
        leg_y = expl_box.bottom + 10
        leg_h = self.rect.bottom - leg_y - 10
        leg_box = pygame.Rect(x0, leg_y, inner_w, max(80, leg_h))
        self._draw_card(surface, leg_box)
        self._draw_legend_and_compare(surface, leg_box, comparison_summary, ai_config)

    def _describe_ai_mode(self, mode_name: str, ai_config: AIConfig) -> str:
        if mode_name == "HUMAN":
            return "Mode: Manual Human Control"
        parts = []
        if ai_config.use_belief_state:
            parts.append("Bayesian Belief")
        if ai_config.use_astar:
            parts.append("A*")
        if ai_config.use_q_learning:
            parts.append("Q-Learning")
        return "AI: " + (" + ".join(parts) if parts else "Greedy Baseline")

    def _draw_card(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        pygame.draw.rect(surface, COLOR_PANEL_ALT, rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_BORDER, rect, width=1, border_radius=8)

    def _draw_pill(
        self, surface: pygame.Surface, x: int, y: int, text: str, accent: Tuple[int, int, int]
    ) -> None:
        txt = self.font_small.render(text, True, COLOR_TEXT)
        pill_rect = pygame.Rect(x, y, txt.get_width() + 16, 22)
        bg = (max(12, accent[0] // 5), max(16, accent[1] // 5), max(24, accent[2] // 5))
        pygame.draw.rect(surface, bg, pill_rect, border_radius=11)
        pygame.draw.rect(surface, accent, pill_rect, width=1, border_radius=11)
        surface.blit(txt, (pill_rect.x + 8, pill_rect.y + 3))

    def _draw_belief_heatmap(
        self,
        surface: pygame.Surface,
        box: pygame.Rect,
        debug: AIDecisionDebug,
        pacman_tile: Tuple[int, int],
        mode_name: str,
    ) -> None:
        lbl = self.font_section.render("Belief-State & Fog Heatmap", True, COLOR_TEXT)
        surface.blit(lbl, (box.x + 10, box.y + 6))

        cell_px = 9
        grid_w = self.maze.cols * cell_px
        gx0 = box.x + (box.width - grid_w) // 2
        gy0 = box.y + 28

        planned_set = set(debug.planned_path)
        est_map = {eg.map_pos: eg for eg in debug.estimated_ghosts if not eg.is_visible}
        vis_ghost_positions = {g_pos: gid for gid, g_pos, _, _ in debug.visible_ghosts}

        for r in range(self.maze.rows):
            for c in range(self.maze.cols):
                pos = (r, c)
                cx = gx0 + c * cell_px
                cy = gy0 + r * cell_px
                rect = pygame.Rect(cx, cy, cell_px - 1, cell_px - 1)

                if mode_name == "HUMAN":
                    # In Human mode, show maze structure + visible radius
                    if self.maze.walls[r, c]:
                        color = (26, 36, 62)
                    elif pos in debug.visible_cells:
                        color = COLOR_VISIBLE
                    elif pos in debug.explored_cells:
                        color = COLOR_EXPLORED
                    else:
                        color = COLOR_UNEXPLORED
                else:
                    if pos in debug.known_walls:
                        color = (26, 36, 62)
                    elif pos in debug.visible_cells:
                        color = COLOR_VISIBLE
                    elif pos in debug.explored_cells:
                        color = COLOR_EXPLORED
                    else:
                        color = COLOR_UNEXPLORED

                    # Overlay belief danger intensity
                    if debug.danger_map is not None and pos not in debug.known_walls:
                        d_val = float(debug.danger_map[r, c])
                        if d_val > 0.10:
                            alpha = min(1.0, d_val * 1.15)
                            color = (
                                int(color[0] * (1 - alpha) + COLOR_DANGEROUS_CELL[0] * alpha),
                                int(color[1] * (1 - alpha) + COLOR_DANGEROUS_CELL[1] * alpha),
                                int(color[2] * (1 - alpha) + COLOR_DANGEROUS_CELL[2] * alpha),
                            )

                pygame.draw.rect(surface, color, rect)

                if pos in planned_set:
                    pygame.draw.rect(surface, COLOR_PLANNED_PATH, rect.inflate(-3, -3))

                if debug.target_cell == pos:
                    pygame.draw.rect(surface, COLOR_TARGET_PELLET, rect, width=1)

                if pos in est_map and mode_name != "HUMAN":
                    pygame.draw.circle(
                        surface, COLOR_ESTIMATED_GHOST, (cx + cell_px // 2, cy + cell_px // 2), 3
                    )

                if pos in vis_ghost_positions:
                    gid = vis_ghost_positions[pos]
                    pygame.draw.circle(
                        surface, GHOST_COLORS.get(gid, COLOR_DANGER), (cx + cell_px // 2, cy + cell_px // 2), 4
                    )

        # Pac-Man marker
        pr, pc = pacman_tile
        px = gx0 + pc * cell_px + cell_px // 2
        py = gy0 + pr * cell_px + cell_px // 2
        pygame.draw.circle(surface, COLOR_WARNING, (px, py), 4)

        sub = self.font_small.render("Live partial FOV + HMM danger", True, COLOR_TEXT_MUTED)
        surface.blit(sub, (box.x + 18, gy0 + self.maze.rows * cell_px + 6))

    def _draw_telemetry(
        self,
        surface: pygame.Surface,
        box: pygame.Rect,
        debug: AIDecisionDebug,
        score: int,
        survival_time: float,
        human_explored_count: int,
        mode_name: str,
    ) -> None:
        x = box.x + 10
        y = box.y + 6
        surface.blit(self.font_section.render("Agent Telemetry", True, COLOR_TEXT), (x, y))

        explored_n = len(debug.explored_cells) if mode_name != "HUMAN" else human_explored_count
        explored_pct = min(100.0, 100.0 * explored_n / max(1, len(self.maze.walkable_cells)))
        tgt_str = str(debug.target_cell) if debug.target_cell else "None"
        action_str = debug.selected_action if mode_name != "HUMAN" else "MANUAL"

        rows = [
            ("Action:", action_str, COLOR_ACCENT),
            ("Target Pellet:", tgt_str, COLOR_WARNING),
            ("Explored:", f"{explored_n} cells ({explored_pct:.1f}%)", COLOR_SUCCESS),
            ("Score / Time:", f"{score} pts  |  {survival_time:.1f}s", COLOR_TEXT),
            ("Escape / Latency:", f"{debug.escape_routes} routes | {debug.decision_time_ms:.2f} ms", COLOR_TEXT_MUTED),
        ]
        cy = y + 22
        for label, val, val_color in rows:
            l_surf = self.font_small.render(label, True, COLOR_TEXT_MUTED)
            v_surf = self.font_mono.render(val, True, val_color)
            surface.blit(l_surf, (x, cy))
            surface.blit(v_surf, (x + 102, cy))
            cy += 19

    def _draw_ghost_tracking(
        self,
        surface: pygame.Surface,
        box: pygame.Rect,
        debug: AIDecisionDebug,
        mode_name: str,
        ai_config: AIConfig,
    ) -> None:
        x = box.x + 10
        y = box.y + 6
        surface.blit(self.font_section.render("Ghost Visibility & Belief Estimates", True, COLOR_TEXT), (x, y))

        cy = y + 24
        if mode_name == "HUMAN":
            vis_names = ", ".join(gid.title() for gid, _, _, _ in debug.visible_ghosts) or "None in FOV"
            surface.blit(self.font_body.render(f"Visible Ghosts: {vis_names}", True, COLOR_TEXT_MUTED), (x, cy))
            surface.blit(self.font_small.render("Switch to AI Mode to view Bayesian estimates.", True, COLOR_TEXT_MUTED), (x, cy + 22))
            return

        if not ai_config.use_belief_state:
            vis_txt = ", ".join(f"{gid.title()}@{pos}" for gid, pos, _, _ in debug.visible_ghosts) or "None"
            surface.blit(self.font_body.render(f"Visible: {vis_txt}", True, COLOR_TEXT), (x, cy))
            surface.blit(self.font_small.render("Belief Tracking DISABLED (ablation mode).", True, COLOR_WARNING), (x, cy + 22))
            return

        vis_map = {gid: pos for gid, pos, _, _ in debug.visible_ghosts}
        for eg in debug.estimated_ghosts:
            col = GHOST_COLORS.get(eg.ghost_id, COLOR_TEXT)
            pygame.draw.circle(surface, col, (x + 6, cy + 7), 5)
            if eg.ghost_id in vis_map:
                status = f"VISIBLE at {vis_map[eg.ghost_id]}"
                s_col = COLOR_SUCCESS
            else:
                status = f"Est {eg.map_pos}  ({eg.confidence * 100:.0f}%)"
                s_col = COLOR_ESTIMATED_GHOST if eg.confidence >= 0.15 else COLOR_TEXT_MUTED
            name_surf = self.font_small.render(f"{eg.ghost_id.title():7s}", True, COLOR_TEXT)
            stat_surf = self.font_mono.render(status, True, s_col)
            surface.blit(name_surf, (x + 16, cy))
            surface.blit(stat_surf, (x + 76, cy))
            cy += 20

    def _draw_explanation(
        self, surface: pygame.Surface, box: pygame.Rect, debug: AIDecisionDebug, mode_name: str
    ) -> None:
        x = box.x + 12
        y = box.y + 8
        surface.blit(self.font_section.render("Real-Time AI Decision Explanation", True, COLOR_ACCENT), (x, y))

        text = (
            "Human Player Mode active. Use Arrow Keys or WASD to control Pac-Man."
            if mode_name == "HUMAN"
            else debug.explanation
        )
        lines = _wrap_text(text, self.font_body, box.width - 24)
        cy = y + 24
        for line in lines[:3]:
            surface.blit(self.font_body.render(line, True, COLOR_TEXT), (x, cy))
            cy += 18

    def _draw_legend_and_compare(
        self,
        surface: pygame.Surface,
        box: pygame.Rect,
        comparison_summary: Optional[Dict[str, str]],
        ai_config: AIConfig,
    ) -> None:
        x = box.x + 12
        y = box.y + 8
        surface.blit(self.font_section.render("Color Key & Session Comparison", True, COLOR_TEXT), (x, y))

        legend_items = [
            (COLOR_VISIBLE, "Visible FOV"),
            (COLOR_EXPLORED, "Explored"),
            (COLOR_UNEXPLORED, "Unexplored"),
            (COLOR_DANGEROUS_CELL, "Danger Cell"),
            (COLOR_ESTIMATED_GHOST, "Est. Ghost"),
            (COLOR_PLANNED_PATH, "A* Path"),
            (COLOR_TARGET_PELLET, "Target"),
        ]
        lx = x
        ly = y + 26
        for idx, (col, label) in enumerate(legend_items):
            if idx == 4:
                lx = x
                ly += 20
            pygame.draw.rect(surface, col, pygame.Rect(lx, ly + 2, 11, 11), border_radius=2)
            t_surf = self.font_small.render(label, True, COLOR_TEXT_MUTED)
            surface.blit(t_surf, (lx + 15, ly))
            lx += 115 if idx < 4 else 125

        comp_y = y + 68
        if comparison_summary:
            line1 = comparison_summary.get("line1", "")
            line2 = comparison_summary.get("line2", "")
            surface.blit(self.font_mono.render(line1, True, COLOR_ACCENT), (x, comp_y))
            surface.blit(self.font_mono.render(line2, True, COLOR_SUCCESS), (x, comp_y + 18))
        else:
            q_status = f"Q-Learning: {'ON' if ai_config.use_q_learning else 'OFF'} (Updates: modular)"
            surface.blit(
                self.font_small.render(
                    f"Run both Human & AI games or click Compare Mode for analytics. | {q_status}",
                    True,
                    COLOR_TEXT_MUTED,
                ),
                (x, comp_y + 4),
            )
