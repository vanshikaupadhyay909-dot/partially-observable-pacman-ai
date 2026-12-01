"""Game Simulation Page: Two-column Maze Board + AI Control Center."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import pygame

from ai_agent import AIDecisionDebug
from config import (
    COLOR_GATE,
    COLOR_GHOST_FLASH,
    COLOR_GHOST_FRIGHTENED,
    COLOR_MAZE_BG,
    COLOR_PACMAN,
    COLOR_PELLET,
    COLOR_POWER_PELLET,
    COLOR_WALL_BORDER,
    COLOR_WALL_FILL,
    GHOST_COLORS,
    AIConfig,
)
from ghosts import Ghost, GhostManager
from maze import Maze
from pacman import PacMan
from ui_theme import (
    BG_CARD,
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
    draw_badge,
    draw_button,
    draw_card,
    wrap_text,
)


def render_simulation_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    maze: Maze,
    pacman: PacMan,
    ghost_manager: GhostManager,
    ai_config: AIConfig,
    debug: AIDecisionDebug,
    mode: str,
    paused: bool,
    started: bool,
    survival_time: float,
    pellets_collected: int,
    human_explored_count: int,
    mouse_pos: Tuple[int, int],
    anim_ticks: float,
) -> List[InteractiveRect]:
    """Render the responsive 2-column Game Simulation view and return hit-test controls."""
    controls: List[InteractiveRect] = []
    pad = 14
    gap = 14

    # Responsive 2-column split: Left = Maze Board, Right = AI Control Center
    right_w = max(340, min(430, int(area.width * 0.36)))
    left_w = area.width - right_w - pad * 2 - gap
    left_rect = pygame.Rect(area.x + pad, area.y + pad, left_w, area.height - pad * 2)
    right_rect = pygame.Rect(left_rect.right + gap, area.y + pad, right_w, area.height - pad * 2)

    # ------------------------------------------------------------------
    # LEFT SECTION: GAME BOARD
    # ------------------------------------------------------------------
    draw_card(surface, left_rect, bg=BG_SURFACE, border=BORDER_SUBTLE)

    # Top Score & Lives HUD inside board card
    hud_h = 46
    hud_rect = pygame.Rect(left_rect.x + 12, left_rect.y + 8, left_rect.width - 24, hud_h)
    surface.blit(fonts.h2.render(f"SCORE  {pacman.score:04d}", True, PACMAN_YELLOW), (hud_rect.x, hud_rect.y + 10))
    surface.blit(
        fonts.mono.render(
            f"PELLETS {pellets_collected}/{maze.total_pellet_count}   TIME {survival_time:5.1f}s",
            True,
            TEXT_SECONDARY,
        ),
        (hud_rect.x + 140, hud_rect.y + 13),
    )

    # Lives icons aligned right
    lx_start = hud_rect.right - 22
    for i in range(max(0, pacman.lives)):
        lx = lx_start - i * 24
        ly = hud_rect.y + 20
        pygame.draw.circle(surface, COLOR_PACMAN, (lx, ly), 8)
        pygame.draw.polygon(surface, BG_SURFACE, [(lx, ly), (lx + 9, ly - 5), (lx + 9, ly + 5)])
    surface.blit(fonts.small.render("LIVES", True, TEXT_MUTED), (lx_start - max(1, pacman.lives) * 24 - 38, hud_rect.y + 13))

    # Compute responsive tile size fitting remaining left panel height/width
    avail_w = left_rect.width - 28
    avail_h = left_rect.height - hud_h - 28
    tile_px = max(16, min(avail_w // maze.cols, avail_h // maze.rows))
    board_w = tile_px * maze.cols
    board_h = tile_px * maze.rows
    ox = left_rect.x + (left_rect.width - board_w) // 2
    oy = left_rect.y + hud_h + 12 + (avail_h - board_h) // 2

    board_bg = pygame.Rect(ox - 4, oy - 4, board_w + 8, board_h + 8)
    pygame.draw.rect(surface, COLOR_MAZE_BG, board_bg, border_radius=8)
    pygame.draw.rect(surface, BORDER_SUBTLE, board_bg, width=1, border_radius=8)

    # 1. Partial Observability Fog-of-War & Danger Overlay
    if ai_config.show_ai_overlay:
        cell_overlay = pygame.Surface((tile_px, tile_px), pygame.SRCALPHA)
        for r in range(maze.rows):
            for c in range(maze.cols):
                if maze.walls[r, c]:
                    continue
                px = ox + c * tile_px
                py = oy + r * tile_px
                pos = (r, c)
                if pos in debug.visible_cells:
                    cell_overlay.fill((34, 211, 238, 28))
                    surface.blit(cell_overlay, (px, py))
                elif pos not in debug.explored_cells:
                    cell_overlay.fill((4, 7, 14, 138))
                    surface.blit(cell_overlay, (px, py))

                if mode == "AI" and debug.danger_map is not None:
                    dv = float(debug.danger_map[r, c])
                    if dv > 0.14:
                        alpha = int(min(135, dv * 150))
                        cell_overlay.fill((239, 68, 68, alpha))
                        surface.blit(cell_overlay, (px, py))

        # Animated subtle observation radius pulse around Pac-Man
        pr_px = int(ox + (pacman.col_f + 0.5) * tile_px)
        pc_py = int(oy + (pacman.row_f + 0.5) * tile_px)
        pulse_r = int((ai_config.observation_radius + 0.15 * math.sin(anim_ticks * 3.5)) * tile_px)
        fov_ring = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
        pygame.draw.circle(fov_ring, (34, 211, 238, 70), (pr_px - ox, pc_py - oy), pulse_r, width=1)
        surface.blit(fov_ring, (ox, oy))

    # 2. Maze Walls & Gate
    for r in range(maze.rows):
        for c in range(maze.cols):
            px = ox + c * tile_px
            py = oy + r * tile_px
            if maze.walls[r, c]:
                w_rect = pygame.Rect(px + 2, py + 2, tile_px - 4, tile_px - 4)
                pygame.draw.rect(surface, COLOR_WALL_FILL, w_rect, border_radius=max(3, tile_px // 5))
                pygame.draw.rect(surface, COLOR_WALL_BORDER, w_rect, width=1, border_radius=max(3, tile_px // 5))
            elif (r, c) in maze.gates:
                pygame.draw.line(surface, COLOR_GATE, (px + 2, py + tile_px // 2), (px + tile_px - 2, py + tile_px // 2), 3)

    # 3. Animated Pellets & Power Pellets
    pulse = 0.5 + 0.5 * math.sin(anim_ticks * 6.0)
    pel_r = max(2, tile_px // 9)
    for r, c in maze.pellets:
        cx = ox + c * tile_px + tile_px // 2
        cy = oy + r * tile_px + tile_px // 2
        pygame.draw.circle(surface, COLOR_PELLET, (cx, cy), pel_r)

    for r, c in maze.power_pellets:
        cx = ox + c * tile_px + tile_px // 2
        cy = oy + r * tile_px + tile_px // 2
        rad = max(4, int(tile_px * 0.22 + 2.0 * pulse))
        glow_s = pygame.Surface((rad * 4, rad * 4), pygame.SRCALPHA)
        pygame.draw.circle(glow_s, (250, 204, 21, 55), (rad * 2, rad * 2), rad * 2)
        surface.blit(glow_s, (cx - rad * 2, cy - rad * 2))
        pygame.draw.circle(surface, COLOR_POWER_PELLET, (cx, cy), rad)

    # 4. Glowing Planned AI Route & Belief Ghost Indicators
    if ai_config.show_ai_overlay and mode == "AI" and debug.planned_path:
        pts = [(int(ox + (pacman.col_f + 0.5) * tile_px), int(oy + (pacman.row_f + 0.5) * tile_px))]
        for pr, pc in debug.planned_path:
            pts.append((ox + pc * tile_px + tile_px // 2, oy + pr * tile_px + tile_px // 2))
        if len(pts) >= 2:
            glow_surf = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
            rel_pts = [(p[0] - ox, p[1] - oy) for p in pts]
            pygame.draw.lines(glow_surf, (34, 211, 238, 70), False, rel_pts, max(4, tile_px // 4))
            pygame.draw.lines(glow_surf, (34, 211, 238, 210), False, rel_pts, 2)
            surface.blit(glow_surf, (ox, oy))
        tx, ty = pts[-1]
        pygame.draw.circle(surface, PACMAN_YELLOW, (tx, ty), max(4, tile_px // 5), width=2)

    if ai_config.show_ai_overlay and mode == "AI":
        for eg in debug.estimated_ghosts:
            if not eg.is_visible and eg.confidence >= 0.08:
                er, ec = eg.map_pos
                cx = ox + ec * tile_px + tile_px // 2
                cy = oy + er * tile_px + tile_px // 2
                pygame.draw.circle(surface, STATUS_AMBER, (cx, cy), max(6, tile_px // 3), width=2)

    # 5. Ghosts (always drawn on the game simulation board, with optional hidden debug tag)
    for g in ghost_manager.ghosts:
        _draw_ghost_scaled(surface, ox, oy, tile_px, g)
        if ai_config.show_debug_hidden_ghosts and g.tile not in debug.visible_cells:
            gx = int(ox + (g.col_f + 0.5) * tile_px)
            gy = int(oy + (g.row_f + 0.5) * tile_px)
            pygame.draw.circle(surface, STATUS_RED, (gx, gy), tile_px // 2 + 2, width=1)

    # 6. Pac-Man
    _draw_pacman_scaled(surface, ox, oy, tile_px, pacman)

    # ------------------------------------------------------------------
    # RIGHT SECTION: AI CONTROL CENTER (4 Separate Cards)
    # ------------------------------------------------------------------
    cy = right_rect.y
    card_gap = 10

    # Card 1: Agent Status (~118 px)
    c1_h = 114
    c1 = pygame.Rect(right_rect.x, cy, right_rect.width, c1_h)
    draw_card(surface, c1, glow=NEON_CYAN if mode == "AI" else PACMAN_YELLOW)
    surface.blit(fonts.h2.render("Agent Status", True, TEXT_PRIMARY), (c1.x + 14, c1.y + 10))
    mode_lbl = "AUTONOMOUS (POMDP)" if mode == "AI" else "MANUAL (HUMAN)"
    draw_badge(surface, fonts.small, c1.right - 160, c1.y + 8, mode_lbl, STATUS_GREEN if mode == "AI" else PACMAN_YELLOW, dot=True)

    tgt_str = str(debug.target_cell) if debug.target_cell else "Scanning..."
    act_str = debug.selected_action if mode == "AI" else pacman.direction
    conf_pct = f"{debug.confidence * 100:.0f}%" if mode == "AI" else "100% (Manual)"
    _draw_kv_grid(
        surface,
        fonts,
        c1.x + 14,
        c1.y + 40,
        c1.width - 28,
        [
            ("Mode", "Autonomous" if mode == "AI" else "Manual"),
            ("Action", act_str),
            ("Target", tgt_str),
            ("Confidence", conf_pct),
        ],
    )
    cy = c1.bottom + card_gap

    # Card 2: Observation Panel (~128 px)
    c2_h = 122
    c2 = pygame.Rect(right_rect.x, cy, right_rect.width, c2_h)
    draw_card(surface, c2)
    surface.blit(fonts.h2.render("Observation Panel", True, NEON_CYAN), (c2.x + 14, c2.y + 10))
    vis_ghosts_str = ", ".join(gid.title() for gid, _, _, _ in debug.visible_ghosts) or "None in FOV"
    exp_n = len(debug.explored_cells) if mode == "AI" else human_explored_count
    exp_pct = min(100.0, 100.0 * exp_n / max(1, len(maze.walkable_cells)))
    _draw_kv_list(
        surface,
        fonts,
        c2.x + 14,
        c2.y + 38,
        [
            ("Vision Radius:", f"{ai_config.observation_radius} tiles ({'LOS' if ai_config.use_line_of_sight else 'Radial'})"),
            ("Visible Objects:", f"{debug.visible_object_count} ({len(debug.visible_cells)} FOV tiles)"),
            ("Visible Ghosts:", vis_ghosts_str),
            ("Observed Pellets:", f"{debug.observed_pellet_count} in FOV  ({len(debug.known_pellets)} in memory)"),
            ("Explored Cells:", f"{exp_n} / {len(maze.walkable_cells)} ({exp_pct:.1f}%)"),
        ],
    )
    cy = c2.bottom + card_gap

    # Card 3: Decision Panel (~156 px)
    c3_h = max(136, right_rect.bottom - cy - 150 - card_gap)
    c3 = pygame.Rect(right_rect.x, cy, right_rect.width, c3_h)
    draw_card(surface, c3)
    surface.blit(fonts.h2.render("Decision Panel", True, ELECTRIC_PURPLE), (c3.x + 14, c3.y + 10))
    danger_pct = f"{debug.estimated_danger * 100:.0f}%"
    d_col = STATUS_RED if debug.estimated_danger >= 0.45 else (STATUS_AMBER if debug.estimated_danger >= 0.2 else STATUS_GREEN)
    draw_badge(surface, fonts.small, c3.right - 115, c3.y + 8, f"Danger: {danger_pct}", d_col)

    _draw_kv_grid(
        surface,
        fonts,
        c3.x + 14,
        c3.y + 38,
        c3.width - 28,
        [
            ("Decision", debug.decision_strategy if mode == "AI" else "Manual Input"),
            ("Next Action", debug.next_planned_action if mode == "AI" else pacman.direction),
        ],
    )
    reason = (
        debug.explanation
        if mode == "AI"
        else "Manual Mode active. Use Arrow Keys or WASD to steer Pac-Man through the maze."
    )
    if ai_config.beginner_mode and mode == "AI":
        reason = f"{reason} (The agent only sees inside the glowing cyan circle and estimates hidden ghosts.)"
    lines = wrap_text(reason, fonts.body, c3.width - 28)
    ry = c3.y + 82
    for ln in lines[:4]:
        surface.blit(fonts.body.render(ln, True, TEXT_PRIMARY), (c3.x + 14, ry))
        ry += 17
    cy = c3.bottom + card_gap

    # Card 4: Game Controls (fills remaining height ~148 px)
    c4_h = right_rect.bottom - cy
    c4 = pygame.Rect(right_rect.x, cy, right_rect.width, c4_h)
    draw_card(surface, c4)
    surface.blit(fonts.h2.render("Game Controls", True, TEXT_PRIMARY), (c4.x + 14, c4.y + 10))

    bw = (c4.width - 36) // 2
    bh = 32
    bx1 = c4.x + 14
    bx2 = bx1 + bw + 8
    by1 = c4.y + 38
    by2 = by1 + bh + 8
    by3 = by2 + bh + 8

    # Row 1: Start / Pause-Resume
    start_lbl = "Start" if not started else "Restart"
    pause_lbl = "Resume" if paused else "Pause"
    btn_specs = [
        (pygame.Rect(bx1, by1, bw, bh), "Start" if not started else "Start / New", "sim_start" if not started else "restart", STATUS_GREEN, "play", not started, "Start or reset the simulation episode."),
        (pygame.Rect(bx2, by1, bw, bh), pause_lbl, "toggle_pause", STATUS_AMBER, "play" if paused else "pause", paused, "Pause or resume live simulation (Space)."),
        (pygame.Rect(bx1, by2, bw, bh), "Restart", "restart", NEON_CYAN, "restart", False, "Reset pellets, Pac-Man, ghosts, and belief state (R)."),
        (pygame.Rect(bx2, by2, bw, bh), f"Mode: {mode}", "toggle_mode", PACMAN_YELLOW if mode == "HUMAN" else NEON_CYAN, "cpu", mode == "AI", "Switch between Autonomous AI and Manual Human control (M)."),
    ]
    for r_rect, lbl, aid, acc, icn, act, tip in btn_specs:
        hov = r_rect.collidepoint(mouse_pos)
        draw_button(surface, fonts, r_rect, lbl, accent=acc, active=act, hovered=hov, icon=icn)
        controls.append(InteractiveRect(r_rect, aid, tip))

    # Row 3: Speed Control pills (0.5x, 1x, 1.5x, 2x)
    surface.blit(fonts.small.render("Speed:", True, TEXT_SECONDARY), (bx1, by3 + 7))
    speeds = [0.5, 1.0, 1.5, 2.0]
    sw_btn = max(44, (c4.width - 82) // len(speeds))
    sx = bx1 + 52
    for spd in speeds:
        sr = pygame.Rect(sx, by3, sw_btn - 4, 26)
        is_cur = abs(ai_config.sim_speed - spd) < 0.05
        draw_button(
            surface,
            fonts,
            sr,
            f"{spd:g}x",
            accent=ELECTRIC_PURPLE,
            active=is_cur,
            hovered=sr.collidepoint(mouse_pos),
        )
        controls.append(InteractiveRect(sr, "set_speed", f"Set simulation playback speed to {spd:g}x.", payload=spd))
        sx += sw_btn

    return controls


def _draw_kv_grid(
    surface: pygame.Surface,
    fonts: ThemeFonts,
    x: int,
    y: int,
    width: int,
    items: List[Tuple[str, str]],
) -> None:
    col_w = width // 2
    for idx, (k, v) in enumerate(items):
        cx = x + (idx % 2) * col_w
        cy = y + (idx // 2) * 32
        surface.blit(fonts.small.render(k, True, TEXT_MUTED), (cx, cy))
        surface.blit(fonts.mono.render(v, True, TEXT_PRIMARY), (cx, cy + 14))


def _draw_kv_list(
    surface: pygame.Surface,
    fonts: ThemeFonts,
    x: int,
    y: int,
    items: List[Tuple[str, str]],
) -> None:
    cy = y
    for k, v in items:
        surface.blit(fonts.small.render(k, True, TEXT_MUTED), (x, cy))
        surface.blit(fonts.mono_sm.render(v, True, TEXT_PRIMARY), (x + 106, cy))
        cy += 16


def _draw_pacman_scaled(surface: pygame.Surface, ox: int, oy: int, tile_px: int, pacman: PacMan) -> None:
    cx = int(ox + (pacman.col_f + 0.5) * tile_px)
    cy = int(oy + (pacman.row_f + 0.5) * tile_px)
    radius = max(5, tile_px // 2 - 2)
    col = (255, 255, 170) if (pacman.invulnerable_timer > 0 and int(pacman.invulnerable_timer * 10) % 2 == 0) else COLOR_PACMAN
    dir_angles = {"RIGHT": 0.0, "UP": math.pi / 2, "LEFT": math.pi, "DOWN": -math.pi / 2}
    facing = dir_angles.get(pacman.direction, 0.0)
    mouth = pacman.mouth_angle

    points = [(cx, cy)]
    start_a = facing + mouth
    end_a = facing + 2 * math.pi - mouth
    for i in range(21):
        a = start_a + (end_a - start_a) * (i / 20)
        points.append((int(cx + radius * math.cos(a)), int(cy - radius * math.sin(a))))
    pygame.draw.polygon(surface, col, points)


def _draw_ghost_scaled(surface: pygame.Surface, ox: int, oy: int, tile_px: int, g: Ghost) -> None:
    cx = int(ox + (g.col_f + 0.5) * tile_px)
    cy = int(oy + (g.row_f + 0.5) * tile_px)
    r = max(5, tile_px // 2 - 2)

    if not g.is_eaten:
        if g.is_frightened:
            flash = g.frightened_timer < 2.0 and int(g.frightened_timer * 6) % 2 == 0
            body_col = COLOR_GHOST_FLASH if flash else COLOR_GHOST_FRIGHTENED
        else:
            body_col = g.color
        pygame.draw.circle(surface, body_col, (cx, cy - 2), r)
        pygame.draw.rect(surface, body_col, pygame.Rect(cx - r, cy - 2, r * 2, r))
        for k in range(3):
            fx = cx - r + k * (r * 2 // 3) + r // 3
            pygame.draw.circle(surface, body_col, (fx, cy + r - 3), max(2, r // 3))

    eye_x = max(2, r // 3)
    eye_r = max(2, r // 4)
    eye_y = cy - max(1, r // 4)
    pygame.draw.circle(surface, (255, 255, 255), (cx - eye_x, eye_y), eye_r)
    pygame.draw.circle(surface, (255, 255, 255), (cx + eye_x, eye_y), eye_r)
    if not g.is_frightened:
        look = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}.get(g.direction, (0, 0))
        pr = max(1, eye_r // 2 + 1)
        pygame.draw.circle(surface, (15, 23, 42), (cx - eye_x + look[0], eye_y + look[1]), pr)
        pygame.draw.circle(surface, (15, 23, 42), (cx + eye_x + look[0], eye_y + look[1]), pr)
