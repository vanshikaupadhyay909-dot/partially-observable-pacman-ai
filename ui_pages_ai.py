"""AI Brain Pipeline, Interactive Belief State Heatmap, and Path Planning Pages."""

from __future__ import annotations

from typing import Deque, List, Optional, Tuple

import numpy as np
import pygame

from ai_agent import AIDecisionDebug, BeliefHistoryEntry, PartiallyObservableAIAgent
from config import AIConfig, GHOST_COLORS
from ghosts import GhostManager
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
    STATUS_BLUE,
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
    draw_icon,
    wrap_text,
)


def render_ai_brain_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    ai_agent: PartiallyObservableAIAgent,
    ai_config: AIConfig,
    mouse_pos: Tuple[int, int],
) -> List[InteractiveRect]:
    """Render the 6-stage AI Decision Pipeline + Live Real-Time Decision Log."""
    controls: List[InteractiveRect] = []
    pad = 16
    debug = ai_agent.debug

    # Top Pipeline Container
    pipe_h = max(295, int(area.height * 0.54))
    pipe_rect = pygame.Rect(area.x + pad, area.y + pad, area.width - pad * 2, pipe_h)
    draw_card(surface, pipe_rect, bg=BG_SURFACE)

    surface.blit(fonts.h1.render("AI Brain — Cognitive Decision Pipeline", True, TEXT_PRIMARY), (pipe_rect.x + 18, pipe_rect.y + 14))
    sub = (
        "Step-by-step live execution flow inside the Partially Observable AI Agent."
        if not ai_config.beginner_mode
        else "How Pac-Man thinks: See nearby -> Guess ghost locations -> Check safety -> Plan path -> Move -> Learn!"
    )
    surface.blit(fonts.small.render(sub, True, TEXT_SECONDARY), (pipe_rect.x + 18, pipe_rect.y + 40))

    stages = [
        (
            "Observation",
            "eye",
            NEON_CYAN,
            "Collects local tiles & visible ghosts within FOV.",
            "Pac-Man looks around inside its limited vision circle.",
        ),
        (
            "Belief Update",
            "belief",
            ELECTRIC_PURPLE,
            "Runs Bayesian HMM predict + likelihood filter.",
            "Updates probability map of where unseen ghosts might be.",
        ),
        (
            "State Evaluation",
            "shield",
            STATUS_AMBER,
            "Scores local ghost danger & escape corridors.",
            "Checks if nearby paths are dangerous or safe exits.",
        ),
        (
            "Path Planning",
            "path",
            STATUS_GREEN,
            "Computes risk-aware A* route to pellet or frontier.",
            "Finds the shortest path that avoids risky areas.",
        ),
        (
            "Action Selection",
            "cpu",
            PACMAN_YELLOW,
            "Selects optimal move (plus Q-learning if enabled).",
            "Picks UP, DOWN, LEFT, or RIGHT for this step.",
        ),
        (
            "Environment Feedback",
            "feedback",
            STATUS_BLUE,
            "Observes score/pellet/reward outcomes.",
            "Records points, deaths, and learning rewards.",
        ),
    ]

    # 3x2 responsive grid with flow connectors
    cols = 3
    rows = 2
    gx0 = pipe_rect.x + 18
    gy0 = pipe_rect.y + 68
    gap_x = 24
    gap_y = 18
    cw = (pipe_rect.width - 36 - gap_x * (cols - 1)) // cols
    ch = (pipe_rect.height - 84 - gap_y * (rows - 1)) // rows

    centers: List[pygame.Rect] = []
    for idx, (name, icn, col, tech_desc, beg_desc) in enumerate(stages):
        r_i = idx // cols
        c_i = idx % cols
        # Snake order or left-to-right per row
        rect = pygame.Rect(gx0 + c_i * (cw + gap_x), gy0 + r_i * (ch + gap_y), cw, ch)
        centers.append(rect)
        is_active = debug.active_stage == name
        draw_card(surface, rect, bg=BG_CARD, border=col if is_active else BORDER_SUBTLE, glow=col if is_active else None, shadow=False)

        draw_icon(surface, icn, rect.x + 20, rect.y + 22, 16, col)
        surface.blit(fonts.h3.render(f"{idx+1}. {name}", True, TEXT_PRIMARY), (rect.x + 36, rect.y + 13))
        st_lbl = "EXECUTING" if is_active else "READY"
        draw_badge(surface, fonts.small, rect.right - 84, rect.y + 10, st_lbl, col if is_active else TEXT_MUTED)

        desc = beg_desc if ai_config.beginner_mode else tech_desc
        dy = rect.y + 42
        for ln in wrap_text(desc, fonts.small, rect.width - 24)[:2]:
            surface.blit(fonts.small.render(ln, True, TEXT_SECONDARY), (rect.x + 12, dy))
            dy += 15

        metric_txt = debug.stage_metrics.get(name, "Waiting for simulation step...")
        surface.blit(fonts.mono_sm.render(metric_txt[:40], True, col), (rect.x + 12, rect.bottom - 22))
        controls.append(InteractiveRect(rect, "noop", f"{name}: {tech_desc}"))

    # Draw directional pipeline arrows between stages
    for i in range(len(centers) - 1):
        a, b = centers[i], centers[i + 1]
        if i != 2:
            p1 = (a.right + 2, a.centery)
            p2 = (b.left - 2, b.centery)
            pygame.draw.line(surface, NEON_CYAN, p1, p2, 2)
            pygame.draw.polygon(surface, NEON_CYAN, [(p2[0], p2[1]), (p2[0] - 6, p2[1] - 4), (p2[0] - 6, p2[1] + 4)])
        else:
            # Connector from stage 3 (top-right) down to stage 4 (bottom-left)
            mid_y = (a.bottom + b.top) // 2
            pts = [(a.centerx, a.bottom + 1), (a.centerx, mid_y), (b.centerx, mid_y), (b.centerx, b.top - 2)]
            pygame.draw.lines(surface, NEON_CYAN, False, pts, 2)
            pygame.draw.polygon(surface, NEON_CYAN, [(b.centerx, b.top - 1), (b.centerx - 4, b.top - 7), (b.centerx + 4, b.top - 7)])

    # Bottom Live Decision Log Panel
    log_y = pipe_rect.bottom + 14
    log_rect = pygame.Rect(area.x + pad, log_y, area.width - pad * 2, area.bottom - log_y - pad)
    draw_card(surface, log_rect, bg=BG_SURFACE)
    surface.blit(fonts.h2.render("Live AI Decision Log (Real Agent Events)", True, NEON_CYAN), (log_rect.x + 18, log_rect.y + 12))
    surface.blit(fonts.small.render(f"Strategy: {debug.decision_strategy}  |  Latency: {debug.decision_time_ms:.2f} ms", True, TEXT_MUTED), (log_rect.right - 280, log_rect.y + 15))

    inner_log = pygame.Rect(log_rect.x + 16, log_rect.y + 42, log_rect.width - 32, log_rect.height - 56)
    pygame.draw.rect(surface, (6, 10, 18), inner_log, border_radius=8)
    pygame.draw.rect(surface, BORDER_SUBTLE, inner_log, width=1, border_radius=8)

    entries = list(ai_agent.decision_log)
    max_lines = max(4, (inner_log.height - 16) // 20)
    visible_logs = entries[-max_lines:]
    ly = inner_log.y + 10
    if not visible_logs:
        surface.blit(fonts.mono.render("No AI events recorded yet. Run Game Simulation in AI mode.", True, TEXT_MUTED), (inner_log.x + 14, ly))
    else:
        lvl_colors = {"info": TEXT_PRIMARY, "warn": PACMAN_YELLOW, "danger": STATUS_RED, "success": STATUS_GREEN}
        for ts, msg, lvl in visible_logs:
            col = lvl_colors.get(lvl, TEXT_PRIMARY)
            surface.blit(fonts.mono.render(f"[{ts}]", True, NEON_CYAN), (inner_log.x + 12, ly))
            surface.blit(fonts.mono.render(msg[:96], True, col), (inner_log.x + 98, ly))
            ly += 20

    return controls


def render_belief_state_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    maze: Maze,
    ai_agent: PartiallyObservableAIAgent,
    ghost_manager: GhostManager,
    ai_config: AIConfig,
    history_index: int,
    mouse_pos: Tuple[int, int],
) -> Tuple[List[InteractiveRect], int]:
    """Render Interactive Belief State Heatmap, History Slider, and Ghost Probabilities."""
    controls: List[InteractiveRect] = []
    pad = 16
    gap = 14
    right_w = max(330, min(420, int(area.width * 0.37)))
    left_rect = pygame.Rect(area.x + pad, area.y + pad, area.width - right_w - pad * 2 - gap, area.height - pad * 2)
    right_rect = pygame.Rect(left_rect.right + gap, area.y + pad, right_w, area.height - pad * 2)

    draw_card(surface, left_rect, bg=BG_SURFACE)
    draw_card(surface, right_rect, bg=BG_SURFACE)

    history: List[BeliefHistoryEntry] = list(ai_agent.belief_history)
    # Clamp history index (-1 or >= len means LIVE)
    if not history:
        clamped_idx = -1
        snap_danger = ai_agent.debug.danger_map
        snap_vis = ai_agent.debug.visible_cells
        snap_exp = ai_agent.debug.explored_cells
        snap_est = ai_agent.debug.estimated_ghosts
        snap_vis_ghosts = ai_agent.debug.visible_ghosts
        snap_pac = (16, 10)
        snap_label = "LIVE (Waiting for AI step)"
    else:
        if history_index < 0 or history_index >= len(history):
            clamped_idx = len(history) - 1
            snap_label = f"LIVE (Step {history[-1].step})"
        else:
            clamped_idx = history_index
            snap_label = f"HISTORY Step {history[clamped_idx].step} ({history[clamped_idx].timestamp})"
        entry = history[clamped_idx]
        snap_danger = entry.danger_map
        snap_vis = entry.visible_cells
        snap_exp = entry.explored_cells
        snap_est = entry.estimated_ghosts
        snap_vis_ghosts = entry.visible_ghosts
        snap_pac = entry.pacman_pos

    surface.blit(fonts.h1.render("Bayesian Belief-State Heatmap", True, TEXT_PRIMARY), (left_rect.x + 18, left_rect.y + 14))
    draw_badge(surface, fonts.small, left_rect.right - 200, left_rect.y + 16, snap_label, NEON_CYAN, dot=True)

    # Heatmap Grid
    slider_zone_h = 74
    avail_w = left_rect.width - 36
    avail_h = left_rect.height - 62 - slider_zone_h
    cell_px = max(14, min(avail_w // maze.cols, avail_h // maze.rows))
    grid_w = cell_px * maze.cols
    grid_h = cell_px * maze.rows
    gx0 = left_rect.x + (left_rect.width - grid_w) // 2
    gy0 = left_rect.y + 52

    hovered_cell: Optional[Tuple[int, int, float]] = None
    vis_ghost_map = {pos: gid for gid, pos, _, _ in snap_vis_ghosts}

    for r in range(maze.rows):
        for c in range(maze.cols):
            pos = (r, c)
            rect = pygame.Rect(gx0 + c * cell_px, gy0 + r * cell_px, cell_px - 1, cell_px - 1)
            d_val = float(snap_danger[r, c]) if snap_danger is not None else 0.0

            if pos in ai_agent.known_walls or (not ai_agent.known_walls and maze.walls[r, c]):
                color = (24, 38, 70)
            elif pos not in snap_exp and pos not in snap_vis:
                # Dark: Unexplored locations
                color = (11, 15, 25)
            elif d_val >= 0.35:
                # Red: High ghost probability
                color = (220, 38, 38)
            elif d_val >= 0.12:
                # Yellow: Medium ghost probability
                color = (234, 179, 8)
            elif pos in snap_vis:
                # Green: Safe estimated locations in current FOV
                color = (22, 163, 74)
            else:
                # Blue: Previously explored safe locations
                color = (37, 99, 235)

            pygame.draw.rect(surface, color, rect, border_radius=2)
            if pos in ai_agent.known_walls:
                pygame.draw.rect(surface, (42, 66, 118), rect, width=1, border_radius=2)

            if pos in vis_ghost_map:
                gid = vis_ghost_map[pos]
                pygame.draw.circle(surface, GHOST_COLORS.get(gid, STATUS_RED), rect.center, max(4, cell_px // 3))

            if rect.collidepoint(mouse_pos):
                pygame.draw.rect(surface, TEXT_PRIMARY, rect, width=1)
                hovered_cell = (r, c, d_val)

    # Estimated ghost markers
    for eg in snap_est:
        if not eg.is_visible and eg.confidence >= 0.05:
            er, ec = eg.map_pos
            cx = gx0 + ec * cell_px + cell_px // 2
            cy = gy0 + er * cell_px + cell_px // 2
            pygame.draw.circle(surface, PACMAN_YELLOW, (cx, cy), max(5, cell_px // 3), width=2)

    # Actual hidden ghost positions ONLY in explicit Evaluation/Debug Mode
    if ai_config.show_debug_hidden_ghosts:
        for g in ghost_manager.ghosts:
            gr, gc = g.tile
            cx = gx0 + gc * cell_px + cell_px // 2
            cy = gy0 + gr * cell_px + cell_px // 2
            pygame.draw.rect(surface, STATUS_RED, pygame.Rect(cx - 5, cy - 5, 10, 10), width=2)

    # Pac-Man marker
    pr, pc = snap_pac
    pygame.draw.circle(surface, PACMAN_YELLOW, (gx0 + pc * cell_px + cell_px // 2, gy0 + pr * cell_px + cell_px // 2), max(5, cell_px // 3))

    # Interactive History Scrubber Slider
    sl_y = gy0 + grid_h + 18
    surface.blit(fonts.small.render("Belief History Scrubber:", True, TEXT_SECONDARY), (left_rect.x + 18, sl_y))
    track = pygame.Rect(left_rect.x + 160, sl_y + 4, left_rect.width - 260, 10)
    pygame.draw.rect(surface, BG_CARD, track, border_radius=5)
    pygame.draw.rect(surface, BORDER_SUBTLE, track, width=1, border_radius=5)
    if len(history) > 1 and clamped_idx >= 0:
        frac = clamped_idx / (len(history) - 1)
        kx = int(track.x + frac * track.width)
    else:
        kx = track.right
    pygame.draw.circle(surface, NEON_CYAN, (kx, track.centery), 7)
    controls.append(InteractiveRect(track.inflate(8, 14), "scrub_belief_history", "Click or drag to inspect previous belief states.", payload=track))

    live_btn = pygame.Rect(track.right + 12, sl_y - 3, 74, 24)
    draw_button(surface, fonts, live_btn, "LIVE", accent=STATUS_GREEN, active=(history_index < 0 or history_index >= len(history) - 1), hovered=live_btn.collidepoint(mouse_pos))
    controls.append(InteractiveRect(live_btn, "belief_live", "Jump back to live belief state."))

    if hovered_cell:
        hr, hc, hd = hovered_cell
        surface.blit(fonts.mono_sm.render(f"Inspected Cell ({hr}, {hc})  |  Ghost Danger P = {hd:.3f}", True, NEON_CYAN), (left_rect.x + 18, sl_y + 26))

    # Right Panel: Legend, Estimated Ghosts, Radius & Eval Debug Toggle
    rx = right_rect.x + 18
    ry = right_rect.y + 18
    surface.blit(fonts.h2.render("Heatmap Color Key", True, TEXT_PRIMARY), (rx, ry))
    ry += 28
    legend = [
        ((14, 18, 29), "Dark: Unexplored locations"),
        ((37, 99, 235), "Blue: Previously explored safe locations"),
        ((22, 163, 74), "Green: Safe visible FOV locations"),
        ((234, 179, 8), "Yellow: Medium ghost probability (0.12-0.35)"),
        ((220, 38, 38), "Red: High ghost probability (>=0.35)"),
    ]
    for col, txt in legend:
        pygame.draw.rect(surface, col, pygame.Rect(rx, ry + 2, 14, 14), border_radius=3)
        pygame.draw.rect(surface, BORDER_SUBTLE, pygame.Rect(rx, ry + 2, 14, 14), width=1, border_radius=3)
        surface.blit(fonts.body.render(txt, True, TEXT_SECONDARY), (rx + 22, ry))
        ry += 22

    ry += 10
    surface.blit(fonts.h2.render("Estimated Ghost Positions", True, ELECTRIC_PURPLE), (rx, ry))
    ry += 26
    if not snap_est:
        surface.blit(fonts.small.render("Belief estimates populate during AI simulation.", True, TEXT_MUTED), (rx, ry))
        ry += 24
    else:
        for eg in snap_est:
            g_col = GHOST_COLORS.get(eg.ghost_id, TEXT_PRIMARY)
            pygame.draw.circle(surface, g_col, (rx + 7, ry + 8), 5)
            status = f"VISIBLE @ {eg.map_pos}" if eg.is_visible else f"Est {eg.map_pos}  P={eg.confidence*100:4.1f}%"
            surface.blit(fonts.mono.render(f"{eg.ghost_id.title():7s} {status}", True, TEXT_PRIMARY if eg.is_visible else STATUS_AMBER), (rx + 18, ry))
            ry += 22

    ry += 10
    surface.blit(fonts.h2.render("Observation Context", True, NEON_CYAN), (rx, ry))
    ry += 24
    surface.blit(fonts.mono_sm.render(f"Vision Radius: {ai_config.observation_radius} tiles | History: {len(history)} steps", True, TEXT_SECONDARY), (rx, ry))
    ry += 22
    for ent in history[-4:]:
        surface.blit(fonts.mono_sm.render(f"[{ent.timestamp}] @{ent.pacman_pos} vis={len(ent.visible_cells)}", True, TEXT_MUTED), (rx, ry))
        ry += 17

    dbg_btn = pygame.Rect(rx, right_rect.bottom - 52, right_rect.width - 36, 36)
    draw_button(
        surface,
        fonts,
        dbg_btn,
        f"Eval Debug Hidden Ghosts: {'ON' if ai_config.show_debug_hidden_ghosts else 'OFF'}",
        accent=STATUS_RED,
        active=ai_config.show_debug_hidden_ghosts,
        hovered=dbg_btn.collidepoint(mouse_pos),
    )
    controls.append(InteractiveRect(dbg_btn, "toggle_debug_ghosts", "Evaluation-only toggle revealing actual hidden ghosts as red squares."))

    return controls, clamped_idx


def render_path_planning_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    maze: Maze,
    pacman: PacMan,
    ai_agent: PartiallyObservableAIAgent,
    ai_config: AIConfig,
    mouse_pos: Tuple[int, int],
    anim_ticks: float,
) -> List[InteractiveRect]:
    """Render A* Explored Nodes, Selected Path, Alternative Route, and Cost Analysis."""
    controls: List[InteractiveRect] = []
    pad = 16
    gap = 14
    right_w = max(330, min(420, int(area.width * 0.37)))
    left_rect = pygame.Rect(area.x + pad, area.y + pad, area.width - right_w - pad * 2 - gap, area.height - pad * 2)
    right_rect = pygame.Rect(left_rect.right + gap, area.y + pad, right_w, area.height - pad * 2)

    draw_card(surface, left_rect, bg=BG_SURFACE)
    draw_card(surface, right_rect, bg=BG_SURFACE)

    debug = ai_agent.debug
    surface.blit(fonts.h1.render("Risk-Aware A* Path Planning Visualizer", True, TEXT_PRIMARY), (left_rect.x + 18, left_rect.y + 14))
    draw_badge(surface, fonts.small, left_rect.right - 175, left_rect.y + 16, f"Cost: {debug.planned_path_cost:.1f}", STATUS_GREEN)

    avail_w = left_rect.width - 36
    avail_h = left_rect.height - 80
    cell_px = max(14, min(avail_w // maze.cols, avail_h // maze.rows))
    grid_w = cell_px * maze.cols
    gx0 = left_rect.x + (left_rect.width - grid_w) // 2
    gy0 = left_rect.y + 56

    selected_set = set(debug.planned_path)
    alt_set = set(debug.alternative_path)
    explored_set = debug.astar_explored

    for r in range(maze.rows):
        for c in range(maze.cols):
            pos = (r, c)
            rect = pygame.Rect(gx0 + c * cell_px, gy0 + r * cell_px, cell_px - 1, cell_px - 1)
            d_val = float(debug.danger_map[r, c]) if debug.danger_map is not None else 0.0

            if pos in ai_agent.known_walls or (not ai_agent.known_walls and maze.walls[r, c]):
                col = (20, 32, 62)
            elif d_val >= 0.25:
                col = (145, 32, 42)  # Danger zone
            elif pos in explored_set:
                col = (44, 62, 108)  # A* explored node
            elif pos in debug.explored_cells:
                col = (22, 33, 56)
            else:
                col = (12, 17, 28)

            pygame.draw.rect(surface, col, rect, border_radius=2)

            if pos in alt_set and pos not in selected_set:
                pygame.draw.rect(surface, STATUS_AMBER, rect.inflate(-5, -5), width=1, border_radius=2)

    # Draw animated selected path line & traveling beacon
    pac_tile = pacman.tile
    if debug.planned_path:
        pts = [(gx0 + pac_tile[1] * cell_px + cell_px // 2, gy0 + pac_tile[0] * cell_px + cell_px // 2)]
        for pr, pc in debug.planned_path:
            pts.append((gx0 + pc * cell_px + cell_px // 2, gy0 + pr * cell_px + cell_px // 2))
        if len(pts) >= 2:
            pygame.draw.lines(surface, NEON_CYAN, False, pts, 3)
            # Animated traveling pulse node along the planned path
            idx_anim = int((anim_ticks * 6.0) % len(pts))
            pygame.draw.circle(surface, TEXT_PRIMARY, pts[idx_anim], 5)

    # Pac-Man & Target Pellet markers
    px = gx0 + pac_tile[1] * cell_px + cell_px // 2
    py = gy0 + pac_tile[0] * cell_px + cell_px // 2
    pygame.draw.circle(surface, PACMAN_YELLOW, (px, py), max(5, cell_px // 3))

    if debug.target_cell:
        tr, tc = debug.target_cell
        tx = gx0 + tc * cell_px + cell_px // 2
        ty = gy0 + tr * cell_px + cell_px // 2
        pygame.draw.circle(surface, STATUS_GREEN, (tx, ty), max(5, cell_px // 3), width=2)
        pygame.draw.circle(surface, PACMAN_YELLOW, (tx, ty), 3)

    # Right Panel: Path Metrics & Selection Justification
    rx = right_rect.x + 18
    ry = right_rect.y + 18
    surface.blit(fonts.h2.render("Route Metrics", True, NEON_CYAN), (rx, ry))
    ry += 28
    alt_str = f"{len(debug.alternative_path)} steps (cost {debug.alternative_cost:.1f})" if debug.alternative_path else "None / Blocked"
    metrics_rows = [
        ("Pac-Man Tile:", str(pac_tile)),
        ("Target Cell:", str(debug.target_cell)),
        ("A* Nodes Explored:", f"{len(debug.astar_explored)} nodes"),
        ("Selected Path:", f"{len(debug.planned_path)} steps (cost {debug.planned_path_cost:.1f})"),
        ("Alternative Route:", alt_str),
        ("Escape Corridors:", f"{debug.escape_routes} safe branches"),
    ]
    for k, v in metrics_rows:
        surface.blit(fonts.small.render(k, True, TEXT_MUTED), (rx, ry))
        surface.blit(fonts.mono.render(v, True, TEXT_PRIMARY), (rx + 132, ry))
        ry += 22

    ry += 12
    surface.blit(fonts.h2.render("Why This Route Was Preferred", True, ELECTRIC_PURPLE), (rx, ry))
    ry += 26
    why_text = (
        f"{debug.explanation} A* minimizes total cost = steps + {32.0:.0f} * belief_danger, "
        f"balancing shortest pellet travel against hidden ghost probability."
    )
    if debug.alternative_path and debug.alternative_cost < float("inf"):
        why_text += (
            f" The primary path (cost {debug.planned_path_cost:.1f}) beat the alternative route "
            f"(cost {debug.alternative_cost:.1f})."
        )
    for ln in wrap_text(why_text, fonts.body, right_rect.width - 36):
        surface.blit(fonts.body.render(ln, True, TEXT_SECONDARY), (rx, ry))
        ry += 20

    ry += 14
    surface.blit(fonts.h2.render("Visualization Legend", True, TEXT_PRIMARY), (rx, ry))
    ry += 24
    leg = [
        (PACMAN_YELLOW, "Pac-Man Position / Target Pellet"),
        (NEON_CYAN, "Final Selected A* Path (animated)"),
        (STATUS_AMBER, "Alternative Route (runner-up)"),
        ((44, 62, 108), "A* Explored Search Nodes"),
        ((145, 32, 42), "High-Danger Belief Zones"),
    ]
    for c_box, txt in leg:
        pygame.draw.rect(surface, c_box, pygame.Rect(rx, ry + 3, 13, 13), border_radius=2)
        surface.blit(fonts.small.render(txt, True, TEXT_SECONDARY), (rx + 20, ry))
        ry += 20

    return controls
