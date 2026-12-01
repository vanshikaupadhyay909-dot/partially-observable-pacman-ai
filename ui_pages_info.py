"""Overview Dashboard, Settings, and About Project Pages."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import pygame

from config import AIConfig, GHOST_COLORS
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
    draw_icon,
    draw_toggle,
    wrap_text,
)


def render_overview_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    stats: Dict[str, float],
    ai_config: AIConfig,
    mouse_pos: Tuple[int, int],
    anim_ticks: float,
) -> List[InteractiveRect]:
    """Render the Landing Overview Dashboard with animated hero illustration and real KPIs."""
    controls: List[InteractiveRect] = []
    pad = 18
    gap = 14

    # Hero Card
    hero_h = max(290, int(area.height * 0.56))
    hero_rect = pygame.Rect(area.x + pad, area.y + pad, area.width - pad * 2, hero_h)
    draw_card(surface, hero_rect, bg=BG_SURFACE, glow=NEON_CYAN, radius=12)

    # Left side of Hero: Text + CTAs
    text_w = int(hero_rect.width * 0.54)
    hx = hero_rect.x + 28
    hy = hero_rect.y + 26

    draw_badge(surface, fonts.small, hx, hy, "POMDP RESEARCH LAB  |  AUTONOMOUS AGENT", ELECTRIC_PURPLE, dot=True)
    surface.blit(fonts.hero.render("Welcome to the AI Simulation Lab", True, TEXT_PRIMARY), (hx, hy + 34))

    intro = (
        "An autonomous Pac-Man agent operating under strict partial observability. "
        "Instead of seeing the full maze, the agent perceives only a local line-of-sight "
        "radius, maintains Bayesian belief distributions over hidden ghosts, and plans "
        "risk-aware A* routes in real time."
    )
    if ai_config.beginner_mode:
        intro = (
            "Welcome! Here Pac-Man cannot see through walls or across the whole maze. "
            "It remembers where it has been, guesses where hidden ghosts might be using "
            "probability, and picks safe paths toward pellets!"
        )
    cy = hy + 78
    for ln in wrap_text(intro, fonts.body, text_w - 36):
        surface.blit(fonts.body.render(ln, True, TEXT_SECONDARY), (hx, cy))
        cy += 20

    # Feature Highlights
    bullets = [
        ("belief", "Bayesian HMM Belief Tracking for hidden ghost localization", NEON_CYAN),
        ("path", "Risk-Aware A* Pathfinding & Escape Corridor Evaluation", STATUS_GREEN),
        ("brain", "Modular Q-Learning & Real-Time Decision Explanations", ELECTRIC_PURPLE),
    ]
    cy += 12
    for icn, b_txt, b_col in bullets:
        draw_icon(surface, icn, hx + 8, cy + 8, 12, b_col)
        surface.blit(fonts.body.render(b_txt, True, TEXT_PRIMARY), (hx + 24, cy))
        cy += 24

    # Primary CTA Buttons
    cta_y = hero_rect.bottom - 58
    start_btn = pygame.Rect(hx, cta_y, 196, 40)
    draw_button(
        surface,
        fonts,
        start_btn,
        "Start Simulation",
        accent=NEON_CYAN,
        hovered=start_btn.collidepoint(mouse_pos),
        icon="play",
        primary=True,
    )
    controls.append(InteractiveRect(start_btn, "goto_simulation", "Launch the live interactive Game Simulation view."))

    brain_btn = pygame.Rect(start_btn.right + 12, cta_y, 170, 40)
    draw_button(
        surface,
        fonts,
        brain_btn,
        "Inspect AI Brain",
        accent=ELECTRIC_PURPLE,
        hovered=brain_btn.collidepoint(mouse_pos),
        icon="brain",
    )
    controls.append(InteractiveRect(brain_btn, "goto_brain", "Open the 6-stage AI reasoning pipeline."))

    # Right side of Hero: Animated Pac-Man Maze Illustration
    illus_rect = pygame.Rect(
        hero_rect.x + text_w + 10,
        hero_rect.y + 20,
        hero_rect.width - text_w - 34,
        hero_rect.height - 40,
    )
    _draw_hero_animation(surface, illus_rect, fonts, anim_ticks)

    # Bottom Row: 4 Quick Statistics Cards (from real analytics.records)
    kpi_y = hero_rect.bottom + gap
    kpi_h = area.bottom - kpi_y - pad
    kpi_w = (area.width - pad * 2 - gap * 3) // 4

    total_games = int(stats["total_games"])
    kpis = [
        ("Total Games Played", f"{total_games}", "Recorded Human + AI runs", NEON_CYAN, "analytics"),
        ("Average Score", f"{stats['avg_score']:.0f}" if total_games else "0", f"Avg Pellets: {stats['avg_pellets']:.0f}", PACMAN_YELLOW, "target"),
        ("Avg Survival Time", f"{stats['avg_survival']:.1f}s" if total_games else "0.0s", f"Avg Deaths: {stats['avg_deaths']:.1f}", ELECTRIC_PURPLE, "belief"),
        ("AI Success Rate", f"{stats['ai_success_rate']:.0f}%" if total_games else "0%", f"Explore Avg: {stats['avg_exploration']:.0f}%", STATUS_GREEN, "shield"),
    ]

    for idx, (title, val, sub, acc, icn) in enumerate(kpis):
        kr = pygame.Rect(area.x + pad + idx * (kpi_w + gap), kpi_y, kpi_w, kpi_h)
        hov = kr.collidepoint(mouse_pos)
        draw_card(surface, kr, bg=BG_CARD, border=acc if hov else BORDER_SUBTLE)
        pygame.draw.rect(surface, acc, pygame.Rect(kr.x + 14, kr.y, 44, 3), border_radius=2)
        draw_icon(surface, icn, kr.right - 26, kr.y + 26, 16, acc)
        surface.blit(fonts.small.render(title, True, TEXT_SECONDARY), (kr.x + 16, kr.y + 18))
        surface.blit(fonts.kpi.render(val, True, TEXT_PRIMARY), (kr.x + 16, kr.y + 44))
        surface.blit(fonts.small.render(sub, True, TEXT_MUTED), (kr.x + 16, kr.bottom - 28))

    return controls


def _draw_hero_animation(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: ThemeFonts,
    t: float,
) -> None:
    """Render a stylized animated partial-observability maze loop inside the hero."""
    pygame.draw.rect(surface, (8, 13, 24), rect, border_radius=10)
    pygame.draw.rect(surface, (34, 52, 88), rect, width=1, border_radius=10)

    # Stylized track rectangle inside illustration
    inset = 40
    track = pygame.Rect(rect.x + inset, rect.y + inset, rect.width - inset * 2, rect.height - inset * 2)
    if track.width < 80 or track.height < 80:
        return

    # Inner decorative maze wall blocks
    inner = track.inflate(-58, -58)
    if inner.width > 24 and inner.height > 24:
        pygame.draw.rect(surface, (20, 38, 82), inner, border_radius=10)
        pygame.draw.rect(surface, (59, 130, 246), inner, width=1, border_radius=10)

    # Perimeter pellets
    perim = 2 * (track.width + track.height)
    n_pellets = 22
    phase = (t * 0.16) % 1.0

    def point_on_track(u: float) -> Tuple[int, int, float]:
        d = (u % 1.0) * perim
        if d < track.width:
            return int(track.left + d), track.top, 0.0
        d -= track.width
        if d < track.height:
            return track.right, int(track.top + d), -math.pi / 2
        d -= track.height
        if d < track.width:
            return int(track.right - d), track.bottom, math.pi
        d -= track.width
        return track.left, int(track.bottom - d), math.pi / 2

    px, py, heading = point_on_track(phase)
    fov_r = min(84, max(48, rect.width // 5))

    # Draw FOV radar circle
    fov_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.circle(fov_surf, (34, 211, 238, 28), (px - rect.x, py - rect.y), fov_r)
    pygame.draw.circle(fov_surf, (34, 211, 238, 120), (px - rect.x, py - rect.y), fov_r, width=1)
    surface.blit(fov_surf, rect.topleft)

    # Pellets along track
    for i in range(n_pellets):
        qx, qy, _ = point_on_track(i / n_pellets)
        if math.hypot(qx - px, qy - py) > 16:
            col = PACMAN_YELLOW if i % 6 == 0 else (253, 224, 171)
            r_p = 4 if i % 6 == 0 else 2
            pygame.draw.circle(surface, col, (qx, qy), r_p)

    # Animated Pac-Man
    mouth = 0.15 + 0.30 * (0.5 + 0.5 * math.sin(t * 10.0))
    pts = [(px, py)]
    for i in range(19):
        a = heading + mouth + (2 * math.pi - 2 * mouth) * (i / 18)
        pts.append((int(px + 12 * math.cos(a)), int(py - 12 * math.sin(a))))
    pygame.draw.polygon(surface, PACMAN_YELLOW, pts)

    # Trailing Ghost (visible if in FOV, dashed belief ring if outside!)
    gx, gy, _ = point_on_track(phase - 0.32)
    in_fov = math.hypot(gx - px, gy - py) <= fov_r
    if in_fov:
        pygame.draw.circle(surface, GHOST_COLORS["blinky"], (gx, gy), 10)
        pygame.draw.circle(surface, (255, 255, 255), (gx - 3, gy - 2), 2)
        pygame.draw.circle(surface, (255, 255, 255), (gx + 3, gy - 2), 2)
    else:
        pygame.draw.circle(surface, STATUS_AMBER, (gx, gy), 11, width=2)
        surface.blit(fonts.mono_sm.render("P(G)=0.74", True, STATUS_AMBER), (gx - 28, gy - 24))

    lbl = fonts.mono_sm.render("LIVE PARTIAL OBSERVABILITY PREVIEW", True, NEON_CYAN)
    surface.blit(lbl, (rect.x + 14, rect.bottom - 22))


def render_settings_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    ai_config: AIConfig,
    sound_enabled: bool,
    mouse_pos: Tuple[int, int],
) -> List[InteractiveRect]:
    """Render interactive Settings & Algorithm Module controls."""
    controls: List[InteractiveRect] = []
    pad = 18
    card_w = (area.width - pad * 3) // 2
    left_card = pygame.Rect(area.x + pad, area.y + pad, card_w, area.height - pad * 2)
    right_card = pygame.Rect(left_card.right + pad, area.y + pad, card_w, area.height - pad * 2)

    draw_card(surface, left_card, bg=BG_SURFACE)
    draw_card(surface, right_card, bg=BG_SURFACE)

    surface.blit(fonts.h1.render("AI & Sensor Configuration", True, TEXT_PRIMARY), (left_card.x + 20, left_card.y + 18))
    surface.blit(fonts.small.render("Toggle modular POMDP components in real time without restarting.", True, TEXT_SECONDARY), (left_card.x + 20, left_card.y + 44))

    # Observation Radius selector (2..7)
    ry = left_card.y + 82
    surface.blit(fonts.h3.render(f"Observation Radius: {ai_config.observation_radius} tiles", True, NEON_CYAN), (left_card.x + 20, ry))
    surface.blit(fonts.small.render("Controls how far Pac-Man can perceive pellets, walls, and ghosts.", True, TEXT_MUTED), (left_card.x + 20, ry + 18))
    rx = left_card.x + 20
    for rad in range(2, 8):
        rr = pygame.Rect(rx, ry + 42, 42, 28)
        draw_button(
            surface,
            fonts,
            rr,
            str(rad),
            accent=NEON_CYAN,
            active=(ai_config.observation_radius == rad),
            hovered=rr.collidepoint(mouse_pos),
        )
        controls.append(InteractiveRect(rr, "set_radius", f"Set partial observation radius to {rad} tiles.", payload=rad))
        rx += 48

    # Toggles on left card
    toggles_left = [
        ("Wall Line-of-Sight (LOS)", "Walls occlude vision rays for realistic partial observability.", ai_config.use_line_of_sight, "toggle_los"),
        ("Bayesian Belief State", "Update hidden ghost probability grids via HMM filtering.", ai_config.use_belief_state, "toggle_belief"),
        ("Risk-Aware A* Pathfinding", "Plan minimum-cost paths penalized by belief danger map.", ai_config.use_astar, "toggle_astar"),
        ("Q-Learning Policy Layer", "Enable reinforcement learning updates from gameplay rewards.", ai_config.use_q_learning, "toggle_ql"),
    ]
    ty = ry + 92
    for title, desc, state, aid in toggles_left:
        _draw_setting_row(surface, fonts, left_card.x + 20, ty, left_card.width - 40, title, desc, state, aid, controls)
        ty += 68

    # Right Card: Interface & Evaluation Settings
    surface.blit(fonts.h1.render("Interface & Evaluation", True, TEXT_PRIMARY), (right_card.x + 20, right_card.y + 18))
    surface.blit(fonts.small.render("Visual overlays, accessibility explanations, and debug tools.", True, TEXT_SECONDARY), (right_card.x + 20, right_card.y + 44))

    toggles_right = [
        ("AI Board Overlay", "Show FOV circle, fog-of-war, danger tint, and A* path on maze.", ai_config.show_ai_overlay, "toggle_overlay"),
        ("Beginner Explanation Mode", "Show plain-English explanations & tooltips for AI concepts.", ai_config.beginner_mode, "toggle_beginner"),
        ("Evaluation Debug: Hidden Ghosts", "Reveal ground-truth hidden ghosts (for faculty evaluation only).", ai_config.show_debug_hidden_ghosts, "toggle_debug_ghosts"),
        ("Retro Sound Effects", "Enable NumPy-synthesized arcade audio effects.", sound_enabled, "toggle_sound"),
    ]
    ty2 = right_card.y + 88
    for title, desc, state, aid in toggles_right:
        _draw_setting_row(surface, fonts, right_card.x + 20, ty2, right_card.width - 40, title, desc, state, aid, controls)
        ty2 += 68

    # Clear history button
    clr_rect = pygame.Rect(right_card.x + 20, right_card.bottom - 58, 210, 36)
    draw_button(surface, fonts, clr_rect, "Reset Analytics History", accent=STATUS_RED, hovered=clr_rect.collidepoint(mouse_pos))
    controls.append(InteractiveRect(clr_rect, "clear_history", "Clear saved game session metrics in outputs/session_history.json."))

    return controls


def _draw_setting_row(
    surface: pygame.Surface,
    fonts: ThemeFonts,
    x: int,
    y: int,
    w: int,
    title: str,
    desc: str,
    state: bool,
    action_id: str,
    controls: List[InteractiveRect],
) -> None:
    row_rect = pygame.Rect(x, y, w, 56)
    pygame.draw.rect(surface, BG_CARD, row_rect, border_radius=8)
    pygame.draw.rect(surface, BORDER_SUBTLE, row_rect, width=1, border_radius=8)
    surface.blit(fonts.h3.render(title, True, TEXT_PRIMARY), (x + 14, y + 10))
    surface.blit(fonts.small.render(desc, True, TEXT_MUTED), (x + 14, y + 30))
    sw_rect = pygame.Rect(row_rect.right - 60, y + 16, 46, 24)
    draw_toggle(surface, sw_rect, state, NEON_CYAN)
    controls.append(InteractiveRect(sw_rect, action_id, desc))


def render_about_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
) -> List[InteractiveRect]:
    """Render the About Project & Architecture documentation page."""
    pad = 18
    gap = 14
    col_w = (area.width - pad * 3) // 2
    row_h = (area.height - pad * 3) // 2

    sections = [
        (
            "1. Partial Observability (POMDP)",
            NEON_CYAN,
            "Pac-Man does not access global ghost positions or unexplored maze walls. "
            "At each step, the sensor builds a local Observation restricted by Manhattan "
            "radius and wall raycast Line-of-Sight occlusion. Unseen ghosts are strictly "
            "omitted from the agent's input.",
        ),
        (
            "2. Bayesian Belief State Filtering",
            ELECTRIC_PURPLE,
            "For each of the 4 ghosts, the agent maintains a 21x21 probability grid. "
            "On every move, probabilities propagate across valid corridors (prediction) "
            "and update via Bayes' rule: visible detections collapse belief to 1.0, while "
            "empty visible cells suppress probability mass and renormalize.",
        ),
        (
            "3. Risk-Aware A* & Q-Learning",
            STATUS_GREEN,
            "Multi-goal A* searches over discovered paths and frontier cells using a "
            "cost function: 1.0 + danger_weight * belief_danger[r,c]. Escape routes "
            "prevent trapping in corridors. Optional Tabular Q-Learning refines actions "
            "using rewards (+10 pellet, +50 power, +100 ghost, -200 death).",
        ),
        (
            "4. Autonomous Ghost AI & Controls",
            PACMAN_YELLOW,
            "Blinky (Red) chases when visible; Pinky (Pink) predicts 4 tiles ahead; "
            "Inky (Blue) flanks via Blinky's vector; Clyde (Orange) alternates chase "
            "and scatter by distance. Shortcuts: Space (Pause), R (Restart), M (Mode), "
            "F11 (Fullscreen), 1-8 (Switch Pages).",
        ),
    ]

    for idx, (title, col, body) in enumerate(sections):
        r_idx = idx // 2
        c_idx = idx % 2
        card = pygame.Rect(area.x + pad + c_idx * (col_w + pad), area.y + pad + r_idx * (row_h + gap), col_w, row_h)
        draw_card(surface, card, bg=BG_SURFACE, border=BORDER_SUBTLE)
        pygame.draw.rect(surface, col, pygame.Rect(card.x + 18, card.y, 56, 3), border_radius=2)
        surface.blit(fonts.h1.render(title, True, col), (card.x + 20, card.y + 22))
        cy = card.y + 62
        for ln in wrap_text(body, fonts.body, card.width - 40):
            surface.blit(fonts.body.render(ln, True, TEXT_PRIMARY), (card.x + 20, cy))
            cy += 22

    return []
