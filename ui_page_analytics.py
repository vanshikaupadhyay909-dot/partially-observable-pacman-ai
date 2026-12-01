"""Interactive Performance Analytics & Algorithm Comparison Dashboard Page."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pygame

from analytics import AnalyticsTracker, GameMetrics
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
    draw_button,
    draw_card,
)


def render_analytics_page(
    surface: pygame.Surface,
    area: pygame.Rect,
    fonts: ThemeFonts,
    analytics: AnalyticsTracker,
    mouse_pos: Tuple[int, int],
) -> List[InteractiveRect]:
    """Render real-data KPIs, Score/Survival charts, and Algorithm Comparison bars."""
    controls: List[InteractiveRect] = []
    pad = 16
    gap = 12

    stats = analytics.get_overview_stats()
    records: List[GameMetrics] = analytics.records

    # Header bar inside page
    hdr_h = 46
    hdr_rect = pygame.Rect(area.x + pad, area.y + pad, area.width - pad * 2, hdr_h)
    surface.blit(fonts.h1.render("Performance Analytics & Algorithm Benchmarks", True, TEXT_PRIMARY), (hdr_rect.x, hdr_rect.y + 8))

    bench_btn = pygame.Rect(hdr_rect.right - 415, hdr_rect.y + 4, 225, 34)
    draw_button(
        surface,
        fonts,
        bench_btn,
        "Run Algorithm Comparison",
        accent=ELECTRIC_PURPLE,
        hovered=bench_btn.collidepoint(mouse_pos),
        icon="cpu",
        primary=True,
    )
    controls.append(InteractiveRect(bench_btn, "run_algo_benchmark", "Execute real headless episodes for Random, A*, POMDP, and POMDP+QL agents."))

    exp_btn = pygame.Rect(bench_btn.right + 10, hdr_rect.y + 4, 180, 34)
    draw_button(
        surface,
        fonts,
        exp_btn,
        "Export Matplotlib PNG",
        accent=NEON_CYAN,
        hovered=exp_btn.collidepoint(mouse_pos),
        icon="analytics",
    )
    controls.append(InteractiveRect(exp_btn, "export_graphs", "Export 4-panel Matplotlib report to outputs/performance_summary.png."))

    # Row 1: 8 Compact KPI Cards (4x2 grid)
    kpi_y = hdr_rect.bottom + 8
    kw = (area.width - pad * 2 - gap * 3) // 4
    kh = 64
    kpis = [
        ("Avg Score", f"{stats['avg_score']:.0f}", NEON_CYAN),
        ("Avg Survival Time", f"{stats['avg_survival']:.1f}s", STATUS_GREEN),
        ("Avg Pellets", f"{stats['avg_pellets']:.0f} / 204", PACMAN_YELLOW),
        ("Avg Deaths", f"{stats['avg_deaths']:.2f}", STATUS_RED),
        ("Exploration %", f"{stats['avg_exploration']:.1f}%", ELECTRIC_PURPLE),
        ("Avg Decision Time", f"{stats['avg_decision_ms']:.2f} ms", NEON_CYAN),
        ("Ghost Avoidance", f"{stats['ghost_avoidance_rate']:.1f}%", STATUS_AMBER),
        ("AI Success Rate", f"{stats['ai_success_rate']:.1f}%", STATUS_GREEN),
    ]
    for idx, (lbl, val, col) in enumerate(kpis):
        r_i = idx // 4
        c_i = idx % 4
        kr = pygame.Rect(area.x + pad + c_i * (kw + gap), kpi_y + r_i * (kh + 8), kw, kh)
        draw_card(surface, kr, bg=BG_CARD, shadow=False)
        pygame.draw.rect(surface, col, pygame.Rect(kr.x, kr.y + 10, 3, kr.height - 20), border_radius=2)
        surface.blit(fonts.small.render(lbl, True, TEXT_MUTED), (kr.x + 12, kr.y + 10))
        surface.blit(fonts.h1.render(val, True, TEXT_PRIMARY), (kr.x + 12, kr.y + 28))

    # Row 2: Two Chart Cards (Left: Score & Survival Trend, Right: Algorithm Comparison)
    charts_y = kpi_y + kh * 2 + 20
    charts_h = area.bottom - charts_y - pad
    cw = (area.width - pad * 2 - gap) // 2
    left_chart = pygame.Rect(area.x + pad, charts_y, cw, charts_h)
    right_chart = pygame.Rect(left_chart.right + gap, charts_y, cw, charts_h)

    draw_card(surface, left_chart, bg=BG_SURFACE)
    draw_card(surface, right_chart, bg=BG_SURFACE)

    _draw_trend_chart(surface, left_chart, fonts, records[-12:])
    _draw_algo_comparison_chart(surface, right_chart, fonts, analytics.get_algorithm_comparison())

    return controls


def _draw_trend_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: ThemeFonts,
    records: List[GameMetrics],
) -> None:
    surface.blit(fonts.h2.render("Score & Survival Time (Recent Games)", True, NEON_CYAN), (rect.x + 16, rect.y + 12))
    plot = pygame.Rect(rect.x + 46, rect.y + 48, rect.width - 68, rect.height - 102)
    pygame.draw.rect(surface, (8, 12, 22), plot, border_radius=6)
    pygame.draw.rect(surface, BORDER_SUBTLE, plot, width=1, border_radius=6)

    if not records:
        msg = fonts.body.render("No games recorded yet. Play or run benchmark.", True, TEXT_MUTED)
        surface.blit(msg, (plot.centerx - msg.get_width() // 2, plot.centery - 8))
        return

    max_score = max(300, max(r.total_score for r in records))
    max_surv = max(20.0, max(r.survival_time_sec for r in records))

    # Grid lines
    for frac in (0.25, 0.5, 0.75):
        gy = int(plot.bottom - frac * (plot.height - 16) - 8)
        pygame.draw.line(surface, (26, 36, 58), (plot.x + 4, gy), (plot.right - 4, gy), 1)
        surface.blit(fonts.mono_sm.render(f"{int(max_score * frac)}", True, TEXT_MUTED), (rect.x + 8, gy - 6))

    n = len(records)
    bar_w = max(8, min(28, (plot.width - 24) // max(1, n * 2)))
    surv_pts: List[Tuple[int, int]] = []
    short_map = {"RANDOM": "RND", "ASTAR": "A*", "AI+QL": "AI+QL", "HUMAN": "HUM", "AI": "AI"}
    for i, r in enumerate(records):
        cx = int(plot.x + 18 + (i + 0.5) * ((plot.width - 36) / n))
        bh = int((r.total_score / max_score) * (plot.height - 24))
        br = pygame.Rect(cx - bar_w // 2, plot.bottom - bh - 4, bar_w, bh)
        pygame.draw.rect(surface, NEON_CYAN, br, border_radius=3)

        sy = int(plot.bottom - 8 - (r.survival_time_sec / max_surv) * (plot.height - 24))
        surv_pts.append((cx, sy))
        lbl = short_map.get(r.mode, r.mode[:5])
        surface.blit(fonts.mono_sm.render(lbl, True, TEXT_MUTED), (cx - 12, plot.bottom + 6))

    if len(surv_pts) >= 2:
        pygame.draw.lines(surface, STATUS_GREEN, False, surv_pts, 2)
    for pt in surv_pts:
        pygame.draw.circle(surface, STATUS_GREEN, pt, 4)

    surface.blit(fonts.small.render("Cyan Bars = Score   |   Green Line = Survival Time", True, TEXT_SECONDARY), (rect.x + 16, rect.bottom - 22))


def _draw_algo_comparison_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: ThemeFonts,
    algo_stats: Dict[str, Dict[str, float]],
) -> None:
    surface.blit(fonts.h2.render("Algorithm Comparison (Actual Runs)", True, ELECTRIC_PURPLE), (rect.x + 16, rect.y + 12))
    plot = pygame.Rect(rect.x + 18, rect.y + 48, rect.width - 36, rect.height - 86)
    pygame.draw.rect(surface, (8, 12, 22), plot, border_radius=6)
    pygame.draw.rect(surface, BORDER_SUBTLE, plot, width=1, border_radius=6)

    names = ["Random", "A* Only", "POMDP AI", "POMDP+QL"]
    colors = [STATUS_RED, STATUS_AMBER, NEON_CYAN, ELECTRIC_PURPLE]
    max_sc = max(500.0, max(algo_stats[k]["score"] for k in names))

    row_h = max(38, (plot.height - 24) // 4)
    cy = plot.y + 14
    for name, col in zip(names, colors):
        d = algo_stats[name]
        cnt = int(d["count"])
        score = d["score"]
        pel = d["pellets"]
        win = d["win_rate"]

        surface.blit(fonts.h3.render(f"{name} (n={cnt})", True, TEXT_PRIMARY), (plot.x + 12, cy))
        val_str = f"Score {score:.0f} | Pellets {pel:.0f} | Win {win:.0f}%" if cnt > 0 else "No benchmark runs yet"
        surface.blit(fonts.mono_sm.render(val_str, True, TEXT_SECONDARY if cnt > 0 else TEXT_MUTED), (plot.right - 255, cy + 2))

        bar_bg = pygame.Rect(plot.x + 12, cy + 20, plot.width - 24, 12)
        pygame.draw.rect(surface, BG_CARD, bar_bg, border_radius=6)
        if cnt > 0 and score > 0:
            fw = max(6, int((score / max_sc) * bar_bg.width))
            pygame.draw.rect(surface, col, pygame.Rect(bar_bg.x, bar_bg.y, fw, bar_bg.height), border_radius=6)
        cy += row_h

    surface.blit(fonts.small.render("Click 'Run Algorithm Comparison' above to benchmark all 4 agents live.", True, TEXT_MUTED), (rect.x + 16, rect.bottom - 22))
