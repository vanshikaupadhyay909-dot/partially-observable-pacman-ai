"""Futuristic AI Laboratory UI Theme, Vector Icons, and Reusable Widgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame


# Futuristic AI Laboratory Palette
BG_DEEP = (7, 11, 20)
BG_SURFACE = (12, 18, 32)
BG_CARD = (17, 25, 44)
BG_CARD_HOVER = (23, 34, 58)
BG_NAV = (10, 15, 27)
BORDER_SUBTLE = (38, 53, 84)
BORDER_GLOW = (56, 189, 248)

TEXT_PRIMARY = (238, 244, 255)
TEXT_SECONDARY = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)

NEON_CYAN = (34, 211, 238)
ELECTRIC_PURPLE = (168, 85, 247)
PACMAN_YELLOW = (250, 204, 21)
STATUS_GREEN = (34, 197, 94)
STATUS_AMBER = (245, 158, 11)
STATUS_RED = (239, 68, 68)
STATUS_BLUE = (59, 130, 246)


class ThemeFonts:
    """Cached typography scale for the AI Laboratory interface."""

    def __init__(self) -> None:
        self.hero = pygame.font.SysFont("segoeui", 26, bold=True)
        self.h1 = pygame.font.SysFont("segoeui", 20, bold=True)
        self.h2 = pygame.font.SysFont("segoeui", 15, bold=True)
        self.h3 = pygame.font.SysFont("segoeui", 13, bold=True)
        self.body = pygame.font.SysFont("segoeui", 13)
        self.small = pygame.font.SysFont("segoeui", 11)
        self.mono = pygame.font.SysFont("consolas", 12)
        self.mono_sm = pygame.font.SysFont("consolas", 11)
        self.kpi = pygame.font.SysFont("segoeui", 24, bold=True)


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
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


def draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    bg: Tuple[int, int, int] = BG_CARD,
    border: Tuple[int, int, int] = BORDER_SUBTLE,
    glow: Optional[Tuple[int, int, int]] = None,
    radius: int = 10,
    shadow: bool = True,
) -> None:
    """Draw a rounded card with subtle shadow and optional neon border glow."""
    if shadow:
        sh = pygame.Surface((rect.width + 6, rect.height + 6), pygame.SRCALPHA)
        pygame.draw.rect(sh, (0, 0, 0, 75), sh.get_rect(), border_radius=radius + 2)
        surface.blit(sh, (rect.x - 1, rect.y + 3))

    if glow is not None:
        gl = pygame.Surface((rect.width + 8, rect.height + 8), pygame.SRCALPHA)
        pygame.draw.rect(gl, (*glow, 38), gl.get_rect(), border_radius=radius + 3)
        surface.blit(gl, (rect.x - 4, rect.y - 4))
        border = glow

    pygame.draw.rect(surface, bg, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


def draw_badge(
    surface: pygame.Surface,
    font: pygame.font.Font,
    x: int,
    y: int,
    text: str,
    color: Tuple[int, int, int],
    dot: bool = False,
) -> int:
    """Draw a compact pill badge and return its width."""
    txt_s = font.render(text, True, color)
    pad_l = 18 if dot else 10
    w = txt_s.get_width() + pad_l + 10
    rect = pygame.Rect(x, y, w, 22)
    bg = (max(10, color[0] // 6), max(14, color[1] // 6), max(22, color[2] // 6))
    pygame.draw.rect(surface, bg, rect, border_radius=11)
    pygame.draw.rect(surface, color, rect, width=1, border_radius=11)
    if dot:
        pygame.draw.circle(surface, color, (x + 10, y + 11), 3)
    surface.blit(txt_s, (x + pad_l, y + 3))
    return w


def draw_icon(
    surface: pygame.Surface,
    name: str,
    cx: int,
    cy: int,
    size: int,
    color: Tuple[int, int, int],
) -> None:
    """Draw crisp geometric vector icons without font glyph dependencies."""
    r = max(4, size // 2)
    if name == "overview":
        # 2x2 dashboard grid
        g = r - 1
        pygame.draw.rect(surface, color, pygame.Rect(cx - g, cy - g, g - 1, g - 1), border_radius=2)
        pygame.draw.rect(surface, color, pygame.Rect(cx + 2, cy - g, g - 1, g - 1), border_radius=2)
        pygame.draw.rect(surface, color, pygame.Rect(cx - g, cy + 2, g - 1, g - 1), border_radius=2)
        pygame.draw.rect(surface, color, pygame.Rect(cx + 2, cy + 2, g - 1, g - 1), border_radius=2)
    elif name == "simulation":
        # Pac-Man silhouette
        pts = [(cx, cy)]
        for i in range(15):
            a = 0.45 + (2 * math.pi - 0.9) * (i / 14)
            pts.append((int(cx + r * math.cos(a)), int(cy - r * math.sin(a))))
        pygame.draw.polygon(surface, color, pts)
    elif name == "brain" or name == "cpu":
        # Neural chip
        box = pygame.Rect(cx - r + 2, cy - r + 2, (r - 2) * 2, (r - 2) * 2)
        pygame.draw.rect(surface, color, box, width=2, border_radius=3)
        pygame.draw.circle(surface, color, (cx, cy), max(2, r // 3))
        for off in (-3, 3):
            pygame.draw.line(surface, color, (cx + off, cy - r), (cx + off, box.top), 1)
            pygame.draw.line(surface, color, (cx + off, box.bottom), (cx + off, cy + r), 1)
    elif name == "belief" or name == "eye":
        # Radar / Belief wave
        pygame.draw.circle(surface, color, (cx, cy), r, width=1)
        pygame.draw.circle(surface, color, (cx, cy), max(3, r // 2), width=1)
        pygame.draw.circle(surface, color, (cx, cy), 2)
    elif name == "path" or name == "route":
        # Connected path nodes
        p1 = (cx - r + 1, cy + r - 2)
        p2 = (cx, cy - 2)
        p3 = (cx + r - 1, cy - r + 2)
        pygame.draw.lines(surface, color, False, [p1, p2, p3], 2)
        for p in (p1, p2, p3):
            pygame.draw.circle(surface, color, p, 2)
    elif name == "analytics":
        # Bar chart
        bw = max(2, r // 2)
        pygame.draw.rect(surface, color, pygame.Rect(cx - r + 1, cy, bw, r))
        pygame.draw.rect(surface, color, pygame.Rect(cx - 1, cy - r // 2, bw, r + r // 2))
        pygame.draw.rect(surface, color, pygame.Rect(cx + r - bw - 1, cy - r + 2, bw, r * 2 - 2))
    elif name == "settings":
        # Sliders
        for idx, dy in enumerate((-4, 0, 4)):
            pygame.draw.line(surface, color, (cx - r, cy + dy), (cx + r, cy + dy), 1)
            kx = cx - 3 + idx * 3
            pygame.draw.circle(surface, color, (kx, cy + dy), 2)
    elif name == "about":
        pygame.draw.circle(surface, color, (cx, cy), r, width=2)
        pygame.draw.circle(surface, color, (cx, cy - r // 2 + 1), 1)
        pygame.draw.line(surface, color, (cx, cy - 1), (cx, cy + r // 2), 2)
    elif name == "sound_on":
        pygame.draw.polygon(surface, color, [(cx - 5, cy - 2), (cx - 1, cy - 2), (cx + 3, cy - 5), (cx + 3, cy + 5), (cx - 1, cy + 2), (cx - 5, cy + 2)])
        pygame.draw.arc(surface, color, pygame.Rect(cx + 2, cy - 4, 5, 8), -1.0, 1.0, 1)
    elif name == "sound_off":
        pygame.draw.polygon(surface, color, [(cx - 5, cy - 2), (cx - 1, cy - 2), (cx + 3, cy - 5), (cx + 3, cy + 5), (cx - 1, cy + 2), (cx - 5, cy + 2)])
        pygame.draw.line(surface, STATUS_RED, (cx - 5, cy - 5), (cx + 6, cy + 5), 2)
    elif name == "fullscreen":
        s = r - 1
        pygame.draw.lines(surface, color, False, [(cx - s, cy - 2), (cx - s, cy - s), (cx - 2, cy - s)], 2)
        pygame.draw.lines(surface, color, False, [(cx + 2, cy - s), (cx + s, cy - s), (cx + s, cy - 2)], 2)
        pygame.draw.lines(surface, color, False, [(cx - s, cy + 2), (cx - s, cy + s), (cx - 2, cy + s)], 2)
        pygame.draw.lines(surface, color, False, [(cx + 2, cy + s), (cx + s, cy + s), (cx + s, cy + 2)], 2)
    elif name == "play":
        pygame.draw.polygon(surface, color, [(cx - 4, cy - 5), (cx + 5, cy), (cx - 4, cy + 5)])
    elif name == "pause":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 4, cy - 5, 3, 10))
        pygame.draw.rect(surface, color, pygame.Rect(cx + 1, cy - 5, 3, 10))
    elif name == "restart":
        pygame.draw.arc(surface, color, pygame.Rect(cx - r, cy - r, r * 2, r * 2), 0.5, 5.4, 2)
        pygame.draw.polygon(surface, color, [(cx + r - 1, cy - 4), (cx + r + 2, cy + 1), (cx + r - 4, cy + 1)])
    elif name == "shield":
        pygame.draw.polygon(surface, color, [(cx, cy - r), (cx + r - 1, cy - r // 2), (cx + r - 2, cy + 2), (cx, cy + r), (cx - r + 2, cy + 2), (cx - r + 1, cy - r // 2)], width=2)
    elif name == "target":
        pygame.draw.circle(surface, color, (cx, cy), r, width=1)
        pygame.draw.circle(surface, color, (cx, cy), max(2, r // 2), width=1)
        pygame.draw.circle(surface, color, (cx, cy), 2)
    elif name == "feedback":
        pygame.draw.rect(surface, color, pygame.Rect(cx - r + 1, cy - r + 2, (r - 1) * 2, (r - 2) * 2), width=2, border_radius=3)
        pygame.draw.lines(surface, color, False, [(cx - 4, cy), (cx - 1, cy + 3), (cx + 5, cy - 3)], 2)


@dataclass
class InteractiveRect:
    """Tracks a clickable control with optional tooltip for the current frame."""
    rect: pygame.Rect
    action_id: str
    tooltip: str = ""
    payload: object = None


class ToastManager:
    """Non-blocking animated toast notifications for game and AI events."""

    def __init__(self) -> None:
        self.toasts: List[Tuple[str, Tuple[int, int, int], float]] = []

    def push(self, message: str, color: Tuple[int, int, int] = NEON_CYAN, duration: float = 2.6) -> None:
        # Avoid duplicate spam back-to-back
        if self.toasts and self.toasts[-1][0] == message:
            return
        self.toasts.append((message, color, duration))
        if len(self.toasts) > 3:
            self.toasts.pop(0)

    def update(self, dt: float) -> None:
        self.toasts = [(m, c, ttl - dt) for m, c, ttl in self.toasts if ttl - dt > 0]

    def draw(self, surface: pygame.Surface, fonts: ThemeFonts) -> None:
        if not self.toasts:
            return
        sw, _ = surface.get_size()
        y = 70
        for msg, col, ttl in reversed(self.toasts):
            txt = fonts.body.render(msg, True, TEXT_PRIMARY)
            w = txt.get_width() + 34
            h = 32
            rect = pygame.Rect(sw - w - 18, y, w, h)
            alpha = int(235 * min(1.0, ttl * 2.0))
            box = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(box, (*BG_CARD, alpha), box.get_rect(), border_radius=8)
            pygame.draw.rect(box, (*col, alpha), box.get_rect(), width=1, border_radius=8)
            pygame.draw.rect(box, (*col, alpha), pygame.Rect(0, 4, 4, h - 8), border_radius=2)
            surface.blit(box, rect.topleft)
            surface.blit(txt, (rect.x + 14, rect.y + 7))
            y += h + 8


def draw_button(
    surface: pygame.Surface,
    fonts: ThemeFonts,
    rect: pygame.Rect,
    label: str,
    accent: Tuple[int, int, int] = NEON_CYAN,
    active: bool = False,
    hovered: bool = False,
    icon: Optional[str] = None,
    primary: bool = False,
) -> None:
    """Render a polished modern button with optional icon and hover glow."""
    if primary:
        bg = (max(16, accent[0] // 3), max(22, accent[1] // 3), max(34, accent[2] // 3))
        if hovered:
            bg = (max(24, accent[0] // 2), max(34, accent[1] // 2), max(48, accent[2] // 2))
        border = accent
    elif active:
        bg = (max(14, accent[0] // 5), max(20, accent[1] // 5), max(32, accent[2] // 5))
        border = accent
    elif hovered:
        bg = BG_CARD_HOVER
        border = accent
    else:
        bg = BG_CARD
        border = BORDER_SUBTLE

    if hovered or primary:
        gl = pygame.Surface((rect.width + 6, rect.height + 6), pygame.SRCALPHA)
        pygame.draw.rect(gl, (*accent, 34), gl.get_rect(), border_radius=9)
        surface.blit(gl, (rect.x - 3, rect.y - 3))

    pygame.draw.rect(surface, bg, rect, border_radius=7)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=7)

    txt = fonts.h3.render(label, True, TEXT_PRIMARY)
    if icon:
        total_w = 18 + txt.get_width()
        sx = rect.centerx - total_w // 2
        draw_icon(surface, icon, sx + 6, rect.centery, 12, accent if (active or hovered or primary) else TEXT_SECONDARY)
        surface.blit(txt, (sx + 18, rect.centery - txt.get_height() // 2))
    else:
        surface.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))


def draw_toggle(
    surface: pygame.Surface,
    rect: pygame.Rect,
    enabled: bool,
    accent: Tuple[int, int, int] = NEON_CYAN,
) -> None:
    """Render a sleek pill toggle switch."""
    bg = (max(16, accent[0] // 3), max(28, accent[1] // 3), max(40, accent[2] // 3)) if enabled else (30, 41, 59)
    border = accent if enabled else BORDER_SUBTLE
    pygame.draw.rect(surface, bg, rect, border_radius=rect.height // 2)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=rect.height // 2)
    knob_r = rect.height // 2 - 3
    kx = rect.right - knob_r - 3 if enabled else rect.x + knob_r + 3
    pygame.draw.circle(surface, TEXT_PRIMARY if enabled else TEXT_SECONDARY, (kx, rect.centery), knob_r)


def draw_tooltip(
    surface: pygame.Surface,
    fonts: ThemeFonts,
    text: str,
    mouse_pos: Tuple[int, int],
) -> None:
    """Render a clean floating tooltip near the mouse cursor."""
    if not text:
        return
    lines = wrap_text(text, fonts.small, 270)
    w = max(fonts.small.size(ln)[0] for ln in lines) + 20
    h = len(lines) * 16 + 14
    sw, sh = surface.get_size()
    tx = min(sw - w - 10, mouse_pos[0] + 14)
    ty = min(sh - h - 10, mouse_pos[1] + 16)
    rect = pygame.Rect(tx, ty, w, h)
    pygame.draw.rect(surface, (8, 13, 24), rect, border_radius=6)
    pygame.draw.rect(surface, NEON_CYAN, rect, width=1, border_radius=6)
    cy = rect.y + 7
    for ln in lines:
        surface.blit(fonts.small.render(ln, True, TEXT_PRIMARY), (rect.x + 10, cy))
        cy += 16
