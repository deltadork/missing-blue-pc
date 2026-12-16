"""Native-resolution Japanese text rendering and layout for Missing Blue."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

# 16-entry RGBA lookup table for Missing Blue's 4bpp anti-aliased PS2 bitmap font (AQDATA[1], 26x26)
# Values 0 = transparent, 1..4 = dark outline/shadow halo, 5..15 = anti-aliased white glyph core
_PS2_FONT_LUT = np.array(
    [
        [0, 0, 0, 0],        # 0: transparent
        [0, 0, 0, 80],       # 1: outer shadow/halo
        [0, 0, 0, 155],      # 2: mid shadow
        [0, 0, 0, 215],      # 3: inner outline
        [0, 0, 0, 245],      # 4: solid black outline
        [35, 35, 38, 250],   # 5
        [64, 64, 68, 252],   # 6
        [92, 92, 96, 255],   # 7
        [118, 118, 122, 255],# 8
        [142, 142, 146, 255],# 9
        [164, 164, 168, 255],# 10
        [182, 182, 186, 255],# 11
        [198, 198, 202, 255],# 12
        [212, 212, 216, 255],# 13
        [224, 224, 228, 255],# 14
        [234, 234, 238, 255],# 15: soft PS2 off-white core
    ],
    dtype=np.uint8,
)


class Ps2BitmapFont:
    """Direct renderer for Missing Blue's native 26x26 4bpp JIS X 0208 font in AQDATA[1]."""

    def __init__(self, raw_data: bytes, glyph_size: int = 26):
        self.data = raw_data
        self.glyph_size = glyph_size
        self.glyph_bytes = (glyph_size * glyph_size) // 2
        self.num_glyphs = len(raw_data) // self.glyph_bytes
        self._cache: Dict[int, pygame.Surface] = {}

    def _char_to_index(self, ch: str) -> Optional[int]:
        if ch == " ":
            ch = "\u3000"
        elif 0x21 <= ord(ch) <= 0x7E:
            ch = chr(ord(ch) + 0xFEE0)
        try:
            b = ch.encode("euc_jp")
        except UnicodeEncodeError:
            return None
        if len(b) == 2 and 0xA1 <= b[0] <= 0xFE and 0xA1 <= b[1] <= 0xFE:
            idx = (b[0] - 0xA1) * 94 + (b[1] - 0xA1)
            if 0 <= idx < self.num_glyphs:
                return idx
        return None

    def get_glyph(self, ch: str) -> Optional[pygame.Surface]:
        idx = self._char_to_index(ch)
        if idx is None:
            return None
        if idx in self._cache:
            return self._cache[idx]
        start = idx * self.glyph_bytes
        g = np.frombuffer(self.data[start : start + self.glyph_bytes], dtype=np.uint8)
        pix = np.empty(self.glyph_size * self.glyph_size, dtype=np.uint8)
        pix[0::2] = g & 0x0F
        pix[1::2] = (g >> 4) & 0x0F
        rgba = _PS2_FONT_LUT[pix].reshape((self.glyph_size, self.glyph_size, 4))
        surf = pygame.image.frombuffer(rgba.tobytes(), (self.glyph_size, self.glyph_size), "RGBA").convert_alpha()
        self._cache[idx] = surf
        return surf

    def wrap_lines(self, text: str, max_chars: int = 23) -> List[str]:
        lines: List[str] = []
        for para in text.split("\n"):
            if not para:
                lines.append("")
                continue
            cur = ""
            for ch in para:
                if len(cur) >= max_chars:
                    if ch in HANGING_PUNCT and len(cur) > 1:
                        lines.append(cur + ch)
                        cur = ""
                    else:
                        lines.append(cur)
                        cur = ch
                else:
                    cur += ch
            if cur:
                lines.append(cur)
        return lines

    def render_line(self, text: str, target_px: int, advance_px: int = 26) -> pygame.Surface:
        if not text:
            return pygame.Surface((1, max(1, target_px)), pygame.SRCALPHA)
        gs = self.glyph_size
        raw_w = max(gs, (len(text) - 1) * advance_px + gs)
        strip = pygame.Surface((raw_w, gs + 3), pygame.SRCALPHA)
        x = 0
        for ch in text:
            surf = self.get_glyph(ch)
            if surf is not None:
                # Subtle 1px vertical shadow only; AQDATA[1] already carries the native 1..4 outline
                sh = surf.copy()
                sh.fill((0, 0, 0, 75), special_flags=pygame.BLEND_RGBA_MULT)
                strip.blit(sh, (x, 1))
                strip.blit(surf, (x, 0))
            x += advance_px
        scale = target_px / float(gs)
        out_w = max(1, int(round(raw_w * scale)))
        out_h = max(1, int(round((gs + 3) * scale)))
        return pygame.transform.smoothscale(strip, (out_w, out_h))

HANGING_PUNCT = set("。、．，・：；！？）」』】〉》〕］｝ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮー")

_PREFERRED_FONTS = [
    ("MS Gothic", r"C:\Windows\Fonts\msgothic.ttc"),
    ("Yu Gothic Medium", r"C:\Windows\Fonts\YuGothM.ttc"),
    ("BIZ UDGothic", r"C:\Windows\Fonts\BIZ-UDGothicR.ttc"),
    ("Yu Gothic Bold", r"C:\Windows\Fonts\YuGothB.ttc"),
    ("Meiryo", r"C:\Windows\Fonts\meiryo.ttc"),
]


def discover_japanese_fonts() -> List[Tuple[str, str]]:
    """Return available (display_name, path) Japanese fonts on Windows."""
    found: List[Tuple[str, str]] = []
    for label, path in _PREFERRED_FONTS:
        if os.path.isfile(path):
            found.append((label, path))
    if not found:
        sys_font = pygame.font.match_font("msgothic,meiryo,yugothic")
        if sys_font:
            found.append(("System Japanese", sys_font))
    return found


def wrap_japanese_lines(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
    """Wrap Japanese text cleanly into lines fitting max_width, respecting hanging punctuation."""
    lines: List[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        cur = ""
        for ch in para:
            candidate = cur + ch
            w, _ = font.size(candidate)
            if w > max_width and cur:
                if ch in HANGING_PUNCT and len(cur) > 1:
                    lines.append(candidate)
                    cur = ""
                else:
                    lines.append(cur)
                    cur = ch
            else:
                cur = candidate
        if cur:
            lines.append(cur)
    return lines


def render_outlined_text(
    font: pygame.font.Font,
    text: str,
    color: Tuple[int, int, int] = (248, 250, 255),
    outline_color: Tuple[int, int, int] = (12, 16, 28),
    outline_px: int = 2,
) -> pygame.Surface:
    """Render crisp text with a clean dark outline/drop-shadow."""
    fg = font.render(text, True, color)
    if outline_px <= 0:
        return fg
    bg = font.render(text, True, outline_color)
    w, h = fg.get_size()
    surf = pygame.Surface((w + outline_px * 2, h + outline_px * 2), pygame.SRCALPHA)
    for dx in (-outline_px, 0, outline_px):
        for dy in (-outline_px, 0, outline_px):
            if dx == 0 and dy == 0:
                continue
            surf.blit(bg, (outline_px + dx, outline_px + dy))
    surf.blit(fg, (outline_px, outline_px))
    return surf
