"""Native-resolution Japanese text rendering and layout for Missing Blue."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
from PIL import Image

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
        [238, 238, 242, 255],# 15: clean PS2 white core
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
        self._cache: Dict[int, np.ndarray] = {}
        self._glyph_bounds_cache: Dict[int, Tuple[int, int]] = {}
        self._glyph_surf_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._line_cache: Dict[Tuple[str, int, int, bool], pygame.Surface] = {}

    def _char_to_index(self, ch: str) -> Optional[int]:
        if ch == " ":
            ch = "\u3000"
        elif ch == "-":
            ch = "\u2212"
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

    def get_glyph_rgba(self, ch: str) -> Optional[np.ndarray]:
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
        self._cache[idx] = rgba
        return rgba

    def get_glyph(self, ch: str) -> Optional[pygame.Surface]:
        rgba = self.get_glyph_rgba(ch)
        if rgba is None:
            return None
        return pygame.image.frombuffer(rgba.tobytes(), (self.glyph_size, self.glyph_size), "RGBA").convert_alpha()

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

    def get_glyph_surf(self, ch: str, target_px: int) -> Optional[pygame.Surface]:
        idx = self._char_to_index(ch)
        if idx is None:
            return None
        key = (idx, target_px)
        cached = self._glyph_surf_cache.get(key)
        if cached is not None:
            return cached
        rgba = self.get_glyph_rgba(ch)
        if rgba is None:
            return None
        gs = self.glyph_size
        if target_px != gs:
            pil_img = Image.fromarray(rgba, mode="RGBA").resize((target_px, target_px), Image.Resampling.BICUBIC)
            surf = pygame.image.frombuffer(pil_img.tobytes(), (target_px, target_px), "RGBA").convert_alpha()
        else:
            surf = pygame.image.frombuffer(rgba.tobytes(), (gs, gs), "RGBA").convert_alpha()
        if len(self._glyph_surf_cache) > 4096:
            # Drop oldest quarter without wiping active glyphs
            for k in list(self._glyph_surf_cache.keys())[:1024]:
                self._glyph_surf_cache.pop(k, None)
        self._glyph_surf_cache[key] = surf
        return surf

    def _get_glyph_x_bounds(self, ch: str) -> Tuple[int, int]:
        idx = self._char_to_index(ch)
        if idx is None:
            return (0, self.glyph_size)
        cached = self._glyph_bounds_cache.get(idx)
        if cached is not None:
            return cached
        rgba = self.get_glyph_rgba(ch)
        if rgba is None:
            return (0, self.glyph_size)
        cols = np.flatnonzero((rgba[:, :, 3] > 24).any(axis=0))
        if len(cols) == 0:
            res = (0, max(1, int(self.glyph_size * 0.45)))
        else:
            res = (int(cols[0]), int(cols[-1]) + 1)
        self._glyph_bounds_cache[idx] = res
        return res

    def _layout_proportional(self, text: str, target_px: int, advance_px: int) -> Tuple[int, int, List[Tuple[str, int, int, int]]]:
        """Return (out_w, out_h, [(ch, dst_x, crop_x0_scaled, crop_w_scaled), ...]) using real glyph ink bounds."""
        gs = self.glyph_size
        scale = target_px / float(gs)
        cur_x = 0.0
        items: List[Tuple[str, int, int, int]] = []
        for ch in text:
            if ch == " ":
                cur_x += advance_px * 0.42
                continue
            if 0x21 <= ord(ch) <= 0x7E:
                gx0, gx1 = self._get_glyph_x_bounds(ch)
                gw = max(4, gx1 - gx0)
                sx0 = max(0, int(round(gx0 * scale)))
                sw = max(1, min(target_px - sx0, int(round(gw * scale))))
                dx = int(round(cur_x * scale))
                items.append((ch, dx, sx0, sw))
                # Outline is ~1.5px around white core, so gw - 1.0 gives tight kerning without eating strokes
                cur_x += max(5.0, gw - 1.0)
            else:
                dx = int(round(cur_x * scale))
                items.append((ch, dx, 0, target_px))
                cur_x += float(advance_px)
        last_end = max([dx + sw for _ch, dx, _sx0, sw in items], default=0)
        out_w = max(1, int(round(cur_x * scale)), last_end)
        out_h = max(1, int(round((gs + 2) * scale)))
        return out_w, out_h, items

    def measure_line_width(
        self,
        text: str,
        target_px: int,
        advance_px: int = 26,
        proportional_ascii: bool = False,
    ) -> int:
        if not text:
            return 0
        if proportional_ascii:
            out_w, _, _ = self._layout_proportional(text, target_px, advance_px)
            return out_w
        gs = self.glyph_size
        scale = target_px / float(gs)
        return max(1, int(round(max(gs, (len(text) - 1) * advance_px + gs) * scale)))

    def render_line(
        self,
        text: str,
        target_px: int,
        advance_px: int = 26,
        proportional_ascii: bool = False,
    ) -> pygame.Surface:
        if not text:
            return pygame.Surface((1, max(1, target_px)), pygame.SRCALPHA)
        key = (text, target_px, advance_px, proportional_ascii)
        cached = self._line_cache.get(key)
        if cached is not None:
            return cached
        gs = self.glyph_size
        scale = target_px / float(gs)
        if proportional_ascii:
            out_w, out_h, items = self._layout_proportional(text, target_px, advance_px)
            surf = pygame.Surface((out_w, out_h), pygame.SRCALPHA)
            for ch, dx, sx0, sw in items:
                g_surf = self.get_glyph_surf(ch, target_px)
                if g_surf is not None:
                    gh = g_surf.get_height()
                    cw = min(sw, max(0, g_surf.get_width() - sx0))
                    if cw > 0:
                        surf.blit(g_surf, (dx, 0), area=pygame.Rect(sx0, 0, cw, gh))
        else:
            raw_w = max(gs, (len(text) - 1) * advance_px + gs)
            raw_h = gs + 2
            out_w = max(1, int(round(raw_w * scale)))
            out_h = max(1, int(round(raw_h * scale)))
            surf = pygame.Surface((out_w, out_h), pygame.SRCALPHA)
            step = advance_px * scale
            for i, ch in enumerate(text):
                g_surf = self.get_glyph_surf(ch, target_px)
                if g_surf is not None:
                    surf.blit(g_surf, (int(round(i * step)), 0))
        if len(self._line_cache) > 256:
            for k in list(self._line_cache.keys())[:64]:
                self._line_cache.pop(k, None)
        self._line_cache[key] = surf
        return surf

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
