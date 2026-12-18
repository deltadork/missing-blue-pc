"""Native-resolution UI overlay styled after Missing Blue (PS2), locked cleanly inside the 640x448 viewport."""

from __future__ import annotations

import datetime
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from .saves import SaveState, Settings, StatsData
from .textcodec import Ps2BitmapFont, discover_japanese_fonts, render_outlined_text, wrap_japanese_lines


@dataclass
class BacklogEntry:
    text: str
    voice_id: Optional[int] = None


class UIOverlay:
    """Renders crisp native-res Missing Blue UI strictly inside the game's 640x448 viewport rect."""

    def __init__(self, settings: Settings, ps2_font: Optional[Ps2BitmapFont] = None):
        self.settings = settings
        self.ps2_font = ps2_font
        sys_fonts = discover_japanese_fonts()
        self.fonts = ([("PS2 Original", "__ps2_aqdata1__")] if ps2_font is not None else []) + sys_fonts
        self._font_cache: dict[Tuple[int, bool], pygame.font.Font] = {}
        self._serif_font_cache: dict[Tuple[int, bool], pygame.font.Font] = {}
        self._og_frame_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._scaled_cache: Dict[Tuple[int, int, int, int], pygame.Surface] = {}
        self._alpha_rect_cache: Dict[Tuple[int, int, Tuple[int, int, int, int]], pygame.Surface] = {}
        self._backdrop_cache: Dict[Tuple[int, int, int, int], pygame.Surface] = {}
        self._bubble_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._tinted_text_cache: Dict[Tuple[str, int, Tuple[int, int, int], int], pygame.Surface] = {}
        self._grad_box_cache: Dict[Tuple[int, int, int], pygame.Surface] = {}
        self.hidden: bool = False
        self.textbox_visible: bool = False
        self.textbox_anim: float = 0.0
        self.mode: str = "opening"  # opening | title_intro | title_splash | title | sysdata_prompt | name_entry | adv | backlog | menu | save | load | options | bonus
        self.return_mode: str = "adv"  # where save/load/options returns to (title or menu)
        self.title_cursor: int = 0
        self.title_ripple_t: float = 0.0
        self.sysdata_cursor: int = 0
        self.name_editing: bool = False
        self.backlog_scroll: int = 0
        self.menu_cursor: int = 0
        self.menu_open_t: float = 1.0
        self.menu_ripple_t: float = 0.0
        self.opt_cursor: int = 0
        self.opt_idle_t: float = 0.0
        self.opt_open_t: float = 1.0
        self.opt_minus_rects: List[pygame.Rect] = []
        self.opt_plus_rects: List[pygame.Rect] = []
        self.opt_bar_rects: Dict[int, pygame.Rect] = {}
        self.save_cursor: int = 0
        self.save_scroll: int = 0
        self.save_page_rects: List[Tuple[pygame.Rect, int]] = []
        self.save_up_rect: Optional[pygame.Rect] = None
        self.save_down_rect: Optional[pygame.Rect] = None
        self.save_confirm_slot: Optional[int] = None
        self.save_confirm_cursor: int = 1  # 0=Yes, 1=No (safe default)
        self.save_confirm_yes_rect: Optional[pygame.Rect] = None
        self.save_confirm_no_rect: Optional[pygame.Rect] = None
        self.bonus_cursor: int = 0
        self.bonus_idle_t: float = 0.0
        self.bonus_open_t: float = 1.0
        self._title_rip_base: Optional[Tuple[int, np.ndarray, pygame.Surface]] = None
        self._title_rip_grid: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._rip_w: int = 160
        self._rip_h: int = 112
        self._rip_cur: np.ndarray = np.zeros((112, 160), dtype=np.float32)
        self._rip_prev: np.ndarray = np.zeros((112, 160), dtype=np.float32)
        self._rip_accum: float = 0.0
        self._rip_drop_timer: float = 0.85
        self.bonus_submode: str = "hub"  # hub | cg | bgm | se | voice | movie
        self.cg_tab: int = 0
        self.cg_tab_rects: List[Tuple[pygame.Rect, int]] = []
        self.cg_cursor: int = 0
        self.cg_viewing: Optional[int] = None
        self.cg_unlock_all: bool = False
        self.voice_tab: int = 0
        self.voice_tab_rects: List[Tuple[pygame.Rect, int]] = []
        self.sound_cursor: int = 0
        self.sound_scroll: int = 0
        self.playing_test_id: Optional[int] = None
        self.status_msg: str = ""
        self.status_timer: float = 0.0
        self.ips_btn_rect: Optional[pygame.Rect] = None

    def _is_ps2_font_active(self) -> bool:
        if self.ps2_font is None or not self.fonts:
            return False
        return self.fonts[self.settings.font_index % len(self.fonts)][1] == "__ps2_aqdata1__"

    def get_font(self, px: int, bold: bool = False) -> pygame.font.Font:
        key = (px, bold)
        if key in self._font_cache:
            return self._font_cache[key]
        sys_fonts = [f for f in self.fonts if f[1] != "__ps2_aqdata1__"]
        if sys_fonts:
            idx = self.settings.font_index % len(self.fonts)
            path = self.fonts[idx][1]
            if path == "__ps2_aqdata1__":
                path = sys_fonts[0][1]
            f = pygame.font.Font(path, px)
        else:
            f = pygame.font.SysFont("msgothic,meiryo", px)
        f.set_bold(bold)
        self._font_cache[key] = f
        return f

    def reload_fonts(self) -> None:
        self._font_cache.clear()
        self._serif_font_cache.clear()

    def get_serif_font(self, size_px: int, bold: bool = True) -> pygame.font.Font:
        key = (size_px, bold)
        if key in self._serif_font_cache:
            return self._serif_font_cache[key]
        candidates = (
            [r"C:\Windows\Fonts\timesbd.ttf", r"C:\Windows\Fonts\georgiab.ttf", r"C:\Windows\Fonts\times.ttf"]
            if bold
            else [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\georgia.ttf"]
        )
        font: Optional[pygame.font.Font] = None
        for path in candidates:
            if os.path.isfile(path):
                try:
                    font = pygame.font.Font(path, size_px)
                    break
                except Exception:
                    pass
        if font is None:
            font = pygame.font.SysFont("timesnewroman,georgia", size_px, bold=bold)
        self._serif_font_cache[key] = font
        return font

    def _blit_alpha_rect(self, screen: pygame.Surface, rect: pygame.Rect, rgba: Tuple[int, int, int, int]) -> None:
        w, h = max(1, rect.w), max(1, rect.h)
        key = (w, h, rgba)
        s = self._alpha_rect_cache.get(key)
        if s is None:
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            s.fill(rgba)
            if len(self._alpha_rect_cache) > 96:
                for k in list(self._alpha_rect_cache.keys())[:24]:
                    self._alpha_rect_cache.pop(k, None)
            self._alpha_rect_cache[key] = s
        screen.blit(s, rect.topleft)

    def _get_scaled(self, surf: pygame.Surface, size: Tuple[int, int], alpha: int = 255) -> pygame.Surface:
        w, h = max(1, size[0]), max(1, size[1])
        key = (id(surf), w, h, alpha)
        cached = self._scaled_cache.get(key)
        if cached is not None:
            return cached
        out = surf.copy() if surf.get_size() == (w, h) else pygame.transform.smoothscale(surf, (w, h))
        if alpha < 255:
            out.set_alpha(alpha)
        if len(self._scaled_cache) > 160:
            for k in list(self._scaled_cache.keys())[:40]:
                self._scaled_cache.pop(k, None)
        self._scaled_cache[key] = out
        return out

    def render_ui_text(
        self,
        text: str,
        target_px: int,
        color: Tuple[int, int, int] = (255, 255, 255),
        fallback_font: Optional[pygame.font.Font] = None,
        outline_color: Tuple[int, int, int] = (12, 16, 36),
        outline_px: int = 1,
        advance_px: int = 24,
    ) -> pygame.Surface:
        if not text:
            return pygame.Surface((1, max(1, target_px)), pygame.SRCALPHA)
        if self._is_ps2_font_active() and self.ps2_font is not None:
            if color != (255, 255, 255):
                tkey = (text, target_px, color, advance_px)
                tcached = self._tinted_text_cache.get(tkey)
                if tcached is not None:
                    return tcached
                surf = self.ps2_font.render_line(text, target_px, advance_px=advance_px, proportional_ascii=True).copy()
                surf.fill((*color, 255), special_flags=pygame.BLEND_RGBA_MULT)
                if len(self._tinted_text_cache) > 256:
                    for k in list(self._tinted_text_cache.keys())[:64]:
                        self._tinted_text_cache.pop(k, None)
                self._tinted_text_cache[tkey] = surf
                return surf
            return self.ps2_font.render_line(text, target_px, advance_px=advance_px, proportional_ascii=True)
        font = fallback_font or self.get_font(target_px)
        return render_outlined_text(font, text, color=color, outline_color=outline_color, outline_px=outline_px)

    def _get_og_cyan_frame(self, w: int, h: int, assets: Dict[str, object]) -> Optional[pygame.Surface]:
        fl = assets.get("cfg_frame_l")
        fm = assets.get("cfg_frame_m")
        fr = assets.get("cfg_frame_r")
        if not (isinstance(fl, pygame.Surface) and isinstance(fm, pygame.Surface) and isinstance(fr, pygame.Surface)):
            return None
        key = (w, h)
        cached = self._og_frame_cache.get(key)
        if cached is not None:
            return cached
        bw = max(5, int(round(8 * h / 24.0)))
        mw = max(1, w - bw * 2)
        frame = pygame.Surface((w, h), pygame.SRCALPHA)
        frame.blit(pygame.transform.smoothscale(fl, (bw, h)), (0, 0))
        frame.blit(pygame.transform.smoothscale(fm, (mw, h)), (bw, 0))
        frame.blit(pygame.transform.smoothscale(fr, (bw, h)), (w - bw, 0))
        if len(self._og_frame_cache) > 64:
            for k in list(self._og_frame_cache.keys())[:16]:
                self._og_frame_cache.pop(k, None)
        self._og_frame_cache[key] = frame
        return frame

    def _draw_og_config_box(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        active: bool,
        assets: Dict[str, object],
        open_p: float = 1.0,
        bar_ratio: Optional[float] = None,
        border_active: bool = False,
    ) -> None:
        iw = max(1, rect.w - 4)
        ih = max(1, rect.h - 4)
        inner = pygame.Rect(rect.x + 2, rect.y + 2, iw, ih)
        if active:
            self._blit_alpha_rect(screen, inner, (182, 26, 32, int(230 * open_p)))
            self._blit_alpha_rect(screen, pygame.Rect(inner.x, inner.y, iw, max(1, ih // 4)), (224, 62, 68, int(110 * open_p)))
        else:
            self._blit_alpha_rect(screen, inner, (32, 72, 138, int(145 * open_p)))
        if bar_ratio is not None:
            fw = int(iw * max(0.0, min(1.0, bar_ratio)))
            if fw > 0:
                bar_col = (92, 188, 255, int((200 if (active or border_active) else 145) * open_p))
                self._blit_alpha_rect(screen, pygame.Rect(inner.x, inner.y, fw, ih), bar_col)
        frame = self._get_og_cyan_frame(rect.w, rect.h, assets)
        if frame is not None:
            if open_p >= 0.99 and not (border_active and not active):
                screen.blit(frame, rect.topleft)
            else:
                f_draw = frame.copy()
                if border_active and not active:
                    f_draw.fill((255, 224, 210, 255), special_flags=pygame.BLEND_RGBA_MULT)
                if open_p < 0.99:
                    f_draw.set_alpha(int(255 * open_p))
                screen.blit(f_draw, rect.topleft)
        else:
            bd = (255, 232, 235) if (active or border_active) else (180, 228, 255)
            pygame.draw.rect(screen, bd, rect, 1)

    def notify(self, msg: str, seconds: float = 1.8) -> None:
        self.status_msg = msg
        self.status_timer = seconds

    def update(self, dt: float) -> None:
        if self.status_timer > 0:
            self.status_timer = max(0.0, self.status_timer - dt)
        target = 1.0 if self.textbox_visible else 0.0
        if self.textbox_anim < target:
            self.textbox_anim = min(target, self.textbox_anim + dt * 3.8)
        elif self.textbox_anim > target:
            self.textbox_anim = max(target, self.textbox_anim - dt * 4.8)

    def _draw_water_bubbles(self, screen: pygame.Surface, vp: pygame.Rect, tick_ms: int) -> None:
        if tick_ms <= 0:
            return
        t = tick_ms / 1000.0
        scale_h = vp.h / 448.0
        for i in range(14):
            seed = i * 1.6180339
            speed = 18.0 + (i % 5) * 6.0
            bx = vp.x + int(((math.sin(seed * 7.3) * 0.5 + 0.5) * 0.92 + 0.04) * vp.w + math.sin(t * 0.9 + seed) * 8)
            by = vp.y + int(vp.h - ((t * speed + i * 47.0) % (vp.h + 60)) + 30)
            rad = max(3, int((4 + (i % 4) * 3) * scale_h))
            if by + rad < vp.top or by - rad > vp.bottom:
                continue
            alpha = 32 + (i % 3) * 14
            bkey = (rad, alpha)
            bs = self._bubble_cache.get(bkey)
            if bs is None:
                sz = rad * 2 + 2
                bs = pygame.Surface((sz, sz), pygame.SRCALPHA)
                c = rad + 1
                pygame.draw.circle(bs, (210, 242, 255, alpha), (c, c), rad, width=1)
                pygame.draw.circle(bs, (235, 250, 255, alpha // 2), (c - rad // 3, c - rad // 3), max(1, rad // 4))
                self._bubble_cache[bkey] = bs
            screen.blit(bs, (bx - rad - 1, by - rad - 1))

    def _draw_water_backdrop(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        alpha_dim: int = 45,
        tick_ms: int = 0,
    ) -> None:
        screen.fill((0, 0, 0))
        if bg_surf is not None:
            key = (id(bg_surf), vp.w, vp.h, alpha_dim)
            baked = self._backdrop_cache.get(key)
            if baked is None:
                baked = pygame.transform.smoothscale(bg_surf, (vp.w, vp.h)).convert()
                if alpha_dim > 0:
                    wash = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
                    wash.fill((18, 42, 92, alpha_dim))
                    baked.blit(wash, (0, 0))
                if len(self._backdrop_cache) > 8:
                    self._backdrop_cache.clear()
                self._backdrop_cache[key] = baked
            screen.blit(baked, vp.topleft)
        else:
            pygame.draw.rect(screen, (28, 68, 128), vp)
            if alpha_dim > 0:
                self._blit_alpha_rect(screen, vp, (18, 42, 92, alpha_dim))
        self._draw_water_bubbles(screen, vp, tick_ms if tick_ms > 0 else pygame.time.get_ticks())

    def _draw_water_scene_backdrop(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        title_assets: Optional[Dict[str, object]] = None,
        alpha_dim: int = 20,
        tick_ms: int = 0,
    ) -> None:
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=alpha_dim, tick_ms=tick_ms)
        assets = title_assets or {}
        logo_src = assets.get("logo_small") or assets.get("logo")
        if isinstance(logo_src, pygame.Surface):
            lw = int(vp.w * 0.40)
            lh = max(1, int(lw * logo_src.get_height() / logo_src.get_width()))
            logo_s = pygame.transform.smoothscale(logo_src, (lw, lh))
            logo_s.set_alpha(200)
            screen.blit(logo_s, (vp.right - lw - int(vp.w * 0.05), vp.bottom - lh - int(vp.h * 0.035)))

    def _draw_ps2_button(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        hovered: bool,
        font: pygame.font.Font,
        label: str,
        right_text: Optional[str] = None,
        arrow: bool = False,
    ) -> None:
        # Crisp drop shadow + translucent glass fill matching PS2 Missing Blue UI
        shadow = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        shadow.fill((8, 14, 30, 140))
        screen.blit(shadow, (rect.x + 2, rect.y + 2))

        panel = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        if hovered:
            panel.fill((154, 34, 44, 232))
            pygame.draw.rect(panel, (220, 120, 130, 70), (0, 0, rect.w, max(4, rect.h // 3)))
            border_col = (235, 245, 255, 245)
        else:
            panel.fill((48, 114, 192, 205))
            pygame.draw.rect(panel, (150, 215, 255, 65), (0, 0, rect.w, max(4, rect.h // 3)))
            border_col = (180, 228, 255, 220)
        pygame.draw.rect(panel, border_col, panel.get_rect(), width=1)
        screen.blit(panel, rect.topleft)

        ts = render_outlined_text(font, label, color=(255, 255, 255), outline_color=(14, 24, 52), outline_px=1)
        screen.blit(ts, (rect.x + 10, rect.centery - ts.get_height() // 2))
        if right_text:
            vs = render_outlined_text(font, right_text, color=(220, 242, 255), outline_color=(14, 24, 52), outline_px=1)
            rx = rect.right - vs.get_width() - (22 if arrow else 10)
            screen.blit(vs, (rx, rect.centery - vs.get_height() // 2))
        if arrow:
            ax = rect.right - 12
            ay = rect.centery
            pts = [(ax - 4, ay - 4), (ax + 3, ay), (ax - 4, ay + 4)]
            pygame.draw.polygon(screen, (240, 250, 255), pts)

    def _draw_ps2_help_box(self, screen: pygame.Surface, rect: pygame.Rect, font: pygame.font.Font, text: str) -> None:
        # Solid periwinkle-lavender help box with hard black drop shadow and no dark outer border
        pygame.draw.rect(screen, (8, 10, 22), rect.move(4, 4))
        pygame.draw.rect(screen, (130, 138, 248), rect)
        use_ps2 = self._is_ps2_font_active() and self.ps2_font is not None
        ps2_px = max(13, int(round(font.get_height() * 0.96)))
        if use_ps2 and self.ps2_font is not None:
            max_chars = max(10, int((rect.w - 20) / max(1.0, ps2_px * 0.95)))
            hl = self.ps2_font.wrap_lines(text, max_chars=max_chars)
            line_step = max(ps2_px + 4, int(ps2_px * 1.28))
        else:
            hl = wrap_japanese_lines(text, font, rect.w - 20)
            line_step = int(font.get_height() * 1.32)
        hy = rect.y + 12
        for line in hl:
            ts = self.render_ui_text(
                line,
                ps2_px,
                color=(255, 255, 255),
                fallback_font=font,
                outline_color=(12, 16, 36),
                outline_px=1,
            )
            screen.blit(ts, (rect.x + 10, hy))
            hy += line_step

    def _draw_inline_action_btn(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        active: bool,
        font: pygame.font.Font,
        label: str,
    ) -> None:
        bg_col = (242, 248, 255, 235) if active else (72, 92, 198, 200)
        border_col = (255, 255, 255) if active else (188, 206, 255)
        txt_col = (22, 34, 88) if active else (255, 255, 255)
        panel = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        panel.fill(bg_col)
        screen.blit(panel, rect.topleft)
        pygame.draw.rect(screen, border_col, rect, width=1)
        if active:
            ts = font.render(label, True, txt_col)
        else:
            ts = render_outlined_text(font, label, color=txt_col, outline_color=(14, 22, 58), outline_px=1)
        screen.blit(ts, (rect.centerx - ts.get_width() // 2, rect.centery - ts.get_height() // 2))

    def draw_sysdata_prompt(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        mouse_pos: Tuple[int, int],
        elapsed_s: float,
        title_assets: Optional[Dict[str, object]] = None,
        tick_ms: int = 0,
    ) -> List[pygame.Rect]:
        """Render the OG System Data confirmation prompt after NewGame."""
        self._draw_water_scene_backdrop(screen, vp, bg_surf, title_assets=title_assets, alpha_dim=18, tick_ms=tick_ms)
        hf = self.get_font(max(14, int(vp.h * 0.036)))
        bf = self.get_font(max(14, int(vp.h * 0.034)), bold=True)

        help_rect = pygame.Rect(vp.x + int(vp.w * 0.07), vp.y + int(vp.h * 0.71), int(vp.w * 0.86), int(vp.h * 0.25))
        self._draw_ps2_help_box(
            screen,
            help_rect,
            hf,
            "システムデータを利用してもよろしいですか？\n（シナリオ達成率などが継続されます。）",
        )

        btn_w = int(vp.w * 0.16)
        btn_h = int(vp.h * 0.062)
        btn_y = help_rect.bottom - btn_h - int(vp.h * 0.018)
        yes_rect = pygame.Rect(help_rect.x + int(help_rect.w * 0.20), btn_y, btn_w, btn_h)
        no_rect = pygame.Rect(help_rect.x + int(help_rect.w * 0.60), btn_y, btn_w, btn_h)
        self._draw_inline_action_btn(screen, yes_rect, self.sysdata_cursor == 0 or yes_rect.collidepoint(mouse_pos), bf, "はい")
        self._draw_inline_action_btn(screen, no_rect, self.sysdata_cursor == 1 or no_rect.collidepoint(mouse_pos), bf, "いいえ")

        if elapsed_s < 0.35:
            flash = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            flash.fill((255, 255, 255, int((1.0 - elapsed_s / 0.35) * 185)))
            screen.blit(flash, vp.topleft)
        return [yes_rect, no_rect]

    def draw_name_entry(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        surname: str,
        given_name: str,
        active_field: int,
        mouse_pos: Tuple[int, int],
        title_assets: Optional[Dict[str, object]] = None,
        tick_ms: int = 0,
    ) -> Tuple[List[pygame.Rect], pygame.Rect, pygame.Rect]:
        """Render the OG protagonist name-entry layout directly above the periwinkle prompt."""
        t_now = tick_ms if tick_ms > 0 else pygame.time.get_ticks()
        self._draw_water_scene_backdrop(screen, vp, bg_surf, title_assets=title_assets, alpha_dim=18, tick_ms=t_now)
        f = self.get_font(max(18, int(vp.h * 0.044)), bold=True)
        hf = self.get_font(max(14, int(vp.h * 0.034)))
        bf = self.get_font(max(13, int(vp.h * 0.032)), bold=True)

        box_w = int(vp.w * 0.165)
        box_h = int(vp.h * 0.082)
        box_y = vp.y + int(vp.h * 0.61)
        r_sur = pygame.Rect(vp.x + int(vp.w * 0.30), box_y, box_w, box_h)
        r_giv = pygame.Rect(vp.x + int(vp.w * 0.52), box_y, box_w, box_h)
        caret = "|" if (self.name_editing and (t_now // 450) % 2 == 0) else ""

        for idx, (rect, val) in enumerate(((r_sur, surname), (r_giv, given_name))):
            is_active = (self.name_editing and active_field == idx) or rect.collidepoint(mouse_pos)
            panel = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            panel.fill((146, 198, 242, 232) if is_active else (122, 174, 224, 215))
            screen.blit(panel, rect.topleft)
            pygame.draw.rect(screen, (255, 255, 255) if is_active else (188, 224, 252), rect, width=2 if is_active else 1)
            disp = (val or " ") + (caret if active_field == idx else "")
            ts = render_outlined_text(f, disp, color=(255, 255, 255), outline_color=(16, 28, 62), outline_px=1)
            screen.blit(ts, (rect.centerx - ts.get_width() // 2, rect.centery - ts.get_height() // 2))

        help_rect = pygame.Rect(vp.x + int(vp.w * 0.07), vp.y + int(vp.h * 0.71), int(vp.w * 0.86), int(vp.h * 0.25))
        prompt_text = (
            "名前を入力してください（最大6文字・Tabで姓/名切替）。\nEnterで開始 / Esc・右クリックで戻る"
            if self.name_editing
            else "主人公の名前を変更しますか？\n名前欄をクリックして入力、または「このまま始める」で開始します。"
        )
        self._draw_ps2_help_box(screen, help_rect, hf, prompt_text)

        btn_w = int(vp.w * 0.21)
        btn_h = int(vp.h * 0.056)
        btn_y = help_rect.bottom - btn_h - int(vp.h * 0.015)
        change_rect = pygame.Rect(help_rect.x + int(help_rect.w * 0.16), btn_y, btn_w, btn_h)
        start_rect = pygame.Rect(help_rect.x + int(help_rect.w * 0.56), btn_y, btn_w, btn_h)
        self._draw_inline_action_btn(screen, change_rect, change_rect.collidepoint(mouse_pos) or self.name_editing, bf, "名前を変更")
        self._draw_inline_action_btn(screen, start_rect, start_rect.collidepoint(mouse_pos) or not self.name_editing, bf, "このまま始める")
        return [r_sur, r_giv], change_rect, start_rect

    def draw_tonkin_splash(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        splash_surf: Optional[pygame.Surface],
        elapsed_s: float,
    ) -> None:
        """Render the pre-opening Tonkinhouse logo splash (~3.8s fade-in, hold, fade-out)."""
        screen.fill((0, 0, 0))
        if elapsed_s < 0.55:
            alpha = int(255 * max(0.0, min(1.0, elapsed_s / 0.55)))
        elif elapsed_s < 3.15:
            alpha = 255
        else:
            alpha = int(255 * max(0.0, min(1.0, (3.80 - elapsed_s) / 0.65)))

        if isinstance(splash_surf, pygame.Surface):
            scaled = pygame.transform.smoothscale(splash_surf, (vp.w, vp.h))
            scaled.set_alpha(alpha)
            screen.blit(scaled, vp.topleft)
        else:
            bg = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            bg.fill((255, 255, 255, alpha))
            screen.blit(bg, vp.topleft)
            tf = self.get_font(max(28, int(vp.h * 0.085)), bold=True)
            ts = tf.render("tonkinhouse", True, (68, 155, 225))
            ts.set_alpha(alpha)
            screen.blit(ts, (vp.centerx - ts.get_width() // 2, vp.centery - ts.get_height() // 2))

    def draw_title_intro(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        title_assets: Dict[str, object],
        elapsed_s: float,
    ) -> None:
        """Render the PS2 sky-to-school pan -> caustic flash intro sequence (~5.2s)."""
        screen.fill((0, 0, 0))
        intro0 = title_assets.get("intro_0")
        intro1 = title_assets.get("intro_1")
        intro2 = title_assets.get("intro_2")
        intro3 = title_assets.get("intro_3")

        if elapsed_s < 2.8 and isinstance(intro0, pygame.Surface):
            # Pan 640x896 vertically from top (sky) to bottom (school gate)
            t = min(1.0, elapsed_s / 2.6)
            ease = 1.0 - (1.0 - t) ** 2
            src_y = int(ease * 448)
            crop = intro0.subsurface(pygame.Rect(0, src_y, 640, 448))
            screen.blit(pygame.transform.smoothscale(crop, (vp.w, vp.h)), vp.topleft)
            if elapsed_s < 0.6:
                fade = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
                fade.fill((0, 0, 0, int((1.0 - elapsed_s / 0.6) * 255)))
                screen.blit(fade, vp.topleft)
        elif elapsed_s < 3.6 and isinstance(intro1, pygame.Surface):
            screen.blit(pygame.transform.smoothscale(intro1, (vp.w, vp.h)), vp.topleft)
            if elapsed_s > 3.1 and isinstance(intro2, pygame.Surface):
                a = int(((elapsed_s - 3.1) / 0.5) * 255)
                s2 = pygame.transform.smoothscale(intro2, (vp.w, vp.h))
                s2.set_alpha(a)
                screen.blit(s2, vp.topleft)
        elif elapsed_s < 4.5 and isinstance(intro2, pygame.Surface):
            screen.blit(pygame.transform.smoothscale(intro2, (vp.w, vp.h)), vp.topleft)
            if elapsed_s > 3.9 and isinstance(intro3, pygame.Surface):
                a = int(((elapsed_s - 3.9) / 0.6) * 255)
                s3 = pygame.transform.smoothscale(intro3, (vp.w, vp.h))
                s3.set_alpha(a)
                screen.blit(s3, vp.topleft)
        elif isinstance(intro3, pygame.Surface):
            screen.blit(pygame.transform.smoothscale(intro3, (vp.w, vp.h)), vp.topleft)
            logo = title_assets.get("logo_large")
            if isinstance(logo, pygame.Surface):
                a = int(min(1.0, max(0.0, (elapsed_s - 4.5) / 0.6)) * 255)
                lw = int(vp.w * 0.78)
                lh = max(1, int(lw * logo.get_height() / logo.get_width()))
                ls = pygame.transform.smoothscale(logo, (lw, lh))
                ls.set_alpha(a)
                screen.blit(ls, (vp.x + (vp.w - lw) // 2, vp.y + int(vp.h * 0.25)))

    def draw_title_splash(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        title_assets: Dict[str, object],
        tick_ms: int,
    ) -> None:
        """Render the PS2 'PRESS START BUTTON' splash screen."""
        screen.fill((0, 0, 0))
        intro3 = title_assets.get("intro_3")
        if isinstance(intro3, pygame.Surface):
            screen.blit(pygame.transform.smoothscale(intro3, (vp.w, vp.h)), vp.topleft)
        else:
            pygame.draw.rect(screen, (60, 150, 230), vp)
        self._draw_water_bubbles(screen, vp, tick_ms if tick_ms > 0 else pygame.time.get_ticks())

    def _draw_water_scene_backdrop(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        title_assets: Optional[Dict[str, object]] = None,
        alpha_dim: int = 20,
        tick_ms: int = 0,
    ) -> None:
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=alpha_dim, tick_ms=tick_ms)
        assets = title_assets or {}
        logo_src = assets.get("logo_small") or assets.get("logo")
        if isinstance(logo_src, pygame.Surface):
            lw = int(vp.w * 0.40)
            lh = max(1, int(lw * logo_src.get_height() / logo_src.get_width()))
            logo_s = pygame.transform.smoothscale(logo_src, (lw, lh))
            logo_s.set_alpha(200)
            screen.blit(logo_s, (vp.right - lw - int(vp.w * 0.05), vp.bottom - lh - int(vp.h * 0.035)))

        logo = title_assets.get("logo_large")
        if isinstance(logo, pygame.Surface):
            lw = int(vp.w * 0.78)
            lh = max(1, int(lw * logo.get_height() / logo.get_width()))
            screen.blit(pygame.transform.smoothscale(logo, (lw, lh)), (vp.x + (vp.w - lw) // 2, vp.y + int(vp.h * 0.25)))

        press = title_assets.get("press_start")
        if isinstance(press, pygame.Surface):
            alpha = int((0.45 + 0.55 * abs(math.sin(tick_ms / 450.0))) * 255)
            pw = int(vp.w * 0.40)
            ph = max(1, int(pw * press.get_height() / press.get_width()))
            ps = pygame.transform.smoothscale(press, (pw, ph))
            ps.set_alpha(alpha)
            screen.blit(ps, (vp.x + (vp.w - pw) // 2, vp.y + int(vp.h * 0.67)))

        copy_s = title_assets.get("copyright")
        if isinstance(copy_s, pygame.Surface):
            cw = int(vp.w * 0.34)
            ch = max(1, int(cw * copy_s.get_height() / copy_s.get_width()))
            screen.blit(pygame.transform.smoothscale(copy_s, (cw, ch)), (vp.x + int(vp.w * 0.12), vp.y + int(vp.h * 0.81)))

        ill_s = title_assets.get("illustration")
        if isinstance(ill_s, pygame.Surface):
            iw = int(vp.w * 0.34)
            ih = max(1, int(iw * ill_s.get_height() / ill_s.get_width()))
            screen.blit(pygame.transform.smoothscale(ill_s, (iw, ih)), (vp.x + int(vp.w * 0.54), vp.y + int(vp.h * 0.80)))

    def spawn_title_ripple(
        self,
        norm_x: Optional[float] = None,
        norm_y: Optional[float] = None,
        strength: float = 11.0,
        radius: float = 2.0,
    ) -> None:
        """Drop a circular impulse into the 2D title water heightfield without clearing active ripples."""
        rw, rh = self._rip_w, self._rip_h
        if norm_x is None:
            norm_x = random.uniform(0.22, 0.82)
        if norm_y is None:
            norm_y = random.uniform(0.28, 0.82)
        cx = int(round(max(0.08, min(0.92, norm_x)) * (rw - 1)))
        cy = int(round(max(0.08, min(0.92, norm_y)) * (rh - 1)))
        r_i = int(math.ceil(radius * 2.2))
        y0, y1 = max(1, cy - r_i), min(rh - 1, cy + r_i + 1)
        x0, x1 = max(1, cx - r_i), min(rw - 1, cx + r_i + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        self._rip_cur[y0:y1, x0:x1] += strength * np.exp(-d2 / (2.0 * radius * radius))

    def update_title_water(self, dt: float) -> None:
        """Step the 2D PS2 title pool wave simulation at fixed 30 Hz and spawn gentle ambient droplets."""
        self._rip_drop_timer -= dt
        if self._rip_drop_timer <= 0.0:
            self.spawn_title_ripple(strength=random.uniform(7.5, 11.5), radius=random.uniform(1.7, 2.3))
            self._rip_drop_timer = random.uniform(1.15, 2.30)

        self._rip_accum += min(dt, 0.1)
        step = 1.0 / 30.0
        steps = 0
        while self._rip_accum >= step and steps < 3:
            self._rip_accum -= step
            steps += 1
            cur = self._rip_cur
            prev = self._rip_prev
            nxt = np.zeros_like(cur)
            nxt[1:-1, 1:-1] = (
                cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]
            ) * 0.5 - prev[1:-1, 1:-1]
            nxt *= 0.954
            self._rip_prev = cur
            self._rip_cur = nxt

    def _render_title_water_ripple(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        title_bg: pygame.Surface,
        logo_src: Optional[pygame.Surface],
    ) -> None:
        """Render full-res 640x448 OG title water BG + crisp submerged logo, warping only active ripple regions."""
        fw, fh = 640, 448
        rw, rh = self._rip_w, self._rip_h  # 160x112 (exact 1/4 scale of 640x448)
        key = id(title_bg) ^ (id(logo_src) if logo_src is not None else 0)
        if self._title_rip_base is None or self._title_rip_base[0] != key:
            base_s = pygame.transform.smoothscale(title_bg, (fw, fh)).convert()
            if isinstance(logo_src, pygame.Surface):
                lw = int(fw * 0.39)
                lh = max(1, int(lw * logo_src.get_height() / max(1, logo_src.get_width())))
                ls = pygame.transform.smoothscale(logo_src, (lw, lh)).convert_alpha()
                ls.fill((192, 206, 238, 195), special_flags=pygame.BLEND_RGBA_MULT)
                base_s.blit(ls, (fw - lw - int(fw * 0.042), fh - lh - int(fh * 0.045)))
            arr = pygame.surfarray.array3d(base_s).transpose(1, 0, 2).copy()  # (448, 640, 3)
            self._title_rip_base = (key, arr, base_s)

        base_arr = self._title_rip_base[1]
        base_surf = self._title_rip_base[2]
        # Always draw full-res smoothscaled calm base first (zero pixelation on logo & caustics)
        screen.blit(self._get_scaled(base_surf, (vp.w, vp.h)), vp.topleft)

        cur = self._rip_cur
        active = np.abs(cur) > 0.08
        if not active.any():
            return
        ys = np.flatnonzero(active.any(axis=1))
        xs = np.flatnonzero(active.any(axis=0))
        ry0 = max(1, int(ys[0]) - 2)
        ry1 = min(rh - 1, int(ys[-1]) + 3)
        rx0 = max(1, int(xs[0]) - 2)
        rx1 = min(rw - 1, int(xs[-1]) + 3)
        if ry1 <= ry0 or rx1 <= rx0:
            return

        gx_s = cur[ry0:ry1, rx0 + 1 : rx1 + 1] - cur[ry0:ry1, rx0 - 1 : rx1 - 1]
        gy_s = cur[ry0 + 1 : ry1 + 1, rx0:rx1] - cur[ry0 - 1 : ry1 - 1, rx0:rx1]
        gx = np.repeat(np.repeat(gx_s, 4, axis=0), 4, axis=1)
        gy = np.repeat(np.repeat(gy_s, 4, axis=0), 4, axis=1)

        fy0, fy1 = ry0 * 4, ry1 * 4
        fx0, fx1 = rx0 * 4, rx1 * 4
        yy, xx = np.mgrid[fy0:fy1, fx0:fx1]
        sx_f = np.clip(xx + (gx * 2.2).astype(np.int32), 0, fw - 1)
        sy_f = np.clip(yy + (gy * 2.2).astype(np.int32), 0, fh - 1)
        out = base_arr[sy_f, sx_f].astype(np.int16)
        shade = np.clip((gx + gy) * 2.4, -18.0, 18.0)[:, :, None].astype(np.int16)
        out = np.clip(out + shade, 0, 255).astype(np.uint8)

        ph, pw = fy1 - fy0, fx1 - fx0
        patch = pygame.image.frombuffer(out.tobytes(), (pw, ph), "RGB")
        dst_x = vp.x + int(round(fx0 * vp.w / float(fw)))
        dst_y = vp.y + int(round(fy0 * vp.h / float(fh)))
        dst_w = max(1, int(round(fx1 * vp.w / float(fw))) - int(round(fx0 * vp.w / float(fw))))
        dst_h = max(1, int(round(fy1 * vp.h / float(fh))) - int(round(fy0 * vp.h / float(fh))))
        screen.blit(pygame.transform.scale(patch, (dst_w, dst_h)), (dst_x, dst_y))

    def draw_title(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        title_bg: Optional[pygame.Surface],
        items: List[str],
        mouse_pos: Tuple[int, int],
        tick_ms: int,
        title_assets: Optional[Dict[str, object]] = None,
    ) -> List[pygame.Rect]:
        """Render the Missing Blue main menu using the OG 2D heightfield water pool, submerged logo, sprites, and cursor bar."""
        screen.fill((0, 0, 0))
        assets = title_assets or {}
        sprite_keys = ["item_newgame", "item_loadgame", "item_config", "item_bonus"]
        logo_src = assets.get("logo_small") or assets.get("logo")

        if title_bg is not None:
            self._render_title_water_ripple(
                screen,
                vp,
                title_bg,
                logo_src if isinstance(logo_src, pygame.Surface) else None,
            )
        else:
            pygame.draw.rect(screen, (28, 52, 98), vp)

        btn_w = int(vp.w * 0.44)
        btn_h = int(vp.h * 0.11)
        start_x = vp.x + int(vp.w * 0.042)
        start_y = vp.y + int(vp.h * 0.032)
        gap = int(vp.h * 0.010)

        rects: List[pygame.Rect] = []
        cursor_bar = assets.get("cursor_bar")
        item_font = self.get_font(max(20, int(vp.h * 0.056)), bold=True)

        for i, label in enumerate(items):
            r = pygame.Rect(start_x, start_y + i * (btn_h + gap), btn_w, btn_h)
            rects.append(r)
            hov = i == self.title_cursor

            if hov:
                if isinstance(cursor_bar, pygame.Surface):
                    cw = int(vp.w * 0.38)
                    ch = max(1, int(cw * cursor_bar.get_height() / max(1, cursor_bar.get_width())))
                    screen.blit(self._get_scaled(cursor_bar, (cw, ch)), (r.x, r.centery - ch // 2))
                else:
                    self._blit_alpha_rect(screen, r, (225, 244, 255, 165))

            sp_key = sprite_keys[i] if i < len(sprite_keys) else None
            sp_surf = assets.get(sp_key) if sp_key else None
            tx = r.x + int(vp.w * 0.102)
            if isinstance(sp_surf, pygame.Surface):
                sh = int(btn_h * 0.86)
                sw = max(1, int(sh * sp_surf.get_width() / max(1, sp_surf.get_height())))
                screen.blit(self._get_scaled(sp_surf, (sw, sh)), (tx, r.centery - sh // 2))
            else:
                txt_surf = render_outlined_text(
                    item_font, label,
                    color=(255, 255, 255) if hov else (238, 247, 255),
                    outline_color=(24, 88, 165), outline_px=2,
                )
                screen.blit(txt_surf, (tx, r.centery - txt_surf.get_height() // 2))

        return rects

    @staticmethod
    def _chamfer_poly(x0: int, y0: int, x1: int, y1: int, ch: int) -> List[Tuple[int, int]]:
        """Return the 8-point chamfered octagon vertices (45-degree cut corners)."""
        c = max(2, min(ch, (x1 - x0) // 3, (y1 - y0) // 3))
        return [
            (x0 + c, y0), (x1 - c, y0),
            (x1, y0 + c), (x1, y1 - c),
            (x1 - c, y1), (x0 + c, y1),
            (x0, y1 - c), (x0, y0 + c),
        ]

    def _get_gradient_chamfer_surf(self, w: int, h: int, ch: int) -> pygame.Surface:
        """Build a borderless 8-point chamfered smoky-grey panel with PS2 non-uniform vertical/edge gradient."""
        key = (w, h, ch)
        if key in self._grad_box_cache:
            return self._grad_box_cache[key]
        if len(self._grad_box_cache) > 12:
            self._grad_box_cache.clear()
        # Build smooth gradient at compact internal resolution (<=320x128) then smoothscale once
        gw = min(w, 320)
        gh = min(h, 128)
        gch = max(4, int(round(ch * (gh / float(max(1, h))))))
        yy = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
        # PS2 box: cloudy smoky-grey interior (~RGB 58, alpha 146) with darker charcoal perimeter/edges (~RGB 24, alpha 182)
        edge = np.clip(np.maximum(np.abs(xx) ** 4.0, np.abs(yy) ** 3.2), 0.0, 1.0)
        alpha = np.clip(144.0 + 40.0 * edge, 0, 255).astype(np.uint8)
        rgb_v = np.clip(60.0 - 34.0 * edge, 0, 255).astype(np.uint8)
        arr = np.zeros((gh, gw, 4), dtype=np.uint8)
        arr[:, :, 0] = rgb_v
        arr[:, :, 1] = rgb_v
        arr[:, :, 2] = np.clip(rgb_v.astype(np.int16) + 2, 0, 255).astype(np.uint8)
        arr[:, :, 3] = alpha
        mask = pygame.Surface((gw, gh), pygame.SRCALPHA)
        pygame.draw.polygon(mask, (255, 255, 255, 255), self._chamfer_poly(2, 2, gw - 2, gh - 2, gch))
        # Soft 1-2px PS2 bilinear edge falloff on outer perimeter
        m_alpha = pygame.surfarray.pixels_alpha(mask).astype(np.float32)
        for _ in range(2):
            p = np.pad(m_alpha, 1, mode="constant")
            m_alpha = (
                p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
            ) / 9.0
        arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.float32) * (m_alpha.T / 255.0), 0, 255).astype(np.uint8)
        grad = pygame.image.frombuffer(arr.tobytes(), (gw, gh), "RGBA").convert_alpha()
        if gw != w or gh != h:
            grad = pygame.transform.smoothscale(grad, (w, h))
        self._grad_box_cache[key] = grad
        return grad

    def _draw_chamfered_box(self, screen: pygame.Surface, rect: pygame.Rect, anim: float) -> None:
        """Draw the PS2 borderless 8-point chamfered box with non-uniform transparency & center-outward reveal."""
        a = max(0.0, min(1.0, anim))
        if a <= 0.01:
            return
        ch = max(10, int(rect.h * 0.085))
        cx = rect.w // 2

        ease = 1.0 - (1.0 - a) ** 2
        if a >= 0.995:
            screen.blit(self._get_gradient_chamfer_surf(rect.w, rect.h, ch), rect.topleft)
        else:
            cur_w = max(ch * 2 + 4, int(rect.w * ease))
            grad = pygame.transform.scale(self._get_gradient_chamfer_surf(rect.w, rect.h, ch), (cur_w, rect.h))
            grad.set_alpha(int(255 * min(1.0, a * 1.35)))
            screen.blit(grad, (rect.x + cx - cur_w // 2, rect.y))
            fade_out = 1.0 - a
            scratch = getattr(self, "_box_anim_scratch", None)
            if scratch is None or scratch.get_size() != (rect.w, rect.h):
                scratch = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                self._box_anim_scratch = scratch
            else:
                scratch.fill((0, 0, 0, 0))
            for frac, color in (
                (min(1.0, ease * 1.18), (44, 46, 52, int(95 * fade_out))),
                (max(0.14, ease * 0.72), (34, 36, 42, int(110 * fade_out))),
                (max(0.08, ease * 0.42), (24, 26, 32, int(95 * fade_out))),
            ):
                if color[3] > 2:
                    lw = max(ch * 2 + 4, int(rect.w * frac))
                    lx0 = cx - lw // 2
                    pts = self._chamfer_poly(lx0, 0, lx0 + lw, rect.h, ch)
                    pygame.draw.polygon(scratch, color, pts)
            screen.blit(scratch, rect.topleft)

    def draw_textbox(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        text: str,
        visible_chars: int,
        waiting_click: bool,
        auto_mode: bool,
        skip_mode: bool,
        tick_ms: int,
        title_assets: Optional[Dict[str, object]] = None,
        nameplate: Optional[pygame.Surface] = None,
        textbox_mode: int = 1,
        ips_ready: bool = False,
        mouse_pos: Tuple[int, int] = (-1, -1),
    ) -> None:
        """Render the PS2 smoky gradient chamfered box, speaker nameplate, regular Gothic text, and book/IPS icon."""
        self.ips_btn_rect = None
        if self.hidden:
            return
        anim = self.textbox_anim
        if not text and anim <= 0.01:
            return

        box_w = int(vp.w * 0.94)
        use_ps2 = self._is_ps2_font_active()
        font_px = max(20, int(round(26.0 * (vp.h / 480.0) * 1.04))) if use_ps2 else max(19, int(vp.h * 0.049))
        font = self.get_font(font_px, bold=False)
        pad_x = max(16, int(box_w * 0.025))
        max_text_w = box_w - pad_x * 2 - 38

        shown = text[:visible_chars]
        if use_ps2 and self.ps2_font is not None:
            all_lines = self.ps2_font.wrap_lines(text, max_chars=21) if text else []
            lines = self.ps2_font.wrap_lines(shown, max_chars=21) if shown else []
        else:
            all_lines = wrap_japanese_lines(text, font, max_text_w) if text else []
            lines = wrap_japanese_lines(shown, font, max_text_w) if shown else []

        # Standard PS2 dialogue box (~28% height); dynamically taller (~43%) for 4-5 line narration blocks
        is_tall = (textbox_mode == 1 and len(all_lines) >= 4) or len(all_lines) >= 4
        box_h = int(vp.h * (0.43 if is_tall else 0.28))
        bx = vp.x + (vp.w - box_w) // 2
        by = vp.bottom - box_h - int(vp.h * 0.020)
        self._draw_chamfered_box(screen, pygame.Rect(bx, by, box_w, box_h), anim)

        if anim < 0.88:
            return

        # Official metallic-silver speaker nameplate sitting flush on top-left edge of dialogue box
        if nameplate is not None:
            nw = max(1, int(round(nameplate.get_width() * (vp.w / 640.0) * 1.12)))
            nh = max(1, int(round(nameplate.get_height() * (vp.h / 480.0))))
            np_s = pygame.transform.smoothscale(nameplate, (nw, nh))
            nx = bx + pad_x + int(vp.w * 0.004)
            ny = by - nh
            screen.blit(np_s, (nx, ny))

        if not text:
            return

        pad_y = max(14, int(box_h * (0.085 if is_tall else 0.125)))
        line_h = int(font_px * (1.34 if use_ps2 else 1.46))
        y = by + pad_y
        last_line_end = (bx + pad_x, y + font_px // 2)

        for line in lines[:5]:
            if use_ps2 and self.ps2_font is not None:
                surf = self.ps2_font.render_line(line, font_px, advance_px=26)
                screen.blit(surf, (bx + pad_x, y))
                last_line_end = (bx + pad_x + surf.get_width() + 10, y + surf.get_height() // 2 - 1)
            else:
                halo = render_outlined_text(font, line, color=(0, 0, 0), outline_color=(0, 0, 0), outline_px=3)
                halo.set_alpha(95)
                screen.blit(halo, (bx + pad_x - 1, y - 1))
                sh = render_outlined_text(font, line, color=(0, 0, 0), outline_color=(0, 0, 0), outline_px=1)
                sh.set_alpha(195)
                screen.blit(sh, (bx + pad_x + 2, y + 2))
                surf = render_outlined_text(font, line, color=(255, 255, 255), outline_color=(0, 0, 0), outline_px=1)
                screen.blit(surf, (bx + pad_x, y))
                last_line_end = (bx + pad_x + surf.get_width() + 10, y + surf.get_height() // 2 - 1)
            y += line_h

        # Status pills (AUTO / HOOK)
        small = self.get_font(max(12, int(vp.h * 0.024)))
        pills = []
        if auto_mode:
            pills.append(("AUTO", (95, 235, 175)))
        if self.settings.texthooker:
            pills.append(("HOOK", (140, 210, 255)))
        px_x = bx + box_w - 16
        for label, col in reversed(pills):
            ts = render_outlined_text(small, label, color=col, outline_px=1)
            px_x -= ts.get_width() + 8
            screen.blit(ts, (px_x, by + 6))

        # Inline 6-frame flipping book icon right after the last character (~1.05x text height)
        if waiting_click and visible_chars >= len(text):
            if ips_ready:
                # Glowing cyan crystal PC IPS prompt badge (no PS2 □ icon)
                pulse = 0.65 + 0.35 * math.sin(tick_ms / 160.0)
                ips_f = self.get_font(max(13, int(vp.h * 0.028)), bold=True)
                lbl = render_outlined_text(ips_f, "[I] IPS 発動", color=(235, 252, 255), outline_color=(8, 42, 74), outline_px=1)
                pw = lbl.get_width() + max(24, int(vp.w * 0.038))
                ph = max(24, int(vp.h * 0.056))
                pr = pygame.Rect(bx + box_w - pw - 14, by + box_h - ph - 10, pw, ph)
                self.ips_btn_rect = pr
                hov = pr.collidepoint(mouse_pos)
                glow_s = pygame.Surface((pr.w + 10, pr.h + 10), pygame.SRCALPHA)
                pygame.draw.rect(
                    glow_s,
                    (70, 225, 255, int((135 if hov else 95) * pulse)),
                    (0, 0, pr.w + 10, pr.h + 10),
                    border_radius=8,
                )
                screen.blit(glow_s, (pr.x - 5, pr.y - 5))
                btn_s = pygame.Surface((pr.w, pr.h), pygame.SRCALPHA)
                pygame.draw.rect(
                    btn_s,
                    (28, 150, 215, 235) if hov else (16, 108, 175, int(195 + 40 * pulse)),
                    (0, 0, pr.w, pr.h),
                    border_radius=6,
                )
                pygame.draw.rect(btn_s, (195, 248, 255, 255), (0, 0, pr.w, pr.h), 2, border_radius=6)
                # Tiny cyan diamond crystal icon on the left of the badge
                dcx = 12
                dcy = pr.h // 2
                pygame.draw.polygon(
                    btn_s,
                    (220, 252, 255, 255),
                    [(dcx, dcy - 6), (dcx + 5, dcy), (dcx, dcy + 6), (dcx - 5, dcy)],
                )
                screen.blit(btn_s, pr.topleft)
                screen.blit(lbl, (pr.x + 22, pr.centery - lbl.get_height() // 2))
            if not auto_mode:
                assets = title_assets or {}
                page_icons = assets.get("page_icons")
                if isinstance(page_icons, list) and page_icons:
                    frame = page_icons[(tick_ms // 140) % len(page_icons)]
                    ih = max(18, int(font_px * 1.05))
                    iw = max(1, int(ih * frame.get_width() / frame.get_height()))
                    ic_s = pygame.transform.smoothscale(frame, (iw, ih))
                    if last_line_end[0] + iw <= bx + box_w - 8:
                        ix = last_line_end[0]
                        iy = last_line_end[1] - ih // 2
                    elif y + ih <= by + box_h - 6:
                        ix = bx + pad_x
                        iy = y + (font_px - ih) // 2
                    else:
                        ix = bx + box_w - iw - 8
                        iy = by + box_h - ih - 6
                    screen.blit(ic_s, (ix, iy))
                else:
                    bob = int(round(math.sin(tick_ms / 180.0) * 2.0))
                    pygame.draw.polygon(
                        screen,
                        (240, 248, 255),
                        [(last_line_end[0], last_line_end[1] - 5 + bob), (last_line_end[0] + 10, last_line_end[1] + bob), (last_line_end[0], last_line_end[1] + 5 + bob)],
                    )

    def draw_skip_indicator(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        tick_ms: int,
        is_force: bool = False,
        read_only: bool = True,
    ) -> None:
        """Render a compact animated fast-forward badge in the top-right corner while skipping."""
        sx = vp.w / 640.0
        sy = vp.h / 448.0
        font = self.get_font(max(11, int(vp.h * 0.024)), bold=True)
        if is_force:
            label = "FORCE SKIP"
            accent = (255, 138, 92)
            bg_col = (44, 16, 14, 198)
        elif read_only:
            label = "SKIP 既読"
            accent = (255, 212, 96)
            bg_col = (14, 24, 48, 198)
        else:
            label = "SKIP ALL"
            accent = (120, 224, 255)
            bg_col = (14, 24, 48, 198)

        lbl_s = render_outlined_text(font, label, color=accent, outline_color=(8, 14, 28), outline_px=1)
        icon_w = max(14, int(16 * sx))
        pad_x = max(7, int(8 * sx))
        gap = max(5, int(6 * sx))
        pill_w = pad_x * 2 + icon_w + gap + lbl_s.get_width()
        pill_h = max(20, int(23 * sy))
        px = vp.right - pill_w - max(10, int(12 * sx))
        py = vp.top + max(8, int(10 * sy))

        pill = pygame.Surface((pill_w, pill_h), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_col, (0, 0, pill_w, pill_h), border_radius=5)
        pygame.draw.rect(pill, (*accent, 210), (0, 0, pill_w, pill_h), 1, border_radius=5)

        # Animated double fast-forward arrows >>
        phase = (tick_ms // 120) % 3
        cy = pill_h // 2
        th = max(4, int(4.5 * sy))
        tw = max(5, int(6 * sx))
        for idx in range(2):
            alpha = 255 if phase != idx else 135
            ox = pad_x + idx * (tw + max(1, int(2 * sx))) + (1 if phase == 2 else 0)
            pts = [(ox, cy - th), (ox + tw, cy), (ox, cy + th)]
            pygame.draw.polygon(pill, (*accent, alpha), pts)

        pill.blit(lbl_s, (pad_x + icon_w + gap, (pill_h - lbl_s.get_height()) // 2))
        screen.blit(pill, (px, py))

    def draw_choices(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        choices: List[Tuple[int, str]],
        mouse_pos: Tuple[int, int],
        selected_idx: int,
    ) -> List[pygame.Rect]:
        """Render choices centered inside the PS2 smoky dialogue box with yellow highlight."""
        box_w = int(vp.w * 0.94)
        box_h = int(vp.h * 0.28)
        bx = vp.x + (vp.w - box_w) // 2
        by = vp.bottom - box_h - int(vp.h * 0.020)
        anim = self.textbox_anim if self.textbox_anim > 0.01 else 1.0
        self._draw_chamfered_box(screen, pygame.Rect(bx, by, box_w, box_h), anim)
        if anim < 0.88 or not choices:
            return []

        use_ps2 = self._is_ps2_font_active() and self.ps2_font is not None
        font_px = max(20, int(round(26.0 * (vp.h / 480.0) * 1.04))) if use_ps2 else max(19, int(vp.h * 0.049))
        font = self.get_font(font_px)
        row_h = int(font_px * (1.34 if use_ps2 else 1.46))
        gap = max(4, int(vp.h * 0.012))
        total_h = len(choices) * row_h + max(0, len(choices) - 1) * gap
        start_y = by + (box_h - total_h) // 2
        pad_x = max(20, int(box_w * 0.04))

        rects: List[pygame.Rect] = []
        for i, (_cid, label) in enumerate(choices):
            ry = start_y + i * (row_h + gap)
            rect = pygame.Rect(bx + pad_x, ry, box_w - pad_x * 2, row_h)
            rects.append(rect)
            selected = i == selected_idx
            if use_ps2 and self.ps2_font is not None:
                ts = self.ps2_font.render_line(label, font_px, advance_px=26)
            else:
                ts = render_outlined_text(
                    font,
                    label,
                    color=(255, 255, 240) if selected else (230, 232, 238),
                    outline_color=(10, 12, 18),
                    outline_px=2,
                )
            tx = bx + (box_w - ts.get_width()) // 2
            ty = ry + (row_h - ts.get_height()) // 2
            if selected:
                hl_pad_x = max(6, int(vp.w * 0.010))
                hl_w = min(rect.w, ts.get_width() + hl_pad_x * 2)
                hl_h = min(row_h, ts.get_height() + 2)
                hl = pygame.Surface((hl_w, hl_h), pygame.SRCALPHA)
                hl.fill((215, 200, 60, 175))
                screen.blit(hl, (tx - hl_pad_x, ty - 1))
            screen.blit(ts, (tx, ty))
        return rects

    def draw_backlog(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        entries: List[BacklogEntry],
        mouse_pos: Tuple[int, int],
    ) -> List[Tuple[pygame.Rect, int]]:
        self._blit_alpha_rect(screen, vp, (10, 18, 42, 232))

        title_f = self.get_font(max(18, int(vp.h * 0.042)), bold=True)
        body_f = self.get_font(max(15, int(vp.h * 0.032)))
        screen.blit(render_outlined_text(title_f, "バックログ  (Esc / 右クリックで戻る)"), (vp.x + 28, vp.y + 18))

        voice_hits: List[Tuple[pygame.Rect, int]] = []
        if not entries:
            return voice_hits
        y = vp.bottom - 28
        start_idx = max(0, len(entries) - 1 - self.backlog_scroll)
        for idx in range(start_idx, -1, -1):
            ent = entries[idx]
            lines = wrap_japanese_lines(ent.text, body_f, vp.w - 135)
            block_h = len(lines) * int(body_f.get_height() * 1.25) + 14
            if y - block_h < vp.y + 62:
                break
            top = y - block_h
            if ent.voice_id is not None:
                vrect = pygame.Rect(vp.x + 28, top + 2, 54, 26)
                hov = vrect.collidepoint(mouse_pos)
                pygame.draw.rect(screen, (140, 40, 52) if hov else (36, 72, 132), vrect, border_radius=4)
                pygame.draw.rect(screen, (160, 215, 255), vrect, width=1, border_radius=4)
                vt = render_outlined_text(self.get_font(13), "▶ 再生", outline_px=1)
                screen.blit(vt, (vrect.centerx - vt.get_width() // 2, vrect.centery - vt.get_height() // 2))
                voice_hits.append((vrect, ent.voice_id))

            ly = top
            for line in lines:
                screen.blit(render_outlined_text(body_f, line, outline_px=1), (vp.x + 96, ly))
                ly += int(body_f.get_height() * 1.25)
            pygame.draw.line(screen, (65, 95, 150), (vp.x + 28, y - 4), (vp.right - 28, y - 4), 1)
            y = top - 6
        return voice_hits

    def draw_menu(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        mouse_pos: Tuple[int, int],
        title_assets: Optional[Dict[str, object]] = None,
        tick_ms: int = 0,
    ) -> List[pygame.Rect]:
        """Render the OG PS2 2x2 pause menu using AQDATA[3] sprites, water ripples, and periwinkle help box."""
        open_t = min(1.0, max(0.0, self.menu_open_t))
        open_p = 1.0 - (1.0 - open_t) ** 3

        self._blit_alpha_rect(screen, vp, (18, 28, 92, int(148 * open_p)))

        assets = title_assets or {}
        sx = vp.w / 640.0
        sy = vp.h / 448.0

        bar_idle = assets.get("pause_bar_idle")
        bar_active = assets.get("pause_bar_active")
        item_keys = [
            ("pause_item_3dmap", "3D MAP"),
            ("pause_item_save", "SAVE"),
            ("pause_item_config", "CONFIG"),
            ("pause_item_load", "LOAD"),
        ]

        bar_w = int(208 * sx)
        bar_h = int(42 * sy)
        grid_pos = [
            (vp.x + int(56 * sx), vp.y + int(80 * sy)),
            (vp.x + int(376 * sx), vp.y + int(80 * sy)),
            (vp.x + int(56 * sx), vp.y + int(150 * sy)),
            (vp.x + int(376 * sx), vp.y + int(150 * sy)),
        ]

        rects: List[pygame.Rect] = []
        fallback_font = self.get_font(max(18, int(vp.h * 0.044)), bold=True)
        for i, (key, fallback_label) in enumerate(item_keys):
            bx, by = grid_pos[i]
            r = pygame.Rect(bx, by, bar_w, bar_h)
            rects.append(r)
            hov = i == self.menu_cursor
            item_alpha = int((255 if hov else 125) * open_p)

            bar_surf = bar_active if hov else bar_idle
            if isinstance(bar_surf, pygame.Surface):
                bw = max(1, int(bar_surf.get_width() * sx))
                bh = max(1, int(bar_surf.get_height() * sy))
                screen.blit(self._get_scaled(bar_surf, (bw, bh), item_alpha), (bx, r.centery - bh // 2))
            else:
                self._draw_ps2_button(screen, r, hov, fallback_font, fallback_label)

            item_surf = assets.get(key)
            if isinstance(item_surf, pygame.Surface):
                iw = max(1, int(item_surf.get_width() * sx))
                ih = max(1, int(item_surf.get_height() * sy))
                screen.blit(self._get_scaled(item_surf, (iw, ih), item_alpha), (bx, r.centery - ih // 2))

            if hov and open_p > 0.25:
                icon_cx = bx + int(42 * sx)
                icon_cy = r.centery
                # Expanding water-ripple ring on selection change + subtle ambient ripple
                rip_dur = 0.65
                if self.menu_ripple_t < rip_dur:
                    p = self.menu_ripple_t / rip_dur
                    for delay in (0.0, 0.18):
                        rp = (p - delay) / (1.0 - delay) if p > delay else -1.0
                        if 0.0 <= rp <= 1.0:
                            rep = 1.0 - (1.0 - rp) ** 2
                            rad = max(2, int((15 + 32 * rep) * sx))
                            ra = int(205 * (1.0 - rp) * open_p)
                            rs = pygame.Surface((rad * 2 + 4, rad * 2 + 4), pygame.SRCALPHA)
                            pygame.draw.circle(rs, (225, 246, 255, ra), (rad + 2, rad + 2), rad, max(1, int(1.6 * sx)))
                            screen.blit(rs, (icon_cx - rad - 2, icon_cy - rad - 2))
                amb_p = ((tick_ms or pygame.time.get_ticks()) % 1800) / 1800.0
                amb_rad = max(2, int((17 + 18 * amb_p) * sx))
                amb_a = int(95 * (1.0 - amb_p) * open_p)
                ars = pygame.Surface((amb_rad * 2 + 4, amb_rad * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(ars, (210, 238, 255, amb_a), (amb_rad + 2, amb_rad + 2), amb_rad, 1)
                screen.blit(ars, (icon_cx - amb_rad - 2, icon_cy - amb_rad - 2))

        # OG periwinkle help box below the 2x2 grid
        box_w = int(592 * sx)
        box_h = int(196 * sy)
        box_x = vp.x + int(24 * sx)
        box_y = vp.y + int(228 * sy) + int((1.0 - open_p) * 10 * sy)

        box_rect = pygame.Rect(box_x, box_y, box_w, box_h)
        self._blit_alpha_rect(screen, box_rect.move(max(2, int(3 * sx)), max(2, int(3 * sy))), (12, 16, 52, int(168 * open_p)))
        self._blit_alpha_rect(screen, box_rect, (104, 110, 224, int(205 * open_p)))
        pygame.draw.rect(screen, (170, 178, 255), box_rect, 1)

        if open_p > 0.2:
            help_f = self.get_font(max(16, int(22 * sy)), bold=False)
            tx = box_x + int(14 * sx)
            ty = box_y + int(10 * sy)
            line_h = int(28 * sy)
            for line in (
                "システムメニューです",
                "クリック・矢印キーで選んで決定します",
                "Esc・右クリックでシステムメニューを抜けます",
            ):
                ls = render_outlined_text(help_f, line, color=(255, 255, 255), outline_color=(12, 14, 30), outline_px=1)
                ls.set_alpha(int(255 * open_p))
                screen.blit(ls, (tx, ty))
                ty += line_h

        # Clean PC utility strip tucked inside bottom-right of help box
        util_f = self.get_font(max(12, int(14 * sy)), bold=True)
        util_labels = ["Backlog", "Title", "Quit"]
        pill_w = int(74 * sx)
        pill_h = int(24 * sy)
        gap = int(8 * sx)
        ux = box_x + box_w - int(14 * sx) - len(util_labels) * pill_w - (len(util_labels) - 1) * gap
        uy = box_y + box_h - int(34 * sy)
        for j, u_lbl in enumerate(util_labels):
            idx = 4 + j
            ur = pygame.Rect(ux + j * (pill_w + gap), uy, pill_w, pill_h)
            rects.append(ur)
            u_hov = idx == self.menu_cursor
            bg_col = (155, 175, 255, int(230 * open_p)) if u_hov else (68, 76, 178, int(185 * open_p))
            bd_col = (235, 245, 255, int(245 * open_p)) if u_hov else (160, 172, 245, int(200 * open_p))
            pill = pygame.Surface((ur.w, ur.h), pygame.SRCALPHA)
            pygame.draw.rect(pill, bg_col, (0, 0, ur.w, ur.h), border_radius=4)
            pygame.draw.rect(pill, bd_col, (0, 0, ur.w, ur.h), 1, border_radius=4)
            screen.blit(pill, ur.topleft)
            ts = render_outlined_text(util_f, u_lbl, color=(255, 255, 255) if u_hov else (225, 232, 255), outline_px=1)
            ts.set_alpha(int(255 * open_p))
            screen.blit(ts, (ur.centerx - ts.get_width() // 2, ur.centery - ts.get_height() // 2))

        return rects

    def draw_flowchart_stub(self, screen: pygame.Surface, vp: pygame.Rect, bg_surf: Optional[pygame.Surface] = None) -> None:
        """Temporary 3D MAP screen until the interactive 3D Flowchart (AQDATA[20]) is implemented."""
        if bg_surf is not None:
            self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=85)
        else:
            dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            dim.fill((10, 22, 54, 220))
            screen.blit(dim, vp.topleft)
        tf = self.get_font(max(18, int(vp.h * 0.042)), bold=True)
        bf = self.get_font(max(13, int(vp.h * 0.028)))
        t = render_outlined_text(tf, "3D MAP (Flowchart)", color=(190, 245, 255), outline_px=2)
        m = render_outlined_text(bf, "Interactive 3D Flowchart (AQDATA[20]) is not yet implemented.", color=(235, 244, 255), outline_px=1)
        h = render_outlined_text(bf, "Esc / 右クリックで戻る", color=(170, 210, 245), outline_px=1)
        screen.blit(t, (vp.centerx - t.get_width() // 2, vp.centery - 46))
        screen.blit(m, (vp.centerx - m.get_width() // 2, vp.centery))
        screen.blit(h, (vp.centerx - h.get_width() // 2, vp.centery + 36))

    def _draw_og_pill(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        active: bool,
        font: pygame.font.Font,
        label: str,
        arrow_outside: bool = True,
    ) -> None:
        """Draw a compact glowing PS2 Config/Menu pill matching the original interface."""
        pill = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        for y in range(rect.h):
            t = y / max(1, rect.h - 1)
            if active:
                r = int(186 + 44 * (1.0 - t))
                g = int(24 + 28 * (1.0 - t))
                b = int(28 + 22 * (1.0 - t))
                a = 240
            else:
                r = int(36 + 34 * t)
                g = int(90 + 48 * t)
                b = int(182 + 44 * t)
                a = 225
            pygame.draw.line(pill, (r, g, b, a), (0, y), (rect.w, y))
        border_col = (240, 250, 255) if active else (180, 228, 255)
        pygame.draw.rect(pill, border_col, (0, 0, rect.w, rect.h), 1)
        if rect.w > 4 and rect.h > 4:
            inner_col = (255, 190, 190, 90) if active else (210, 240, 255, 95)
            pygame.draw.rect(pill, inner_col, (1, 1, rect.w - 2, rect.h - 2), 1)
        screen.blit(pill, rect.topleft)

        ts = render_outlined_text(font, label, color=(255, 255, 255), outline_color=(16, 32, 68), outline_px=1)
        screen.blit(ts, (rect.x + 8, rect.centery - ts.get_height() // 2))

        if arrow_outside:
            ax = rect.right + 5
            ay = rect.centery
            sz = max(4, rect.h // 5)
            pts = [(ax, ay - sz), (ax, ay + sz), (ax + sz + 1, ay)]
            pygame.draw.polygon(screen, (255, 255, 255), pts)

    @staticmethod
    def _script_chapter_tag(script_id: int) -> str:
        if script_id == 0:
            return "Prologue"
        if 1 <= script_id <= 21:
            return f"Day {script_id:02d}"
        return f"Scene {script_id:02d}"

    def draw_save_load(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        title: str,
        slots: List[Optional[SaveState]],
        mouse_pos: Tuple[int, int],
        bg_surf: Optional[pygame.Surface] = None,
        thumb_fn=None,
        title_assets: Optional[Dict[str, object]] = None,
        stats_summary: Optional[Dict[str, object]] = None,
    ) -> List[Tuple[pygame.Rect, int]]:
        """Render the OG PS2 Save/Load UI with top glassy stats bar, full-bleed gold/indigo strips, AQDATA[21] badges, and PC helpers."""
        if bg_surf is not None:
            self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=88)
        else:
            self._blit_alpha_rect(screen, vp, (30, 38, 102, 165))

        sx = vp.w / 640.0
        sy = vp.h / 448.0
        assets = title_assets or {}
        total_slots = max(1, len(slots))
        visible_rows = 5
        self.save_cursor = max(0, min(total_slots - 1, self.save_cursor))
        max_scroll = max(0, total_slots - visible_rows)
        self.save_scroll = max(0, min(max_scroll, self.save_scroll))

        hf = self.get_font(max(14, int(vp.h * 0.034)), bold=True)
        bf = self.get_font(max(13, int(vp.h * 0.030)), bold=True)
        sf = self.get_font(max(11, int(vp.h * 0.024)))
        stat_px = max(13, int(17 * sy))
        meta_px = max(13, int(16 * sy))
        memo_px = max(12, int(14 * sy))
        hint_px = max(12, int(14 * sy))

        # --- Top OG Glassy Ice-Blue Stats Bar ---
        stats = stats_summary or {}
        route_rate = int(stats.get("route_rate", 0))
        clears = int(stats.get("clears", 0))
        cg_rate = int(stats.get("cg_rate", 0))
        play_sec = max(0, int(stats.get("play_seconds", 0)))
        hrs, mins = divmod(play_sec // 60, 60)

        bar_rect = pygame.Rect(vp.x + int(12 * sx), vp.y + int(6 * sy), int(616 * sx), int(54 * sy))
        self._blit_alpha_rect(screen, bar_rect.move(int(3 * sx), int(3 * sy)), (8, 12, 26, 170))
        self._blit_alpha_rect(screen, bar_rect, (142, 184, 222, 196))
        pygame.draw.line(screen, (220, 240, 255), (bar_rect.left, bar_rect.top), (bar_rect.right, bar_rect.top), 1)

        pw_s = int(136 * sx)
        ph_s = int(21 * sy)
        stat_cells = [
            (bar_rect.x + int(10 * sx), bar_rect.y + int(5 * sy), int(290 * sx), "sl_route_rate", "ルート達成率", f"{route_rate}%"),
            (bar_rect.x + int(312 * sx), bar_rect.y + int(5 * sy), int(292 * sx), "sl_clear_cnt", "クリア回数", f"{clears}回"),
            (bar_rect.x + int(10 * sx), bar_rect.y + int(29 * sy), int(290 * sx), "sl_cg_rate", "CG 達成率", f"{cg_rate}%"),
            (bar_rect.x + int(312 * sx), bar_rect.y + int(29 * sy), int(292 * sx), "sl_play_time", "プレイ時間", f"{hrs:03d}h {mins:02d}m"),
        ]
        for cx, cy, cw, spr_key, fb_lbl, val_txt in stat_cells:
            spr = assets.get(spr_key)
            if isinstance(spr, pygame.Surface):
                screen.blit(self._get_scaled(spr, (pw_s, ph_s)), (cx, cy))
            else:
                self._draw_og_config_box(screen, pygame.Rect(cx, cy, pw_s, ph_s), False, assets)
                ls = self.render_ui_text(fb_lbl, memo_px, fallback_font=sf)
                screen.blit(ls, (cx + int(8 * sx), cy + (ph_s - ls.get_height()) // 2))
            vs = self.render_ui_text(val_txt, stat_px, color=(255, 255, 255), fallback_font=hf, advance_px=24)
            screen.blit(vs, (cx + cw - vs.get_width() - int(8 * sx), cy + (ph_s - vs.get_height()) // 2))

        # --- Compact PC Header & Page-Jump Strip ---
        hdr_y = vp.y + int(64 * sy)
        hdr_h = int(20 * sy)
        hdr_x = vp.x + int(16 * sx)
        hdr_spr_key = "cfg_save" if title.lower() == "save" else "cfg_load"
        hdr_spr = assets.get(hdr_spr_key)
        if isinstance(hdr_spr, pygame.Surface):
            hdr_w = max(int(50 * sx), int(round(hdr_spr.get_width() * hdr_h / max(1, hdr_spr.get_height()))))
            h_bg = pygame.Surface((hdr_w, hdr_h), pygame.SRCALPHA)
            h_bg.fill((182, 26, 32, 232), (1, 1, max(1, hdr_w - 2), max(1, hdr_h - 2)))
            h_bg.blit(self._get_scaled(hdr_spr, (hdr_w, hdr_h)), (0, 0))
            screen.blit(h_bg, (hdr_x, hdr_y))
        else:
            hdr_w = int(60 * sx)
            self._draw_og_config_box(screen, pygame.Rect(hdr_x, hdr_y, hdr_w, hdr_h), True, assets)
            ht = self.render_ui_text("Save" if title.lower() == "save" else "Load", memo_px, fallback_font=bf)
            screen.blit(ht, (hdr_x + (hdr_w - ht.get_width()) // 2, hdr_y + (hdr_h - ht.get_height()) // 2))

        self.save_page_rects = []
        page_starts = [0] + list(range(1, total_slots, 10))
        px = hdr_x + hdr_w + int(12 * sx)
        pw = int(28 * sx)
        pgap = int(3 * sx)
        ph = hdr_h
        for p_start in page_starts:
            p_end = 0 if p_start == 0 else min(total_slots - 1, p_start + 9)
            active_pg = p_start <= self.save_cursor <= p_end
            pr = pygame.Rect(px, hdr_y, pw, ph)
            px += pw + pgap
            self.save_page_rects.append((pr, p_start))
            self._blit_alpha_rect(screen, pr, (208, 154, 38, 228) if active_pg else (32, 86, 156, 175))
            pygame.draw.line(
                screen,
                (255, 240, 175) if active_pg else (150, 205, 250),
                (pr.left, pr.top),
                (pr.right - 1, pr.top),
                1,
            )
            plbl = "QS" if p_start == 0 else f"{p_start:02d}"
            ps = self.render_ui_text(plbl, max(11, int(13 * sy)), color=(255, 255, 255) if active_pg else (222, 238, 255), fallback_font=sf)
            screen.blit(ps, (pr.centerx - ps.get_width() // 2, pr.centery - ps.get_height() // 2))

        back_s = self.render_ui_text("Esc/右クリック:戻る", max(11, int(13 * sy)), color=(225, 238, 255), fallback_font=sf)
        screen.blit(back_s, (vp.right - back_s.get_width() - int(14 * sx), hdr_y + (hdr_h - back_s.get_height()) // 2))

        # --- 5 Full-Bleed Edge-to-Edge OG Save Strips ---
        orb_swirl = assets.get("orb_swirl")
        orb_glow = assets.get("orb_glow")
        sl_file_spr = assets.get("sl_file")
        sl_prologue_spr = assets.get("sl_prologue")
        sl_blue_bar_spr = assets.get("sl_blue_bar")
        sl_memo_spr = assets.get("sl_memo")

        rects: List[Tuple[pygame.Rect, int]] = []
        top_y = vp.y + int(88 * sy)
        row_h = int(58 * sy)
        row_gap = int(4 * sy)

        for row_i in range(visible_rows):
            slot_idx = self.save_scroll + row_i
            if slot_idx >= total_slots:
                break
            st = slots[slot_idx]
            ry = top_y + row_i * (row_h + row_gap)
            rect = pygame.Rect(vp.x, ry, vp.w, row_h)
            rects.append((rect, slot_idx))
            hov = slot_idx == self.save_cursor

            if hov:
                self._blit_alpha_rect(screen, rect, (208, 156, 38, 185))
                pygame.draw.line(screen, (255, 224, 130), (rect.left, rect.top), (rect.right, rect.top), 1)
                pygame.draw.line(screen, (220, 190, 105), (rect.left, rect.bottom - 1), (rect.right, rect.bottom - 1), 1)
            elif st is not None:
                self._blit_alpha_rect(screen, rect, (28, 44, 92, 82))
            else:
                self._blit_alpha_rect(screen, rect, (18, 28, 66, 34))

            # Left S-Orb
            orb_cx = vp.x + int(38 * sx)
            orb_cy = rect.centery
            orb_sz = int(48 * sy)
            if hov and isinstance(orb_glow, pygame.Surface):
                gsz = int(54 * sy)
                screen.blit(self._get_scaled(orb_glow, (gsz, gsz)), (orb_cx - gsz // 2, orb_cy - gsz // 2))
            if isinstance(orb_swirl, pygame.Surface):
                screen.blit(self._get_scaled(orb_swirl, (orb_sz, orb_sz), 255 if hov else 140), (orb_cx - orb_sz // 2, orb_cy - orb_sz // 2))

            # Thumbnail on right (populated slots)
            th_h = int(48 * sy)
            th_w = int(th_h * 4 / 3)
            th_rect = pygame.Rect(vp.right - th_w - int(34 * sx), ry + (row_h - th_h) // 2, th_w, th_h)
            thumb = thumb_fn(st) if (st is not None and thumb_fn is not None) else None
            if isinstance(thumb, pygame.Surface):
                self._blit_alpha_rect(screen, th_rect.move(2, 2), (8, 12, 26, 150))
                screen.blit(self._get_scaled(thumb, (th_w, th_h)), th_rect.topleft)
                if hov:
                    pygame.draw.rect(screen, (195, 225, 250), th_rect, 1)

            # Row 1: File sprite + slot# + Chapter bar + Date/Time
            bx = vp.x + int(76 * sx)
            by = ry + int(5 * sy)
            fw_b = int(84 * sx)
            fh_b = int(21 * sy)
            if isinstance(sl_file_spr, pygame.Surface):
                screen.blit(self._get_scaled(sl_file_spr, (fw_b, fh_b), 255 if hov else 190), (bx, by))
            else:
                pygame.draw.rect(screen, (28, 96, 174), (bx, by, fw_b, fh_b))
                fl_s = self.render_ui_text("File", memo_px, fallback_font=sf)
                screen.blit(fl_s, (bx + int(6 * sx), by + (fh_b - fl_s.get_height()) // 2))

            num_lbl = "QS" if slot_idx == 0 else f"{slot_idx:02d}"
            num_s = self.render_ui_text(
                num_lbl,
                meta_px,
                color=(255, 240, 145) if slot_idx == 0 else (255, 255, 255),
                fallback_font=bf,
            )
            screen.blit(num_s, (bx + fw_b - num_s.get_width() - int(6 * sx), by + (fh_b - num_s.get_height()) // 2))

            dx = bx + int(92 * sx)
            avail_right = (th_rect.left if st is not None else vp.right - int(34 * sx)) - int(10 * sx)
            if st is None:
                empty_s = self.render_ui_text("---- NO DATA ----", meta_px, color=(190, 215, 245), fallback_font=bf)
                screen.blit(empty_s, (dx, rect.centery - empty_s.get_height() // 2))
            else:
                cw_b = int(102 * sx)
                if st.script_id == 0 and isinstance(sl_prologue_spr, pygame.Surface):
                    screen.blit(self._get_scaled(sl_prologue_spr, (cw_b, fh_b), 255 if hov else 205), (dx, by))
                else:
                    if isinstance(sl_blue_bar_spr, pygame.Surface):
                        screen.blit(self._get_scaled(sl_blue_bar_spr, (cw_b, fh_b), 255 if hov else 205), (dx, by))
                    else:
                        pygame.draw.rect(screen, (28, 96, 174), (dx, by, cw_b, fh_b))
                    day_txt = f"{st.script_id}日目" if 1 <= st.script_id <= 21 else f"Scene {st.script_id}"
                    ds = self.render_ui_text(day_txt, meta_px, color=(255, 255, 255), fallback_font=bf)
                    screen.blit(ds, (dx + (cw_b - ds.get_width()) // 2, by + (fh_b - ds.get_height()) // 2))

                dt_str = datetime.datetime.fromtimestamp(st.timestamp).strftime("%Y/%m/%d  %H:%M")
                dts = self.render_ui_text(
                    dt_str,
                    meta_px,
                    color=(255, 250, 224) if hov else (218, 238, 255),
                    fallback_font=bf,
                )
                dt_x = dx + cw_b + int(10 * sx)
                if dt_x + dts.get_width() <= avail_right:
                    screen.blit(dts, (dt_x, by + (fh_b - dts.get_height()) // 2))

                # Row 2: Memo pill + dialogue snippet in PS2 bitmap font
                my = ry + int(32 * sy)
                mw_b = int(52 * sx)
                mh_b = int(16 * sy)
                if isinstance(sl_memo_spr, pygame.Surface):
                    screen.blit(self._get_scaled(sl_memo_spr, (mw_b, mh_b), 255 if hov else 205), (bx, my))
                else:
                    pygame.draw.rect(screen, (28, 96, 174), (bx, my, mw_b, mh_b))
                    ms_lbl = self.render_ui_text("Memo", memo_px, fallback_font=sf)
                    screen.blit(ms_lbl, (bx + (mw_b - ms_lbl.get_width()) // 2, my + (mh_b - ms_lbl.get_height()) // 2))

                memo_tx = bx + mw_b + int(8 * sx)
                memo_avail = max(40, avail_right - memo_tx)
                raw_prev = (st.full_text or st.preview_text or "").replace("\n", " ").strip() or "(Scene)"
                prev = raw_prev
                if self._is_ps2_font_active() and self.ps2_font is not None:
                    while prev and self.ps2_font.measure_line_width(prev, memo_px, advance_px=24, proportional_ascii=True) > memo_avail:
                        prev = prev[:-1]
                else:
                    while prev and sf.size(prev)[0] > memo_avail:
                        prev = prev[:-1]
                if len(prev) < len(raw_prev) and prev:
                    prev = prev[:-1] + "…"
                prev_s = self.render_ui_text(prev, memo_px, color=(255, 255, 255), fallback_font=sf)
                screen.blit(prev_s, (memo_tx, my + (mh_b - prev_s.get_height()) // 2))

        # --- Right-Edge OG Scroll Arrows & Slim Track ---
        arr_w = int(20 * sx)
        arr_h = int(20 * sy)
        sb_x = vp.right - int(26 * sx)
        up_r = pygame.Rect(sb_x, top_y, arr_w, arr_h)
        dn_r = pygame.Rect(sb_x, top_y + visible_rows * row_h + (visible_rows - 1) * row_gap - arr_h, arr_w, arr_h)
        self.save_up_rect = up_r
        self.save_down_rect = dn_r
        up_spr = assets.get("sl_arrow_up")
        dn_spr = assets.get("sl_arrow_down")
        if isinstance(up_spr, pygame.Surface):
            screen.blit(self._get_scaled(up_spr, (arr_w, arr_h), 255 if self.save_scroll > 0 else 100), up_r.topleft)
        else:
            pygame.draw.polygon(
                screen,
                (255, 255, 255) if self.save_scroll > 0 else (110, 140, 180),
                [(up_r.centerx, up_r.top + 3), (up_r.left + 2, up_r.bottom - 3), (up_r.right - 2, up_r.bottom - 3)],
            )
        if isinstance(dn_spr, pygame.Surface):
            screen.blit(self._get_scaled(dn_spr, (arr_w, arr_h), 255 if self.save_scroll < max_scroll else 100), dn_r.topleft)
        else:
            pygame.draw.polygon(
                screen,
                (255, 255, 255) if self.save_scroll < max_scroll else (110, 140, 180),
                [(dn_r.centerx, dn_r.bottom - 3), (dn_r.left + 2, dn_r.top + 3), (dn_r.right - 2, dn_r.top + 3)],
            )
        track_y = up_r.bottom + int(6 * sy)
        track_h = max(20, dn_r.top - int(6 * sy) - track_y)
        pygame.draw.rect(screen, (36, 72, 132), (sb_x + arr_w // 2 - 2, track_y, 4, track_h), border_radius=2)
        if max_scroll > 0:
            thumb_h = max(16, int(track_h * visible_rows / total_slots))
            thumb_y = track_y + int((track_h - thumb_h) * (self.save_scroll / max_scroll))
            pygame.draw.rect(screen, (235, 245, 255), (sb_x + arr_w // 2 - 3, thumb_y, 6, thumb_h), border_radius=3)

        # --- Bottom OG Translucent Slate-Blue Help Strip ---
        hint_rect = pygame.Rect(vp.x + int(36 * sx), vp.y + int(402 * sy), int(568 * sx), int(38 * sy))
        self._blit_alpha_rect(screen, hint_rect, (100, 145, 198, 175))

        l1 = self.render_ui_text("方向キー上下・ホイールでファイルを選んでください。", hint_px, color=(255, 255, 255), fallback_font=sf)
        screen.blit(l1, (hint_rect.x + int(12 * sx), hint_rect.y + int(3 * sy)))

        btn_c = assets.get("ps2_btn_circle")
        btn_x = assets.get("ps2_btn_cross")
        ic_sz = max(12, int(15 * sy))
        lx = hint_rect.x + int(12 * sx)
        ly = hint_rect.y + int(20 * sy)
        if isinstance(btn_c, pygame.Surface):
            screen.blit(self._get_scaled(btn_c, (ic_sz, ic_sz)), (lx, ly))
            lx += ic_sz + int(4 * sx)
        s_dec = self.render_ui_text("Click/Enter＝決定   ", hint_px, color=(255, 255, 255), fallback_font=sf)
        screen.blit(s_dec, (lx, ly))
        lx += s_dec.get_width()
        if isinstance(btn_x, pygame.Surface):
            screen.blit(self._get_scaled(btn_x, (ic_sz, ic_sz)), (lx, ly))
            lx += ic_sz + int(4 * sx)
        s_bak = self.render_ui_text(f"Esc/右クリック＝戻る   (Slot {self.save_cursor:02d}/{total_slots - 1})", hint_px, color=(235, 245, 255), fallback_font=sf)
        screen.blit(s_bak, (lx, ly))

        # --- Confirmation modal if active ---
        self.save_confirm_yes_rect = None
        self.save_confirm_no_rect = None
        if self.save_confirm_slot is not None:
            modal_dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            modal_dim.fill((6, 12, 30, 165))
            screen.blit(modal_dim, vp.topleft)

            mw, mh = int(360 * sx), int(128 * sy)
            mrect = pygame.Rect(vp.centerx - mw // 2, vp.centery - mh // 2, mw, mh)
            msg = (
                f"File {self.save_confirm_slot:02d} に上書きセーブしますか？"
                if title.lower() == "save"
                else f"File {self.save_confirm_slot:02d} をロードしますか？"
            )
            if self.save_confirm_slot == 0:
                msg = "QuickSave に上書きしますか？" if title.lower() == "save" else "QuickSave をロードしますか？"
            pygame.draw.rect(screen, (8, 10, 22), mrect.move(4, 4))
            mpanel = pygame.Surface((mrect.w, mrect.h), pygame.SRCALPHA)
            mpanel.fill((96, 126, 208, 232))
            screen.blit(mpanel, mrect.topleft)
            m_txt = self.render_ui_text(msg, max(14, int(17 * sy)), color=(255, 255, 255), fallback_font=bf)
            screen.blit(m_txt, (mrect.centerx - m_txt.get_width() // 2, mrect.y + int(22 * sy)))

            btn_w, btn_h = int(96 * sx), int(28 * sy)
            by_m = mrect.bottom - btn_h - int(16 * sy)
            yes_r = pygame.Rect(mrect.centerx - btn_w - int(14 * sx), by_m, btn_w, btn_h)
            no_r = pygame.Rect(mrect.centerx + int(14 * sx), by_m, btn_w, btn_h)
            self.save_confirm_yes_rect = yes_r
            self.save_confirm_no_rect = no_r
            y_hov = yes_r.collidepoint(mouse_pos) or self.save_confirm_cursor == 0
            n_hov = no_r.collidepoint(mouse_pos) or self.save_confirm_cursor == 1
            self._draw_og_config_box(screen, yes_r, y_hov, assets)
            y_ts = self.render_ui_text("はい", max(13, int(16 * sy)), fallback_font=bf)
            screen.blit(y_ts, (yes_r.centerx - y_ts.get_width() // 2, yes_r.centery - y_ts.get_height() // 2))
            self._draw_og_config_box(screen, no_r, n_hov, assets)
            n_ts = self.render_ui_text("いいえ", max(13, int(16 * sy)), fallback_font=bf)
            screen.blit(n_ts, (no_r.centerx - n_ts.get_width() // 2, no_r.centery - n_ts.get_height() // 2))

        return rects

    def draw_options(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        mouse_pos: Tuple[int, int],
        bg_surf: Optional[pygame.Surface] = None,
        title_assets: Optional[Dict[str, object]] = None,
    ) -> List[pygame.Rect]:
        """PS2 Missing Blue Config tree menu using AQDATA[21] sprites, crimson highlight, cyan bevel frames, and PS2 bitmap font."""
        if bg_surf is not None:
            self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=75)
        else:
            self._blit_alpha_rect(screen, vp, (34, 42, 112, 165))

        assets = title_assets or {}
        open_p = 1.0 - (1.0 - min(1.0, max(0.0, self.opt_open_t))) ** 3
        sx = vp.w / 640.0
        sy = vp.h / 448.0
        vf = self.get_font(max(12, int(vp.h * 0.026)), bold=True)
        hf = self.get_font(max(13, int(vp.h * 0.029)))
        serif_f = self.get_serif_font(max(14, int(19 * sy)), bold=True)
        val_px = max(12, int(15 * sy))

        font_name = self.fonts[self.settings.font_index % len(self.fonts)][0] if self.fonts else "Default"
        rows = [
            ("Message", "瞬間" if self.settings.text_speed_cps == 0 else f"{self.settings.text_speed_cps} 文字/秒", None, "文字の表示速度を設定します\nクリック・←/→で変更、Esc・右クリックで戻る"),
            ("AutoWait", f"{self.settings.auto_delay_ms} ms", None, "オートモード時の待機時間を設定します\nクリック・←/→で変更、Esc・右クリックで戻る"),
            ("FastPace", "ON" if self.settings.fast_pacing else "OFF (原作)", None, "演出やフェードの速度を短縮します\nクリック・←/→で切替"),
            ("SkipMode", "既読のみ" if self.settings.skip_read_only else "全て", None, "自動スキップ(E)の対象を設定します\n既読のみ / 全て (Ctrlは常に強制スキップ)"),
            ("SkipChoice", "選択肢で解除" if self.settings.skip_stop_on_choice else "継続", None, "選択肢で自動スキップを解除するか設定します\nクリック・←/→で切替"),
            ("TextHook", "ON" if self.settings.texthooker else "OFF", None, "台詞をクリップボードへ自動コピーします\nクリック・←/→で切替"),
            ("BGM", f"{int(self.settings.bgm_volume * 100)}%", self.settings.bgm_volume, "BGMの音量を調整します\nクリック・←/→で調整"),
            ("Voice", f"{int(self.settings.voice_volume * 100)}%", self.settings.voice_volume, "ボイスの音量を調整します\nクリック・←/→で調整"),
            ("SE", f"{int(self.settings.sfx_volume * 100)}%", self.settings.sfx_volume, "効果音の音量を調整します\nクリック・←/→で調整"),
            ("Font", font_name, None, "表示する日本語フォントを選択します\nクリック・←/→で変更"),
            ("Screen", "Fullscreen" if self.settings.fullscreen else "Windowed", None, "フルスクリーン表示を切り替えます (F11)\nクリック・←/→で切替"),
        ]

        tree_x = vp.x + int(106 * sx)
        top_y = vp.y + int(18 * sy) + int((1.0 - open_p) * 6 * sy)
        row_h = max(20, int(24 * sy))
        gap = max(4, int(7 * sy))
        line_a = int(245 * open_p)
        pygame.draw.line(screen, (242, 248, 255, line_a), (vp.x, top_y + row_h // 2), (tree_x, top_y + row_h // 2), 2)
        pygame.draw.line(
            screen,
            (242, 248, 255, line_a),
            (tree_x, top_y + row_h // 2),
            (tree_x, top_y + (len(rows) - 1) * (row_h + gap) + row_h // 2),
            2,
        )

        val_btn_w = max(18, int(22 * sx))
        val_btn_gap = max(3, int(4 * sx))
        minus_x = vp.x + int(246 * sx)
        val_x = minus_x + val_btn_w + val_btn_gap
        val_w = int(124 * sx)
        plus_x = val_x + val_w + val_btn_gap
        arr_spr = assets.get("cfg_arrow_r")
        arr_sz = max(9, int(12 * sy))

        self.opt_minus_rects = []
        self.opt_plus_rects = []
        self.opt_bar_rects = {}
        rects: List[pygame.Rect] = []
        for i, (k, v, bar_ratio, _desc) in enumerate(rows):
            ry = top_y + i * (row_h + gap)
            mid_y = ry + row_h // 2
            tick_end = tree_x + int(12 * sx)
            pygame.draw.line(screen, (242, 248, 255, line_a), (tree_x, mid_y), (tick_end, mid_y), 2)
            hov = i == self.opt_cursor

            # Uniform OG cyan-framed serif pills for all 11 rows (consistent font, weight, baseline & glow)
            sh_lbl = serif_f.render(k, True, (18, 42, 86))
            sh_lbl.set_alpha(int(180 * open_p))
            fg_lbl = serif_f.render(k, True, (255, 255, 255))
            if open_p < 0.99:
                fg_lbl.set_alpha(int(255 * open_p))
            lbl_w = max(int(42 * sx), fg_lbl.get_width() + int(16 * sx))
            lbl_rect = pygame.Rect(tick_end, ry, lbl_w, row_h)
            self._draw_og_config_box(screen, lbl_rect, hov, assets, open_p=open_p)
            tx = lbl_rect.x + (lbl_rect.w - fg_lbl.get_width()) // 2
            ty = lbl_rect.centery - fg_lbl.get_height() // 2
            screen.blit(sh_lbl, (tx + 1, ty + 1))
            screen.blit(fg_lbl, (tx, ty))

            # OG right indicator arrow outside every label pill
            ax = lbl_rect.right + int(4 * sx)
            ay = mid_y - arr_sz // 2
            if isinstance(arr_spr, pygame.Surface):
                screen.blit(self._get_scaled(arr_spr, (arr_sz, arr_sz), int((255 if hov else 190) * open_p)), (ax, ay))
            else:
                acol = (255, 255, 255, int((255 if hov else 190) * open_p))
                pygame.draw.polygon(screen, acol, [(ax, mid_y - 4), (ax + 7, mid_y), (ax, mid_y + 4)])

            # OG branch connector from arrow to controls on active row
            if hov:
                conn_x0 = ax + arr_sz + int(3 * sx)
                if conn_x0 < minus_x:
                    pygame.draw.line(screen, (242, 248, 255, line_a), (conn_x0, mid_y), (minus_x, mid_y), 2)

            minus_rect = pygame.Rect(minus_x, ry, val_btn_w, row_h)
            val_rect = pygame.Rect(val_x, ry, val_w, row_h)
            plus_rect = pygame.Rect(plus_x, ry, val_btn_w, row_h)
            self.opt_minus_rects.append(minus_rect)
            self.opt_plus_rects.append(plus_rect)
            if bar_ratio is not None:
                self.opt_bar_rects[i] = val_rect
            hit_rect = pygame.Rect(lbl_rect.x, ry, plus_rect.right - lbl_rect.x, row_h)
            rects.append(hit_rect)

            # Matching OG cyan-beveled "-" button
            m_hov = minus_rect.collidepoint(mouse_pos)
            self._draw_og_config_box(screen, minus_rect, active=m_hov, assets=assets, open_p=open_p, border_active=hov)
            arm = max(3, int(4.5 * sx))
            pygame.draw.line(screen, (245, 250, 255), (minus_rect.centerx - arm, mid_y), (minus_rect.centerx + arm, mid_y), 2)

            # Center value pill (+ 5%-snapped clickable volume bar for BGM/Voice/SE)
            self._draw_og_config_box(
                screen,
                val_rect,
                active=False,
                assets=assets,
                open_p=open_p,
                bar_ratio=bar_ratio,
                border_active=hov,
            )
            val_col = (255, 248, 200) if hov else (238, 246, 255)
            vs = self.render_ui_text(v, val_px, color=val_col, fallback_font=vf)
            if open_p < 0.99:
                vs.set_alpha(int(255 * open_p))
            screen.blit(vs, (val_rect.centerx - vs.get_width() // 2, val_rect.centery - vs.get_height() // 2))

            # Matching OG cyan-beveled "+" button
            p_hov = plus_rect.collidepoint(mouse_pos)
            self._draw_og_config_box(screen, plus_rect, active=p_hov, assets=assets, open_p=open_p, border_active=hov)
            pygame.draw.line(screen, (245, 250, 255), (plus_rect.centerx - arm, mid_y), (plus_rect.centerx + arm, mid_y), 2)
            pygame.draw.line(screen, (245, 250, 255), (plus_rect.centerx, mid_y - arm), (plus_rect.centerx, mid_y + arm), 2)

        # Immediate OG periwinkle help box on lower right (strictly clear of plus_rect.right <= 422*sx)
        help_rect = pygame.Rect(vp.x + int(430 * sx), vp.y + int(282 * sy), int(198 * sx), int(148 * sy))
        desc = rows[self.opt_cursor % len(rows)][3]
        if open_p >= 0.99:
            self._draw_ps2_help_box(screen, help_rect, hf, desc)
        else:
            tmp = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            self._draw_ps2_help_box(tmp, help_rect, hf, desc)
            tmp.set_alpha(int(255 * open_p))
            screen.blit(tmp, (0, 0))
        return rects

    def draw_bonus_hub(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        stats: StatsData,
        total_bgs: int,
        mouse_pos: Tuple[int, int],
        title_assets: Optional[Dict[str, object]] = None,
    ) -> List[pygame.Rect]:
        """OG PS2 Bonus Hub with glassy AQDATA[21] stats bar, Complete badge, animated cyan-bevel serif tree, and periwinkle help box."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=95)
        self._blit_alpha_rect(screen, vp, (18, 24, 72, 72))

        assets = title_assets or {}
        open_p = 1.0 - (1.0 - min(1.0, max(0.0, self.bonus_open_t))) ** 3
        sx = vp.w / 640.0
        sy = vp.h / 448.0
        hf = self.get_font(max(13, int(vp.h * 0.030)))
        sf = self.get_font(max(11, int(vp.h * 0.024)))
        serif_f = self.get_serif_font(max(14, int(19 * sy)), bold=True)
        stat_px = max(13, int(17 * sy))

        # --- Top OG Glassy Ice-Blue Stats Bar (matches Save/Load & OG Bonus) ---
        cp_count = min(98, len(set(stats.seen_blocks)))
        route_pct = min(100, int(round((cp_count / 98.0) * 100))) if cp_count > 0 else min(100, int(round(len(set(stats.seen_scripts)) / 21.0 * 100)))
        cg_pct = min(100, int(round(len(set(stats.seen_cgs)) / 192.0 * 100))) if stats.seen_cgs else min(100, int(round(len(set(stats.seen_bgs)) / max(1, total_bgs) * 100)))
        mins = int(stats.play_seconds // 60)
        hrs, rem_m = mins // 60, mins % 60

        bar_y = vp.y + int(6 * sy) - int((1.0 - open_p) * 14 * sy)
        bar_rect = pygame.Rect(vp.x + int(12 * sx), bar_y, int(616 * sx), int(54 * sy))
        self._blit_alpha_rect(screen, bar_rect.move(int(3 * sx), int(3 * sy)), (8, 12, 26, int(170 * open_p)))
        self._blit_alpha_rect(screen, bar_rect, (142, 184, 222, int(196 * open_p)))
        pygame.draw.line(screen, (220, 240, 255), (bar_rect.left, bar_rect.top), (bar_rect.right, bar_rect.top), 1)

        pw_s = int(136 * sx)
        ph_s = int(21 * sy)
        stat_cells = [
            (bar_rect.x + int(10 * sx), bar_rect.y + int(5 * sy), int(290 * sx), "sl_route_rate", "ルート達成率", f"{route_pct}%"),
            (bar_rect.x + int(312 * sx), bar_rect.y + int(5 * sy), int(292 * sx), "sl_clear_cnt", "クリア回数", f"{stats.clears}回"),
            (bar_rect.x + int(10 * sx), bar_rect.y + int(29 * sy), int(290 * sx), "sl_cg_rate", "CG 達成率", f"{cg_pct}%"),
            (bar_rect.x + int(312 * sx), bar_rect.y + int(29 * sy), int(292 * sx), "sl_play_time", "プレイ時間", f"{hrs:03d}h {rem_m:02d}m"),
        ]
        for cx, cy, cw, spr_key, fb_lbl, val_txt in stat_cells:
            spr = assets.get(spr_key)
            if isinstance(spr, pygame.Surface):
                screen.blit(self._get_scaled(spr, (pw_s, ph_s), int(255 * open_p)), (cx, cy))
            else:
                self._draw_og_config_box(screen, pygame.Rect(cx, cy, pw_s, ph_s), False, assets, open_p=open_p)
                ls = self.render_ui_text(fb_lbl, max(12, int(14 * sy)), fallback_font=sf)
                screen.blit(ls, (cx + int(8 * sx), cy + (ph_s - ls.get_height()) // 2))
            vs = self.render_ui_text(val_txt, stat_px, color=(255, 255, 255), fallback_font=hf, advance_px=24)
            screen.blit(vs, (cx + cw - vs.get_width() - int(8 * sx), cy + (ph_s - vs.get_height()) // 2))

        # --- OG Complete badge + count below stats bar on the right ---
        comp_y = vp.y + int(70 * sy) + int((1.0 - open_p) * 8 * sy)
        comp_spr = assets.get("bonus_complete")
        if isinstance(comp_spr, pygame.Surface):
            cw_c = int(106 * sx)
            ch_c = max(18, int(24 * sy))
            screen.blit(self._get_scaled(comp_spr, (cw_c, ch_c), int(255 * open_p)), (vp.x + int(432 * sx), comp_y))
            cp_s = self.render_ui_text(f"{cp_count}", stat_px, color=(255, 255, 255), fallback_font=hf)
            screen.blit(cp_s, (vp.right - cp_s.get_width() - int(22 * sx), comp_y + (ch_c - cp_s.get_height()) // 2))
        else:
            comp_s = self.render_ui_text(f"Complete  {cp_count}", stat_px, color=(235, 248, 255), fallback_font=hf)
            screen.blit(comp_s, (vp.right - comp_s.get_width() - int(22 * sx), comp_y))

        # --- Left Tree Menu (OG cyan-bevel serif pills + crimson highlight) ---
        items = [
            ("CG.Gallery", True, True, "ゲーム中に見たイベントグラフィックを\nいつでも見ることができます\nClick・Enterで次に進みます"),
            ("3DMap", True, False, "3Dフローチャートを閲覧します\nClick・Enterで次に進みます"),
            ("SE.Test", True, True, "ゲーム中の効果音を聴くことができます\nClick・Enterで次に進みます"),
            ("BGM.Test", stats.clears >= 1 or self.cg_unlock_all, True, "ゲーム中のBGMを聴くことができます\nClick・Enterで次に進みます"),
            ("Voice.Test", stats.clears >= 1 or self.cg_unlock_all, True, "ゲーム中のボイスを聴くことができます\nClick・Enterで次に進みます"),
            ("Movie.Theater", stats.clears >= 1 or self.cg_unlock_all, True, "オープニングやクリア済みエンディングを\n再生します\nClick・Enterで次に進みます"),
        ]
        tree_x = vp.x + int(122 * sx)
        top_y = vp.y + int(134 * sy) + int((1.0 - open_p) * 10 * sy)
        row_h = max(20, int(24 * sy))
        gap = max(5, int(8 * sy))
        line_a = int(245 * open_p)
        pygame.draw.line(screen, (242, 248, 255, line_a), (vp.x, top_y + row_h // 2), (tree_x, top_y + row_h // 2), 2)
        spine_end = top_y + int((len(items) - 1) * (row_h + gap) * open_p) + row_h // 2
        pygame.draw.line(screen, (242, 248, 255, line_a), (tree_x, top_y + row_h // 2), (tree_x, spine_end), 2)

        arr_spr = assets.get("cfg_arrow_r")
        arr_sz = max(9, int(12 * sy))
        rects: List[pygame.Rect] = []
        for i, (lbl, unlocked, has_sub, _desc) in enumerate(items):
            ry = top_y + i * (row_h + gap)
            mid_y = ry + row_h // 2
            tick_end = tree_x + int(12 * sx)
            pygame.draw.line(screen, (242, 248, 255, line_a), (tree_x, mid_y), (tick_end, mid_y), 2)
            disp = lbl if unlocked else "???"
            hov = i == self.bonus_cursor

            sh_lbl = serif_f.render(disp, True, (18, 42, 86))
            sh_lbl.set_alpha(int(180 * open_p))
            fg_lbl = serif_f.render(disp, True, (255, 255, 255) if unlocked else (210, 226, 248))
            if open_p < 0.99:
                fg_lbl.set_alpha(int(255 * open_p))
            bw = max(int(48 * sx), fg_lbl.get_width() + int(18 * sx))
            r = pygame.Rect(tick_end, ry, bw, row_h)
            rects.append(r)

            self._draw_og_config_box(screen, r, active=(hov and unlocked), assets=assets, open_p=open_p, border_active=hov)
            tx = r.x + (r.w - fg_lbl.get_width()) // 2
            ty = r.centery - fg_lbl.get_height() // 2
            screen.blit(sh_lbl, (tx + 1, ty + 1))
            screen.blit(fg_lbl, (tx, ty))

            if unlocked and has_sub:
                ax = r.right + int(4 * sx)
                ay = mid_y - arr_sz // 2
                if isinstance(arr_spr, pygame.Surface):
                    screen.blit(self._get_scaled(arr_spr, (arr_sz, arr_sz), int((255 if hov else 190) * open_p)), (ax, ay))
                else:
                    pygame.draw.polygon(screen, (245, 250, 255), [(ax, mid_y - 4), (ax + 6, mid_y), (ax, mid_y + 4)])

        # --- Immediate OG Periwinkle Help Box on lower right ---
        cur_idx = self.bonus_cursor % len(items)
        _lbl, unlocked, _sub, desc = items[cur_idx]
        msg = desc if unlocked else "本編をクリアすると解放されます\n（または F1 でプレビュー切替）"
        help_rect = pygame.Rect(vp.x + int(206 * sx), vp.y + int(276 * sy), int(414 * sx), int(150 * sy))
        if open_p >= 0.99:
            self._draw_ps2_help_box(screen, help_rect, hf, msg)
        else:
            tmp = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            self._draw_ps2_help_box(tmp, help_rect, hf, msg)
            tmp.set_alpha(int(255 * open_p))
            screen.blit(tmp, (0, 0))
        return rects

    def draw_ending_movie(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        slides: List[pygame.Surface],
        elapsed_s: float,
        total_s: float,
    ) -> None:
        """Render scrolling staff roll + crossfading montage slides from AQDATA[26..38]."""
        screen.fill((0, 0, 0))
        if not slides:
            return
        n = len(slides)
        per_slide = max(4.5, total_s / float(n))
        idx = min(n - 1, int(elapsed_s // per_slide))
        local_t = elapsed_s - idx * per_slide
        frac = max(0.0, min(1.0, local_t / per_slide))

        def _blit_slide(surf: pygame.Surface, slide_frac: float, alpha: int) -> None:
            sw, sh = surf.get_size()
            if sh > sw:  # Tall 640x896 vertical scroll backdrop/staff roll
                max_y = max(1, sh - 448)
                src_y = int(max_y * slide_frac)
                crop = surf.subsurface(pygame.Rect(0, src_y, min(sw, 640), min(448, sh - src_y)))
                scaled = pygame.transform.smoothscale(crop, (vp.w, vp.h))
            elif sw <= 340 and sh <= 240:  # Centered 320x224 vignette card
                cw, ch = int(vp.w * 0.62), int(vp.h * 0.62)
                scaled = pygame.transform.smoothscale(surf, (cw, ch))
                scaled.set_alpha(alpha)
                screen.blit(scaled, (vp.centerx - cw // 2, vp.centery - ch // 2))
                return
            else:
                scaled = pygame.transform.smoothscale(surf, (vp.w, vp.h))
            scaled.set_alpha(alpha)
            screen.blit(scaled, vp.topleft)

        fade_w = 0.85
        if local_t < fade_w:
            a = int(255 * (local_t / fade_w))
            if idx > 0:
                _blit_slide(slides[idx - 1], 1.0, 255 - a)
            _blit_slide(slides[idx], frac, a)
        elif local_t > per_slide - fade_w and idx == n - 1:
            a = int(255 * max(0.0, (per_slide - local_t) / fade_w))
            _blit_slide(slides[idx], frac, a)
        else:
            _blit_slide(slides[idx], frac, 255)

    def draw_cg_gallery(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        cg_entries: List[Tuple[int, bool]],
        thumbs: Dict[int, Optional[pygame.Surface]],
        mouse_pos: Tuple[int, int],
        tab_labels: Optional[List[str]] = None,
    ) -> List[Tuple[pygame.Rect, int, bool]]:
        """Tabbed grid browser for CG.Gallery (12 per page, locked ??? slots + F1 preview)."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=115)
        tf = self.get_font(max(15, int(vp.h * 0.032)), bold=True)
        sf = self.get_font(max(11, int(vp.h * 0.022)), bold=True)
        mode_lbl = "ALL" if self.cg_unlock_all else "UNLOCKED"
        unlocked_cnt = sum(1 for _, u in cg_entries if u)
        screen.blit(
            render_outlined_text(tf, f"CG.Gallery [{mode_lbl}] ({unlocked_cnt}/{len(cg_entries)})  Tab:切替  F1:全解放  Esc:戻る"),
            (vp.x + 20, vp.y + 10),
        )

        # Category tabs strip
        self.cg_tab_rects = []
        top_grid_y = vp.y + 44
        if tab_labels:
            tx = vp.x + 20
            ty = vp.y + 40
            th = max(22, int(vp.h * 0.048))
            for t_idx, t_lbl in enumerate(tab_labels):
                ts = render_outlined_text(sf, t_lbl, color=(255, 255, 255), outline_px=1)
                tw = ts.get_width() + 18
                tr = pygame.Rect(tx, ty, tw, th)
                self.cg_tab_rects.append((tr, t_idx))
                active = t_idx == self.cg_tab
                box = pygame.Surface((tr.w, tr.h), pygame.SRCALPHA)
                box.fill((204, 150, 40, 225) if active else (34, 72, 138, 175))
                pygame.draw.rect(box, (255, 245, 190) if active else (160, 210, 250), (0, 0, tr.w, tr.h), 1)
                screen.blit(box, tr.topleft)
                screen.blit(ts, (tr.centerx - ts.get_width() // 2, tr.centery - ts.get_height() // 2))
                tx += tw + 6
            top_grid_y = ty + th + 10

        if not cg_entries:
            msg = render_outlined_text(tf, "まだ閲覧済みのCGがありません (F1で全解放表示)", color=(220, 240, 255))
            screen.blit(msg, (vp.centerx - msg.get_width() // 2, vp.centery - msg.get_height() // 2))
            return []

        per_page = 12
        self.cg_cursor = max(0, min(len(cg_entries) - 1, self.cg_cursor))
        page = self.cg_cursor // per_page
        page_entries = cg_entries[page * per_page : (page + 1) * per_page]
        cols, rows = 4, 3
        pad_x = 20
        gap = 10
        cell_w = (vp.w - pad_x * 2 - gap * (cols - 1)) // cols
        cell_h = (vp.bottom - top_grid_y - 32 - gap * (rows - 1)) // rows

        hits: List[Tuple[pygame.Rect, int, bool]] = []
        for idx, (bg_id, unlocked) in enumerate(page_entries):
            c, r = idx % cols, idx // cols
            rect = pygame.Rect(vp.x + pad_x + c * (cell_w + gap), top_grid_y + r * (cell_h + gap), cell_w, cell_h)
            hits.append((rect, bg_id, unlocked))
            abs_i = page * per_page + idx
            hov = rect.collidepoint(mouse_pos) or abs_i == self.cg_cursor
            th_surf = thumbs.get(bg_id) if unlocked else None
            if unlocked and th_surf is not None:
                screen.blit(pygame.transform.smoothscale(th_surf, (rect.w, rect.h)), rect.topleft)
            else:
                panel = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                panel.fill((18, 36, 74, 210))
                screen.blit(panel, rect.topleft)
                qs = render_outlined_text(tf, "???", color=(150, 195, 235), outline_px=1)
                screen.blit(qs, (rect.centerx - qs.get_width() // 2, rect.centery - qs.get_height() // 2))
            pygame.draw.rect(screen, (255, 90, 95) if hov else (170, 220, 255), rect, width=3 if hov else 1)
            lbl = render_outlined_text(sf, f"#{bg_id:04d}" if unlocked else "LOCKED", outline_px=1)
            screen.blit(lbl, (rect.x + 5, rect.bottom - lbl.get_height() - 3))
        total_pages = max(1, (len(cg_entries) + per_page - 1) // per_page)
        p_txt = render_outlined_text(sf, f"Page {page + 1} / {total_pages}", outline_px=1)
        screen.blit(p_txt, (vp.right - p_txt.get_width() - 20, vp.bottom - p_txt.get_height() - 8))
        return hits

    def draw_voice_test(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        char_tabs: List[Tuple[int, Optional[pygame.Surface]]],
        items: List[Tuple[int, str]],
        mouse_pos: Tuple[int, int],
    ) -> List[Tuple[pygame.Rect, int]]:
        """Per-character Voice.Test using official AQDATA[23] speaker nameplates as tabs."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=105)
        tf = self.get_font(max(15, int(vp.h * 0.032)), bold=True)
        bf = self.get_font(max(13, int(vp.h * 0.026)), bold=True)
        screen.blit(
            render_outlined_text(tf, "Voice.Test  (Tab/←→:キャラ切替, Enter/Click:再生, Space:停止, Esc:戻る)"),
            (vp.x + 20, vp.y + 10),
        )

        # Two rows of 6 character nameplate tabs at top
        self.voice_tab_rects = []
        tab_top = vp.y + 40
        cols = 6
        gap = 6
        tab_w = (vp.w - 40 - gap * (cols - 1)) // cols
        tab_h = max(24, int(vp.h * 0.056))
        for idx, (spk_id, plate) in enumerate(char_tabs[:12]):
            c, r = idx % cols, idx // cols
            tr = pygame.Rect(vp.x + 20 + c * (tab_w + gap), tab_top + r * (tab_h + 4), tab_w, tab_h)
            self.voice_tab_rects.append((tr, idx))
            active = idx == self.voice_tab
            box = pygame.Surface((tr.w, tr.h), pygame.SRCALPHA)
            box.fill((204, 150, 40, 220) if active else (32, 66, 128, 175))
            pygame.draw.rect(box, (255, 248, 195) if active else (160, 210, 250), (0, 0, tr.w, tr.h), 2 if active else 1)
            screen.blit(box, tr.topleft)
            if isinstance(plate, pygame.Surface):
                ph = max(16, tr.h - 4)
                pw = min(tr.w - 4, max(16, int(ph * plate.get_width() / max(1, plate.get_height()))))
                ps = pygame.transform.smoothscale(plate, (pw, ph))
                screen.blit(ps, (tr.centerx - pw // 2, tr.centery - ph // 2))
            else:
                ts = render_outlined_text(bf, f"Char {spk_id:02d}", outline_px=1)
                screen.blit(ts, (tr.centerx - ts.get_width() // 2, tr.centery - ts.get_height() // 2))

        list_top = tab_top + 2 * (tab_h + 4) + 8
        visible_rows = 9
        if self.sound_cursor < self.sound_scroll:
            self.sound_scroll = self.sound_cursor
        elif self.sound_cursor >= self.sound_scroll + visible_rows:
            self.sound_scroll = self.sound_cursor - visible_rows + 1
        self.sound_scroll = max(0, self.sound_scroll)

        row_h = max(22, (vp.bottom - list_top - 14) // visible_rows - 4)
        btn_w = int(vp.w * 0.62)
        bx = vp.x + 24
        hits: List[Tuple[pygame.Rect, int]] = []
        for vis_i in range(visible_rows):
            idx = self.sound_scroll + vis_i
            if idx >= len(items):
                break
            item_id, label = items[idx]
            rect = pygame.Rect(bx, list_top + vis_i * (row_h + 4), btn_w, row_h)
            hits.append((rect, idx))
            hov = rect.collidepoint(mouse_pos) or idx == self.sound_cursor
            playing = "▶ PLAYING" if self.playing_test_id == item_id else ""
            self._draw_ps2_button(screen, rect, hov, bf, label, right_text=playing)
        return hits

    def draw_movie_theater(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        movies: List[Tuple[str, bool]],
        mouse_pos: Tuple[int, int],
    ) -> List[Tuple[pygame.Rect, int]]:
        """PS2 Movie.Theater list (Opening Movie + 13 Ending Credit packs)."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=105)
        tf = self.get_font(max(15, int(vp.h * 0.033)), bold=True)
        bf = self.get_font(max(13, int(vp.h * 0.026)), bold=True)
        screen.blit(
            render_outlined_text(tf, "Movie.Theater  (Enter/Click: 再生, F1: 全解放, Esc: 戻る)"),
            (vp.x + 20, vp.y + 12),
        )
        visible_rows = 10
        if self.sound_cursor < self.sound_scroll:
            self.sound_scroll = self.sound_cursor
        elif self.sound_cursor >= self.sound_scroll + visible_rows:
            self.sound_scroll = self.sound_cursor - visible_rows + 1
        self.sound_scroll = max(0, self.sound_scroll)

        top_y = vp.y + 54
        row_h = max(24, (vp.h - 72) // visible_rows - 4)
        btn_w = int(vp.w * 0.66)
        bx = vp.x + 28
        hits: List[Tuple[pygame.Rect, int]] = []
        for vis_i in range(visible_rows):
            idx = self.sound_scroll + vis_i
            if idx >= len(movies):
                break
            label, unlocked = movies[idx]
            rect = pygame.Rect(bx, top_y + vis_i * (row_h + 4), btn_w, row_h)
            hits.append((rect, idx))
            hov = rect.collidepoint(mouse_pos) or idx == self.sound_cursor
            disp = label if unlocked else "???"
            right = "OPEN" if unlocked else "LOCKED"
            self._draw_ps2_button(screen, rect, hov, bf, disp, right_text=right)
        return hits

    def draw_sound_test(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        bg_surf: Optional[pygame.Surface],
        title: str,
        items: List[Tuple[int, str]],
        mouse_pos: Tuple[int, int],
    ) -> List[Tuple[pygame.Rect, int]]:
        """Scrollable PS2 sound test list for BGM.Test / SE.Test / Voice.Test."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=105)
        tf = self.get_font(max(16, int(vp.h * 0.036)), bold=True)
        bf = self.get_font(max(13, int(vp.h * 0.027)), bold=True)
        screen.blit(render_outlined_text(tf, f"{title}  (Enter/Click: 再生, Space: 停止, Esc: 戻る)"), (vp.x + 24, vp.y + 14))

        visible_rows = 11
        if self.sound_cursor < self.sound_scroll:
            self.sound_scroll = self.sound_cursor
        elif self.sound_cursor >= self.sound_scroll + visible_rows:
            self.sound_scroll = self.sound_cursor - visible_rows + 1

        top_y = vp.y + 58
        row_h = max(24, (vp.h - 76) // visible_rows - 4)
        btn_w = int(vp.w * 0.62)
        bx = vp.x + 28
        hits: List[Tuple[pygame.Rect, int]] = []
        for vis_i in range(visible_rows):
            idx = self.sound_scroll + vis_i
            if idx >= len(items):
                break
            item_id, label = items[idx]
            rect = pygame.Rect(bx, top_y + vis_i * (row_h + 4), btn_w, row_h)
            hits.append((rect, idx))
            hov = rect.collidepoint(mouse_pos) or idx == self.sound_cursor
            playing = "▶ PLAYING" if self.playing_test_id == item_id else ""
            self._draw_ps2_button(screen, rect, hov, bf, label, right_text=playing)
        return hits

    def draw_toast(self, screen: pygame.Surface, vp: pygame.Rect) -> None:
        if self.status_timer <= 0 or not self.status_msg:
            return
        font = self.get_font(max(15, int(vp.h * 0.032)))
        ts = render_outlined_text(font, self.status_msg, color=(185, 238, 255), outline_px=2)
        screen.blit(ts, (vp.x + 18, vp.y + 14))
