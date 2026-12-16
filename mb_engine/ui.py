"""Native-resolution UI overlay styled after Missing Blue (PS2), locked cleanly inside the 640x448 viewport."""

from __future__ import annotations

import datetime
import math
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
        layer = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
        for i in range(14):
            seed = i * 1.6180339
            speed = 18.0 + (i % 5) * 6.0
            bx = int(((math.sin(seed * 7.3) * 0.5 + 0.5) * 0.92 + 0.04) * vp.w + math.sin(t * 0.9 + seed) * 8)
            by = int(vp.h - ((t * speed + i * 47.0) % (vp.h + 60)) + 30)
            rad = max(3, int((4 + (i % 4) * 3) * (vp.h / 448.0)))
            alpha = 32 + (i % 3) * 14
            pygame.draw.circle(layer, (210, 242, 255, alpha), (bx, by), rad, width=1)
            pygame.draw.circle(layer, (235, 250, 255, alpha // 2), (bx - rad // 3, by - rad // 3), max(1, rad // 4))
        screen.blit(layer, vp.topleft)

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
            scaled = pygame.transform.smoothscale(bg_surf, (vp.w, vp.h))
            screen.blit(scaled, vp.topleft)
        else:
            pygame.draw.rect(screen, (28, 68, 128), vp)
        if alpha_dim > 0:
            wash = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            wash.fill((18, 42, 92, alpha_dim))
            screen.blit(wash, vp.topleft)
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
        # Solid periwinkle-blue help box with black drop shadow (matching Config/Bonus)
        pygame.draw.rect(screen, (10, 12, 24), rect.move(3, 3))
        pygame.draw.rect(screen, (118, 128, 248), rect)
        pygame.draw.rect(screen, (18, 22, 48), rect, width=1)
        hl = wrap_japanese_lines(text, font, rect.w - 20)
        hy = rect.y + 12
        for line in hl:
            screen.blit(render_outlined_text(font, line, color=(255, 255, 255), outline_color=(12, 16, 36), outline_px=1), (rect.x + 10, hy))
            hy += int(font.get_height() * 1.32)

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
        """Render the Missing Blue main menu using the original PS2 water BG, sprites, cursor bar, and help box."""
        screen.fill((0, 0, 0))
        if title_bg is not None:
            scaled = pygame.transform.smoothscale(title_bg, (vp.w, vp.h))
            screen.blit(scaled, vp.topleft)
        else:
            pygame.draw.rect(screen, (28, 68, 128), vp)
        self._draw_water_bubbles(screen, vp, tick_ms if tick_ms > 0 else pygame.time.get_ticks())

        assets = title_assets or {}
        sprite_keys = ["item_newgame", "item_loadgame", "item_config", "item_bonus"]

        sx = vp.w / 640.0
        btn_w = int(vp.w * 0.44)
        btn_h = int(vp.h * 0.11)
        start_x = vp.x + int(vp.w * 0.048)
        start_y = vp.y + int(vp.h * 0.055)
        gap = int(vp.h * 0.012)

        rects: List[pygame.Rect] = []
        cursor_bar = assets.get("cursor_bar")
        item_font = self.get_font(max(20, int(vp.h * 0.056)), bold=True)

        for i, label in enumerate(items):
            r = pygame.Rect(start_x, start_y + i * (btn_h + gap), btn_w, btn_h)
            rects.append(r)
            hov = r.collidepoint(mouse_pos) or i == self.title_cursor

            if hov:
                if isinstance(cursor_bar, pygame.Surface):
                    cw = int(vp.w * 0.38)
                    ch = max(1, int(cw * cursor_bar.get_height() / cursor_bar.get_width()))
                    cb_s = pygame.transform.smoothscale(cursor_bar, (cw, ch))
                    screen.blit(cb_s, (r.x, r.centery - ch // 2))
                else:
                    bar = pygame.Surface((r.w, r.h), pygame.SRCALPHA)
                    for x in range(r.w):
                        a = int((1.0 - x / r.w) * 210)
                        pygame.draw.line(bar, (225, 244, 255, a), (x, 0), (x, r.h))
                    screen.blit(bar, r.topleft)

            sp_key = sprite_keys[i] if i < len(sprite_keys) else None
            sp_surf = assets.get(sp_key) if sp_key else None
            tx = r.x + int(vp.w * 0.105)
            if isinstance(sp_surf, pygame.Surface):
                sh = int(btn_h * 0.86)
                sw = max(1, int(sh * sp_surf.get_width() / sp_surf.get_height()))
                ss = pygame.transform.smoothscale(sp_surf, (sw, sh))
                screen.blit(ss, (tx, r.centery - sh // 2))
            else:
                txt_surf = render_outlined_text(
                    item_font, label,
                    color=(255, 255, 255) if hov else (238, 247, 255),
                    outline_color=(24, 88, 165), outline_px=2,
                )
                screen.blit(txt_surf, (tx, r.centery - txt_surf.get_height() // 2))

            if hov:
                orb_cx = r.x + int(vp.w * 0.048)
                orb_cy = r.centery
                rip_dur = 0.70
                if self.title_ripple_t < rip_dur:
                    p = self.title_ripple_t / rip_dur
                    for delay in (0.0, 0.20):
                        rp = (p - delay) / (1.0 - delay) if p > delay else -1.0
                        if 0.0 <= rp <= 1.0:
                            rep = 1.0 - (1.0 - rp) ** 2
                            rad = max(2, int((14 + 42 * rep) * sx))
                            ra = int(215 * (1.0 - rp))
                            rs = pygame.Surface((rad * 2 + 4, rad * 2 + 4), pygame.SRCALPHA)
                            pygame.draw.circle(rs, (230, 248, 255, ra), (rad + 2, rad + 2), rad, max(1, int(1.6 * sx)))
                            screen.blit(rs, (orb_cx - rad - 2, orb_cy - rad - 2))
                amb_p = ((tick_ms or pygame.time.get_ticks()) % 1900) / 1900.0
                amb_rad = max(2, int((16 + 22 * amb_p) * sx))
                amb_a = int(95 * (1.0 - amb_p))
                ars = pygame.Surface((amb_rad * 2 + 4, amb_rad * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(ars, (215, 242, 255, amb_a), (amb_rad + 2, amb_rad + 2), amb_rad, 1)
                screen.blit(ars, (orb_cx - amb_rad - 2, orb_cy - amb_rad - 2))

        # Bottom-right official MissingBlue logo with generous margin (no edge clipping)
        logo_src = assets.get("logo_small") or assets.get("logo")
        if isinstance(logo_src, pygame.Surface):
            lw = int(vp.w * 0.40)
            lh = max(1, int(lw * logo_src.get_height() / logo_src.get_width()))
            logo_s = pygame.transform.smoothscale(logo_src, (lw, lh))
            logo_s.set_alpha(225)
            screen.blit(logo_s, (vp.right - lw - int(vp.w * 0.05), vp.bottom - lh - int(vp.h * 0.035)))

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
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        # PS2 box: cloudy smoky-grey interior (~RGB 58, alpha 146) with darker charcoal perimeter/edges (~RGB 24, alpha 182)
        edge = np.clip(np.maximum(np.abs(xx) ** 4.0, np.abs(yy) ** 3.2), 0.0, 1.0)
        alpha = np.clip(144.0 + 40.0 * edge, 0, 255).astype(np.uint8)
        rgb_v = np.clip(60.0 - 34.0 * edge, 0, 255).astype(np.uint8)
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :, 0] = rgb_v
        arr[:, :, 1] = rgb_v
        arr[:, :, 2] = np.clip(rgb_v.astype(np.int16) + 2, 0, 255).astype(np.uint8)
        arr[:, :, 3] = alpha
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.polygon(mask, (255, 255, 255, 255), self._chamfer_poly(2, 2, w - 2, h - 2, ch))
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
        grad = pygame.image.frombuffer(arr.tobytes(), (w, h), "RGBA").convert_alpha()
        self._grad_box_cache[key] = grad
        return grad

    def _draw_chamfered_box(self, screen: pygame.Surface, rect: pygame.Rect, anim: float) -> None:
        """Draw the PS2 borderless 8-point chamfered box with non-uniform transparency & center-outward reveal."""
        a = max(0.0, min(1.0, anim))
        if a <= 0.01:
            return
        ch = max(10, int(rect.h * 0.085))
        cx = rect.w // 2

        def _blit_poly(frac: float, color: Tuple[int, int, int, int]) -> None:
            if color[3] <= 2:
                return
            lw = max(ch * 2 + 4, int(rect.w * frac))
            lx0 = cx - lw // 2
            lx1 = lx0 + lw
            pts = self._chamfer_poly(lx0, 0, lx1, rect.h, ch)
            layer = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            pygame.draw.polygon(layer, color, pts)
            screen.blit(layer, rect.topleft)

        ease = 1.0 - (1.0 - a) ** 2
        if a >= 0.995:
            screen.blit(self._get_gradient_chamfer_surf(rect.w, rect.h, ch), rect.topleft)
        else:
            cur_w = max(ch * 2 + 4, int(rect.w * ease))
            grad = pygame.transform.smoothscale(self._get_gradient_chamfer_surf(rect.w, rect.h, ch), (cur_w, rect.h))
            grad.set_alpha(int(255 * min(1.0, a * 1.35)))
            screen.blit(grad, (rect.x + cx - cur_w // 2, rect.y))
            fade_out = 1.0 - a
            _blit_poly(min(1.0, ease * 1.18), (44, 46, 52, int(95 * fade_out)))
            _blit_poly(max(0.14, ease * 0.72), (34, 36, 42, int(110 * fade_out)))
            _blit_poly(max(0.08, ease * 0.42), (24, 26, 32, int(95 * fade_out)))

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
            all_lines = self.ps2_font.wrap_lines(text, max_chars=23) if text else []
            lines = self.ps2_font.wrap_lines(shown, max_chars=23) if shown else []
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

        # Status pills (AUTO / SKIP / HOOK)
        small = self.get_font(max(12, int(vp.h * 0.024)))
        pills = []
        if auto_mode:
            pills.append(("AUTO", (95, 235, 175)))
        if skip_mode:
            pills.append(("SKIP", (255, 200, 90)))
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
        dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
        dim.fill((10, 18, 42, 232))
        screen.blit(dim, vp.topleft)

        title_f = self.get_font(max(18, int(vp.h * 0.042)), bold=True)
        body_f = self.get_font(max(15, int(vp.h * 0.032)))
        screen.blit(render_outlined_text(title_f, "バックログ  (Esc / 右クリックで戻る)"), (vp.x + 28, vp.y + 18))

        voice_hits: List[Tuple[pygame.Rect, int]] = []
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

        dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
        dim.fill((18, 28, 92, int(148 * open_p)))
        screen.blit(dim, vp.topleft)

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
                bs = pygame.transform.smoothscale(bar_surf, (bw, bh))
                bs.set_alpha(item_alpha)
                screen.blit(bs, (bx, r.centery - bh // 2))
            else:
                self._draw_ps2_button(screen, r, hov, fallback_font, fallback_label)

            item_surf = assets.get(key)
            if isinstance(item_surf, pygame.Surface):
                iw = max(1, int(item_surf.get_width() * sx))
                ih = max(1, int(item_surf.get_height() * sy))
                it_s = pygame.transform.smoothscale(item_surf, (iw, ih))
                it_s.set_alpha(item_alpha)
                screen.blit(it_s, (bx, r.centery - ih // 2))

            if hov and open_p > 0.25:
                icon_cx = bx + int(42 * sx)
                icon_cy = r.centery
                # Expanding water-ripple ring on selection change + subtle ambient ripple
                rip_dur = 0.65
                if self.menu_ripple_t < rip_dur:
                    p = self.menu_ripple_t / rip_dur
                    ep = 1.0 - (1.0 - p) ** 2
                    for ring_idx, delay in ((0, 0.0), (1, 0.18)):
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

        sh = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        sh.fill((12, 16, 52, int(168 * open_p)))
        screen.blit(sh, (box_x + max(2, int(3 * sx)), box_y + max(2, int(3 * sy))))

        box_surf = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        box_surf.fill((104, 110, 224, int(205 * open_p)))
        pygame.draw.rect(box_surf, (170, 178, 255, int(235 * open_p)), (0, 0, box_w, box_h), 1)
        screen.blit(box_surf, (box_x, box_y))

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
    ) -> List[Tuple[pygame.Rect, int]]:
        """Render the OG-inspired 101-slot Save/Load list with amber selection, orbs, page tabs, and thumbnails."""
        if bg_surf is not None:
            self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=95)
        else:
            dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            dim.fill((14, 28, 66, 220))
            screen.blit(dim, vp.topleft)

        sx = vp.w / 640.0
        sy = vp.h / 448.0
        assets = title_assets or {}
        total_slots = max(1, len(slots))
        visible_rows = 5
        self.save_cursor = max(0, min(total_slots - 1, self.save_cursor))
        max_scroll = max(0, total_slots - visible_rows)
        self.save_scroll = max(0, min(max_scroll, self.save_scroll))

        hf = self.get_font(max(14, int(vp.h * 0.032)), bold=True)
        bf = self.get_font(max(12, int(vp.h * 0.024)), bold=True)
        sf = self.get_font(max(10, int(vp.h * 0.020)))

        # Top OG header bar: SAVE/LOAD badge + page quick-jump tabs + PC back hint
        hdr_text = "SAVE" if title.lower() == "save" else "LOAD"
        hdr_w = int(76 * sx)
        hdr_h = int(26 * sy)
        hdr_x = vp.x + int(24 * sx)
        hdr_y = vp.y + int(12 * sy)
        pygame.draw.line(screen, (235, 245, 255), (vp.x, hdr_y + hdr_h // 2), (hdr_x, hdr_y + hdr_h // 2), 2)
        hbox = pygame.Surface((hdr_w, hdr_h), pygame.SRCALPHA)
        hbox.fill((12, 16, 26, 242))
        pygame.draw.rect(hbox, (255, 255, 255, 245), (0, 0, hdr_w, hdr_h), 1)
        screen.blit(hbox, (hdr_x, hdr_y))
        ht = render_outlined_text(hf, hdr_text, color=(255, 255, 255), outline_color=(10, 18, 38), outline_px=1)
        screen.blit(ht, (hdr_x + (hdr_w - ht.get_width()) // 2, hdr_y + (hdr_h - ht.get_height()) // 2))

        # Page quick-jump tabs (QS, 01, 11, 21, ..., 91)
        self.save_page_rects = []
        page_starts = [0] + list(range(1, total_slots, 10))
        px = hdr_x + hdr_w + int(10 * sx)
        pw = int(27 * sx)
        pgap = int(3 * sx)
        ph = int(22 * sy)
        py = hdr_y + (hdr_h - ph) // 2
        for p_idx, p_start in enumerate(page_starts):
            p_end = 0 if p_start == 0 else min(total_slots - 1, p_start + 9)
            active_pg = p_start <= self.save_cursor <= p_end
            pr = pygame.Rect(px + p_idx * (pw + pgap), py, pw, ph)
            self.save_page_rects.append((pr, p_start))
            pbox = pygame.Surface((pr.w, pr.h), pygame.SRCALPHA)
            pbox.fill((205, 152, 42, 225) if active_pg else (36, 72, 138, 165))
            pygame.draw.rect(pbox, (255, 245, 195) if active_pg else (160, 210, 250), (0, 0, pr.w, pr.h), 1)
            screen.blit(pbox, pr.topleft)
            plbl = "QS" if p_start == 0 else f"{p_start:02d}"
            ps = render_outlined_text(sf, plbl, color=(255, 255, 255) if active_pg else (215, 236, 255), outline_px=1)
            screen.blit(ps, (pr.centerx - ps.get_width() // 2, pr.centery - ps.get_height() // 2))

        back_s = render_outlined_text(sf, "Esc/右クリック:戻る", color=(225, 240, 255), outline_px=1)
        screen.blit(back_s, (vp.right - back_s.get_width() - int(14 * sx), hdr_y + (hdr_h - back_s.get_height()) // 2))

        # Main 5-row OG horizontal strip list
        orb_swirl = assets.get("orb_swirl")
        orb_glow = assets.get("orb_glow")
        rects: List[Tuple[pygame.Rect, int]] = []
        list_x = vp.x + int(18 * sx)
        list_w = int(580 * sx)
        top_y = vp.y + int(54 * sy)
        row_h = int(60 * sy)
        row_gap = int(6 * sy)

        for row_i in range(visible_rows):
            slot_idx = self.save_scroll + row_i
            if slot_idx >= total_slots:
                break
            st = slots[slot_idx]
            ry = top_y + row_i * (row_h + row_gap)
            rect = pygame.Rect(list_x, ry, list_w, row_h)
            rects.append((rect, slot_idx))
            hov = slot_idx == self.save_cursor

            # OG translucent amber/gold active strip or navy inactive strip
            strip = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            if hov:
                strip.fill((204, 150, 40, 178))
                pygame.draw.rect(strip, (255, 235, 165, 235), (0, 0, rect.w, rect.h), 1)
            else:
                strip.fill((22, 46, 98, 138))
                pygame.draw.rect(strip, (125, 180, 235, 145), (0, 0, rect.w, rect.h), 1)
            screen.blit(strip, rect.topleft)

            # OG orb on the left
            orb_cx = rect.x + int(30 * sx)
            orb_cy = rect.centery
            orb_sz = int(46 * sy)
            if hov and isinstance(orb_glow, pygame.Surface):
                gs = pygame.transform.smoothscale(orb_glow, (int(orb_sz * 1.18), int(orb_sz * 1.18)))
                screen.blit(gs, (orb_cx - gs.get_width() // 2, orb_cy - gs.get_height() // 2))
            if isinstance(orb_swirl, pygame.Surface):
                osurf = pygame.transform.smoothscale(orb_swirl, (orb_sz, orb_sz))
                osurf.set_alpha(255 if hov else 140)
                screen.blit(osurf, (orb_cx - orb_sz // 2, orb_cy - orb_sz // 2))

            # Thumbnail on the right (when populated)
            th_h = rect.h - int(10 * sy)
            th_w = int(th_h * 4 / 3)
            th_rect = pygame.Rect(rect.right - th_w - int(8 * sx), rect.y + int(5 * sy), th_w, th_h)
            thumb = thumb_fn(st.bg_id) if (st is not None and thumb_fn is not None) else None
            if isinstance(thumb, pygame.Surface):
                screen.blit(pygame.transform.smoothscale(thumb, (th_w, th_h)), th_rect.topleft)
                pygame.draw.rect(screen, (220, 242, 255) if hov else (130, 185, 235), th_rect, 1)

            # File badge + Metadata + Memo
            bx = rect.x + int(64 * sx)
            by = rect.y + int(6 * sy)
            badge_w = int(84 * sx)
            badge_h = int(20 * sy)
            badge = pygame.Surface((badge_w, badge_h), pygame.SRCALPHA)
            badge.fill((28, 108, 188, 225) if hov else (24, 82, 152, 195))
            pygame.draw.rect(badge, (175, 228, 255, 220), (0, 0, badge_w, badge_h), 1)
            screen.blit(badge, (bx, by))
            file_lbl = "QuickSave" if slot_idx == 0 else f"File {slot_idx:02d}"
            fls = render_outlined_text(
                sf, file_lbl, color=(255, 242, 160) if slot_idx == 0 else (255, 255, 255), outline_px=1
            )
            screen.blit(fls, (bx + (badge_w - fls.get_width()) // 2, by + (badge_h - fls.get_height()) // 2))

            tx = bx + badge_w + int(12 * sx)
            avail_w = (th_rect.left if st is not None else rect.right) - tx - int(10 * sx)
            if st is None:
                empty_s = render_outlined_text(bf, "---- NO DATA ----", color=(185, 212, 242), outline_px=1)
                screen.blit(empty_s, (tx, rect.centery - empty_s.get_height() // 2))
            else:
                dt_str = datetime.datetime.fromtimestamp(st.timestamp).strftime("%Y/%m/%d  %H:%M")
                chap = self._script_chapter_tag(st.script_id)
                meta_s = render_outlined_text(
                    bf, f"{chap}   {dt_str}", color=(255, 250, 220) if hov else (210, 238, 255), outline_px=1
                )
                screen.blit(meta_s, (tx, by + (badge_h - meta_s.get_height()) // 2))

                # Memo tag + dialogue line preview
                memo_w = int(46 * sx)
                memo_h = int(17 * sy)
                my = rect.bottom - memo_h - int(7 * sy)
                mbox = pygame.Surface((memo_w, memo_h), pygame.SRCALPHA)
                mbox.fill((28, 108, 188, 215) if hov else (24, 82, 152, 180))
                pygame.draw.rect(mbox, (165, 220, 250, 210), (0, 0, memo_w, memo_h), 1)
                screen.blit(mbox, (bx, my))
                ms = render_outlined_text(sf, "Memo", color=(240, 250, 255), outline_px=1)
                screen.blit(ms, (bx + (memo_w - ms.get_width()) // 2, my + (memo_h - ms.get_height()) // 2))

                raw_prev = (st.full_text or st.preview_text or "").replace("\n", " ").strip()
                prev = raw_prev
                while prev and sf.size(prev)[0] > avail_w:
                    prev = prev[:-1]
                if len(prev) < len(raw_prev) and prev:
                    prev = prev[:-1] + "…"
                prev_s = render_outlined_text(sf, prev or "(Scene)", color=(255, 255, 255), outline_px=1)
                screen.blit(prev_s, (tx, my + (memo_h - prev_s.get_height()) // 2))

        # Right-edge ▲ / ▼ scroll buttons & slim scrollbar track
        sb_x = list_x + list_w + int(8 * sx)
        sb_w = int(18 * sx)
        up_r = pygame.Rect(sb_x, top_y, sb_w, int(20 * sy))
        dn_r = pygame.Rect(sb_x, top_y + visible_rows * row_h + (visible_rows - 1) * row_gap - int(20 * sy), sb_w, int(20 * sy))
        self.save_up_rect = up_r
        self.save_down_rect = dn_r
        pygame.draw.polygon(
            screen,
            (255, 255, 255) if self.save_scroll > 0 else (110, 140, 180),
            [(up_r.centerx, up_r.top + 3), (up_r.left + 2, up_r.bottom - 3), (up_r.right - 2, up_r.bottom - 3)],
        )
        pygame.draw.polygon(
            screen,
            (255, 255, 255) if self.save_scroll < max_scroll else (110, 140, 180),
            [(dn_r.centerx, dn_r.bottom - 3), (dn_r.left + 2, dn_r.top + 3), (dn_r.right - 2, dn_r.top + 3)],
        )
        track_y = up_r.bottom + int(6 * sy)
        track_h = max(20, dn_r.top - int(6 * sy) - track_y)
        pygame.draw.rect(screen, (36, 72, 132), (sb_x + sb_w // 2 - 2, track_y, 4, track_h), border_radius=2)
        if max_scroll > 0:
            thumb_h = max(16, int(track_h * visible_rows / total_slots))
            thumb_y = track_y + int((track_h - thumb_h) * (self.save_scroll / max_scroll))
            pygame.draw.rect(screen, (235, 245, 255), (sb_x + sb_w // 2 - 3, thumb_y, 6, thumb_h), border_radius=3)

        # Bottom PC hint bar (translucent OG periwinkle/blue strip)
        hint_rect = pygame.Rect(list_x, vp.bottom - int(42 * sy), list_w, int(28 * sy))
        hbox_b = pygame.Surface((hint_rect.w, hint_rect.h), pygame.SRCALPHA)
        hbox_b.fill((88, 102, 208, 180))
        pygame.draw.rect(hbox_b, (168, 182, 255, 220), (0, 0, hint_rect.w, hint_rect.h), 1)
        screen.blit(hbox_b, hint_rect.topleft)
        hint_txt = f"Slot {self.save_cursor:02d}/{total_slots - 1}   Click/Enter: 決定   Wheel/↑↓: 移動   PgUp/PgDn: ページ   Esc/右クリック: 戻る"
        hs = render_outlined_text(sf, hint_txt, color=(255, 255, 255), outline_px=1)
        screen.blit(hs, (hint_rect.x + int(10 * sx), hint_rect.centery - hs.get_height() // 2))

        # Confirmation modal if active
        self.save_confirm_yes_rect = None
        self.save_confirm_no_rect = None
        if self.save_confirm_slot is not None:
            modal_dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            modal_dim.fill((6, 12, 30, 165))
            screen.blit(modal_dim, vp.topleft)

            mw, mh = int(340 * sx), int(128 * sy)
            mrect = pygame.Rect(vp.centerx - mw // 2, vp.centery - mh // 2, mw, mh)
            msg = (
                f"File {self.save_confirm_slot:02d} に上書きセーブしますか？"
                if title.lower() == "save"
                else f"File {self.save_confirm_slot:02d} をロードしますか？"
            )
            if self.save_confirm_slot == 0:
                msg = "QuickSave に上書きしますか？" if title.lower() == "save" else "QuickSave をロードしますか？"
            self._draw_ps2_help_box(screen, mrect, bf, msg)

            btn_w, btn_h = int(96 * sx), int(30 * sy)
            by = mrect.bottom - btn_h - int(14 * sy)
            yes_r = pygame.Rect(mrect.centerx - btn_w - int(14 * sx), by, btn_w, btn_h)
            no_r = pygame.Rect(mrect.centerx + int(14 * sx), by, btn_w, btn_h)
            self.save_confirm_yes_rect = yes_r
            self.save_confirm_no_rect = no_r
            y_hov = yes_r.collidepoint(mouse_pos) or self.save_confirm_cursor == 0
            n_hov = no_r.collidepoint(mouse_pos) or self.save_confirm_cursor == 1
            self._draw_og_pill(screen, yes_r, y_hov, bf, "はい", arrow_outside=False)
            self._draw_og_pill(screen, no_r, n_hov, bf, "いいえ", arrow_outside=False)

        return rects

    def draw_options(
        self,
        screen: pygame.Surface,
        vp: pygame.Rect,
        mouse_pos: Tuple[int, int],
        bg_surf: Optional[pygame.Surface] = None,
    ) -> List[pygame.Rect]:
        """PS2 Missing Blue Config tree menu with OG white-outlined buttons and idle-only help box."""
        if bg_surf is not None:
            self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=75)
        else:
            dim = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
            dim.fill((24, 40, 96, 220))
            screen.blit(dim, vp.topleft)

        open_p = 1.0 - (1.0 - min(1.0, max(0.0, self.opt_open_t))) ** 3
        sx = vp.w / 640.0
        sy = vp.h / 448.0
        bf = self.get_font(max(13, int(vp.h * 0.030)), bold=True)
        vf = self.get_font(max(12, int(vp.h * 0.026)), bold=True)
        hf = self.get_font(max(13, int(vp.h * 0.029)))

        font_name = self.fonts[self.settings.font_index % len(self.fonts)][0] if self.fonts else "Default"
        rows = [
            ("Message", "瞬間" if self.settings.text_speed_cps == 0 else f"{self.settings.text_speed_cps} 文字/秒", None, "文字の表示速度を設定します\nクリック・←/→で変更、Esc・右クリックで戻る"),
            ("AutoWait", f"{self.settings.auto_delay_ms} ms", None, "オートモード時の待機時間を設定します\nクリック・←/→で変更、Esc・右クリックで戻る"),
            ("FastPace", "ON" if self.settings.fast_pacing else "OFF (原作)", None, "演出やフェードの速度を短縮します\nクリック・←/→で切替"),
            ("TextHook", "ON" if self.settings.texthooker else "OFF", None, "台詞をクリップボードへ自動コピーします\nクリック・←/→で切替"),
            ("BGM", f"{int(self.settings.bgm_volume * 100)}%", self.settings.bgm_volume, "BGMの音量を調整します\nクリック・←/→で調整"),
            ("Voice", f"{int(self.settings.voice_volume * 100)}%", self.settings.voice_volume, "ボイスの音量を調整します\nクリック・←/→で調整"),
            ("SE", f"{int(self.settings.sfx_volume * 100)}%", self.settings.sfx_volume, "効果音の音量を調整します\nクリック・←/→で調整"),
            ("Font", font_name, None, "表示する日本語フォントを選択します\nクリック・←/→で変更"),
            ("Screen", "Fullscreen" if self.settings.fullscreen else "Windowed", None, "フルスクリーン表示を切り替えます (F11)\nクリック・←/→で切替"),
        ]

        tree_x = vp.x + int(74 * sx)
        top_y = vp.y + int(28 * sy) + int((1.0 - open_p) * 8 * sy)
        row_h = max(22, int(28 * sy))
        gap = max(5, int(9 * sy))
        line_a = int(240 * open_p)
        pygame.draw.line(screen, (235, 245, 255, line_a), (vp.x, top_y + row_h // 2), (tree_x, top_y + row_h // 2), 2)
        pygame.draw.line(
            screen,
            (235, 245, 255, line_a),
            (tree_x, top_y + row_h // 2),
            (tree_x, top_y + (len(rows) - 1) * (row_h + gap) + row_h // 2),
            2,
        )

        label_w = int(104 * sx)
        val_x = tree_x + int(12 * sx) + label_w + int(16 * sx)
        val_w = int(146 * sx)

        rects: List[pygame.Rect] = []
        for i, (k, v, bar_ratio, _desc) in enumerate(rows):
            ry = top_y + i * (row_h + gap)
            pygame.draw.line(screen, (235, 245, 255, line_a), (tree_x, ry + row_h // 2), (tree_x + int(12 * sx), ry + row_h // 2), 2)
            lbl_rect = pygame.Rect(tree_x + int(12 * sx), ry, label_w, row_h)
            val_rect = pygame.Rect(val_x, ry, val_w, row_h)
            hit_rect = pygame.Rect(lbl_rect.x, ry, val_rect.right - lbl_rect.x, row_h)
            rects.append(hit_rect)
            hov = i == self.opt_cursor

            # OG white-outlined label button
            lbox = pygame.Surface((lbl_rect.w, lbl_rect.h), pygame.SRCALPHA)
            lfill = (12, 16, 26, int(242 * open_p)) if hov else (68, 126, 192, int(145 * open_p))
            lbd = (255, 255, 255, int(245 * open_p)) if hov else (220, 238, 255, int(195 * open_p))
            lbox.fill(lfill)
            pygame.draw.rect(lbox, lbd, (0, 0, lbl_rect.w, lbl_rect.h), 1)
            screen.blit(lbox, lbl_rect.topleft)

            ks = render_outlined_text(bf, k, color=(255, 255, 255) if hov else (235, 245, 255), outline_color=(10, 18, 38), outline_px=1)
            ks.set_alpha(int(255 * open_p))
            screen.blit(ks, (lbl_rect.x + int(10 * sx), lbl_rect.centery - ks.get_height() // 2))

            if hov:
                ax = lbl_rect.right + int(5 * sx)
                ay = lbl_rect.centery
                pygame.draw.polygon(screen, (245, 250, 255), [(ax, ay - 4), (ax + 6, ay), (ax, ay + 4)])

            # Crisp white-outlined value box (+ volume bar for BGM/Voice/SE)
            vbox = pygame.Surface((val_rect.w, val_rect.h), pygame.SRCALPHA)
            vfill = (20, 32, 64, int(215 * open_p)) if hov else (44, 88, 148, int(135 * open_p))
            vbox.fill(vfill)
            if bar_ratio is not None:
                fw = int((val_rect.w - 4) * max(0.0, min(1.0, bar_ratio)))
                if fw > 0:
                    bar_col = (110, 200, 255, int(175 * open_p)) if hov else (90, 165, 225, int(125 * open_p))
                    pygame.draw.rect(vbox, bar_col, (2, 2, fw, val_rect.h - 4))
            pygame.draw.rect(vbox, lbd, (0, 0, val_rect.w, val_rect.h), 1)
            screen.blit(vbox, val_rect.topleft)

            val_col = (255, 245, 180) if hov else (230, 244, 255)
            vs = render_outlined_text(vf, v, color=val_col, outline_color=(10, 20, 44), outline_px=1)
            vs.set_alpha(int(255 * open_p))
            screen.blit(vs, (val_rect.centerx - vs.get_width() // 2, val_rect.centery - vs.get_height() // 2))

        # Idle-only periwinkle help box on lower right (never overlaps option rows)
        if self.opt_idle_t >= 2.5:
            fade_p = min(1.0, (self.opt_idle_t - 2.5) / 0.25)
            help_rect = pygame.Rect(vp.x + int(368 * sx), vp.y + int(272 * sy), int(252 * sx), int(152 * sy))
            desc = rows[self.opt_cursor % len(rows)][3]
            if fade_p >= 0.99:
                self._draw_ps2_help_box(screen, help_rect, hf, desc)
            else:
                tmp = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
                self._draw_ps2_help_box(tmp, help_rect, hf, desc)
                tmp.set_alpha(int(255 * fade_p))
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
    ) -> List[pygame.Rect]:
        """PS2 Missing Blue Bonus hub with top stats bar, tree menu, and periwinkle help box."""
        self._draw_water_backdrop(screen, vp, bg_surf, alpha_dim=75)

        bf = self.get_font(max(14, int(vp.h * 0.028)), bold=True)
        hf = self.get_font(max(14, int(vp.h * 0.029)))

        # Top PS2 stats bar (ルート達成率 / クリア回数 / CG達成率 / プレイ時間)
        bar_rect = pygame.Rect(vp.x + int(vp.w * 0.03), vp.y + int(vp.h * 0.03), int(vp.w * 0.94), int(vp.h * 0.16))
        pygame.draw.rect(screen, (10, 12, 24), bar_rect.move(3, 3))
        bar_surf = pygame.Surface((bar_rect.w, bar_rect.h), pygame.SRCALPHA)
        bar_surf.fill((125, 190, 232, 215))
        pygame.draw.rect(bar_surf, (210, 240, 255), bar_surf.get_rect(), width=1)
        screen.blit(bar_surf, bar_rect.topleft)

        cp_count = min(98, len(set(stats.seen_blocks)))
        route_pct = min(100, int(round((cp_count / 98.0) * 100))) if cp_count > 0 else min(100, int(round(len(set(stats.seen_scripts)) / 21.0 * 100)))
        cg_pct = min(100, int(round(len(set(stats.seen_bgs)) / max(1, total_bgs) * 100)))
        mins = int(stats.play_seconds // 60)
        hrs, rem_m = mins // 60, mins % 60
        end_cnt = len(set(stats.cleared_endings))
        clear_val = f"{stats.clears}回 ({end_cnt}/51)" if end_cnt > 0 else f"{stats.clears}回"
        stat_cells = [
            ("ルート達成率", f"{route_pct}%"),
            ("クリア回数", clear_val),
            ("CG達成率", f"{cg_pct}%"),
            ("プレイ時間", f"{hrs:03d}h {rem_m:02d}m"),
        ]
        cw = bar_rect.w // 2
        ch = bar_rect.h // 2
        for idx, (lbl, val) in enumerate(stat_cells):
            cx = bar_rect.x + (idx % 2) * cw + 8
            cy = bar_rect.y + (idx // 2) * ch + 5
            pill = pygame.Rect(cx, cy, int(cw * 0.50), ch - 10)
            self._draw_ps2_button(screen, pill, False, bf, lbl)
            vs = render_outlined_text(bf, val, color=(255, 255, 255), outline_color=(16, 32, 68), outline_px=2)
            screen.blit(vs, (pill.right + 14, pill.centery - vs.get_height() // 2))

        items = [
            ("CG.Gallery", True, "ゲーム中に見たイベントCGを閲覧します\nクリック・Enterで次に進みます"),
            ("3DMap", True, "3Dフローチャートを閲覧します\nクリック・Enterで次に進みます"),
            ("SE.Test", True, "ゲーム中の効果音を聴くことができます\nクリック・Enterで次に進みます"),
            ("BGM.Test", stats.clears >= 1 or self.cg_unlock_all, "ゲーム中のBGMを聴くことができます\nクリック・Enterで次に進みます"),
            ("Voice.Test", stats.clears >= 1 or self.cg_unlock_all, "ゲーム中のボイスを聴くことができます\nクリック・Enterで次に進みます"),
            ("Movie.Theater", stats.clears >= 1 or self.cg_unlock_all, "オープニングやクリア済みエンディングを再生します\nクリック・Enterで次に進みます"),
        ]
        tree_x = vp.x + int(vp.w * 0.20)
        top_y = vp.y + int(vp.h * 0.29)
        row_h = max(24, int(vp.h * 0.066))
        gap = max(5, int(vp.h * 0.014))
        pygame.draw.line(screen, (235, 245, 255), (vp.x, top_y + row_h // 2), (tree_x, top_y + row_h // 2), 2)
        pygame.draw.line(
            screen,
            (235, 245, 255),
            (tree_x, top_y + row_h // 2),
            (tree_x, top_y + (len(items) - 1) * (row_h + gap) + row_h // 2),
            2,
        )

        # Complete Panels (CP) counter on the right (98 macro blocks, matching PS2 Bonus Hub)
        comp_lbl = f"Complete  {cp_count}/98"
        comp_s = render_outlined_text(bf, comp_lbl, color=(235, 248, 255), outline_color=(14, 30, 64), outline_px=2)
        screen.blit(comp_s, (vp.right - comp_s.get_width() - int(vp.w * 0.04), top_y))

        rects: List[pygame.Rect] = []
        full_w = int(vp.w * 0.22)
        lock_w = int(vp.w * 0.095)
        for i, (lbl, unlocked, _desc) in enumerate(items):
            ry = top_y + i * (row_h + gap)
            pygame.draw.line(screen, (235, 245, 255), (tree_x, ry + row_h // 2), (tree_x + 12, ry + row_h // 2), 2)
            disp = lbl if unlocked else "???"
            bw = full_w if unlocked else lock_w
            r = pygame.Rect(tree_x + 12, ry, bw, row_h)
            rects.append(r)
            hov = i == self.bonus_cursor

            box = pygame.Surface((r.w, r.h), pygame.SRCALPHA)
            if hov:
                if not unlocked:
                    fill_col = (28, 36, 60, 225)
                elif i in (0, 1):
                    fill_col = (182, 40, 52, 232)
                else:
                    fill_col = (12, 16, 26, 242)
            else:
                fill_col = (68, 126, 192, 145) if unlocked else (58, 98, 155, 115)
            box.fill(fill_col)
            bd_col = (255, 255, 255, 245) if hov else (220, 238, 255, 200)
            pygame.draw.rect(box, bd_col, (0, 0, r.w, r.h), 1)
            screen.blit(box, r.topleft)

            txt_col = (255, 255, 255) if unlocked else (210, 225, 245)
            ts = render_outlined_text(bf, disp, color=txt_col, outline_color=(10, 18, 38), outline_px=1)
            screen.blit(ts, (r.x + int(vp.w * 0.012), r.centery - ts.get_height() // 2))

            if unlocked and (hov or i in (0, 2)):
                ax = r.right + int(vp.w * 0.008)
                ay = r.centery
                pygame.draw.polygon(screen, (245, 250, 255), [(ax, ay - 4), (ax + 6, ay), (ax, ay + 4)])

        if self.bonus_idle_t >= 2.5:
            fade_p = min(1.0, (self.bonus_idle_t - 2.5) / 0.25)
            cur_idx = self.bonus_cursor % len(items)
            _lbl, unlocked, desc = items[cur_idx]
            msg = desc if unlocked else "本編をクリアすると解放されます\n（または F1 でプレビュー切替）"
            help_rect = pygame.Rect(vp.x + int(vp.w * 0.34), vp.y + int(vp.h * 0.63), int(vp.w * 0.63), int(vp.h * 0.31))
            if fade_p >= 0.99:
                self._draw_ps2_help_box(screen, help_rect, hf, msg)
            else:
                tmp = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
                self._draw_ps2_help_box(tmp, help_rect, hf, msg)
                tmp.set_alpha(int(255 * fade_p))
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
