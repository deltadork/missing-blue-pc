"""Layered 640x448 scene compositor for Missing Blue (BG, sprites, grayscale, wipe masks, water/ripple FX)."""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from .image import decode_char_sprite, decode_tim2, decode_wipe_mask
from .iso import PfwArchive
from .lzss import decompress_pfw3

BASE_W = 640
BASE_H = 448
DISPLAY_W = 640
DISPLAY_H = 480

# Horizontal screen offsets for character slots (0=center, 1=left, 2=right)
SLOT_X_OFFSET: Dict[int, int] = {0: 0, 1: -140, 2: 140}

# Exact 55-entry speaker nameplate (u, v, w, h) table in AQDATA[23] (512x442), reversed from SLPS_250.51 @ 0x001954ac
SPEAKER_PLATES: Dict[int, Tuple[int, int, int, int]] = {
    1: (0, 0, 130, 26), 2: (0, 260, 104, 26), 3: (0, 286, 104, 26), 4: (0, 26, 130, 26),
    5: (0, 312, 104, 26), 6: (0, 52, 130, 26), 7: (0, 338, 104, 26), 8: (0, 364, 104, 26),
    9: (0, 78, 130, 26), 10: (0, 104, 130, 26), 11: (0, 130, 130, 26), 12: (0, 156, 130, 26),
    13: (0, 182, 130, 26), 14: (208, 364, 104, 26), 15: (312, 260, 104, 26), 16: (312, 286, 104, 26),
    17: (260, 208, 104, 26), 18: (260, 234, 104, 26), 19: (0, 208, 130, 26), 20: (0, 234, 130, 26),
    21: (130, 0, 130, 26), 22: (130, 26, 130, 26), 23: (130, 52, 130, 26), 24: (130, 78, 130, 26),
    25: (130, 104, 130, 26), 26: (130, 130, 130, 26), 27: (104, 260, 104, 26), 28: (104, 286, 104, 26),
    29: (104, 312, 104, 26), 30: (104, 338, 104, 26), 31: (104, 364, 104, 26), 32: (312, 338, 104, 26),
    33: (260, 182, 104, 26), 34: (130, 156, 130, 26), 35: (208, 260, 104, 26), 36: (130, 182, 130, 26),
    37: (130, 208, 130, 26), 38: (130, 234, 130, 26), 39: (312, 312, 104, 26), 40: (312, 364, 104, 26),
    41: (260, 0, 130, 26), 42: (0, 390, 104, 26), 43: (208, 286, 104, 26), 44: (208, 338, 104, 26),
    45: (260, 26, 130, 26), 46: (260, 52, 130, 26), 47: (208, 390, 182, 26), 48: (104, 390, 104, 26),
    49: (0, 416, 156, 26), 50: (208, 312, 104, 26), 51: (260, 78, 130, 26), 52: (260, 104, 130, 26),
    53: (260, 130, 130, 26), 54: (260, 156, 130, 26), 55: (156, 416, 130, 26),
}


def _rgba_to_surface(rgba: np.ndarray) -> pygame.Surface:
    h, w, _ = rgba.shape
    return pygame.image.frombuffer(rgba.tobytes(), (w, h), "RGBA").convert_alpha()


def _to_grayscale_rgba(rgba: np.ndarray) -> np.ndarray:
    gray = (
        rgba[:, :, 0].astype(np.float32) * 0.299
        + rgba[:, :, 1].astype(np.float32) * 0.587
        + rgba[:, :, 2].astype(np.float32) * 0.114
    ).astype(np.uint8)
    out = rgba.copy()
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray
    return out


@dataclass
class _Ripple:
    x: float
    y: float
    age: float
    max_age: float
    max_r: float


class SceneCompositor:
    """Manages background, character sprite slots, grayscale filter, wipe masks, water FX, and fades."""

    def __init__(
        self,
        back_arc: PfwArchive,
        char_arc: PfwArchive,
        data_arc: PfwArchive,
        upscaled_dir: Optional[Path] = None,
    ):
        self.back_arc = back_arc
        self.char_arc = char_arc
        self.data_arc = data_arc
        self.upscaled_dir = upscaled_dir

        self._asset_lock = threading.RLock()
        self._bg_rgba_cache: Dict[int, np.ndarray] = {}
        self._bg_thumb_cache: Dict[int, pygame.Surface] = {}
        self._save_thumb_cache: Dict[Tuple, pygame.Surface] = {}
        self._char_rgba_cache: Dict[int, np.ndarray] = {}
        self._char_cache: Dict[int, pygame.Surface] = {}
        self._wipe_cache: Dict[int, np.ndarray] = {}
        self._wipe_cur_u16: Optional[np.ndarray] = None
        self._wipe_prev_u16: Optional[np.ndarray] = None
        self._wipe_mask_i16: Optional[np.ndarray] = None
        self._title_bg_surf: Optional[pygame.Surface] = None
        self._tonkin_splash_surf: Optional[pygame.Surface] = None
        self._title_assets: Optional[Dict[str, object]] = None
        self._nameplate_sheet: Optional[np.ndarray] = None
        self._nameplate_cache: Dict[int, pygame.Surface] = {}

        self.current_bg_id: Optional[int] = None
        self.bg_rgba: Optional[np.ndarray] = None
        self.prev_bg_rgba: Optional[np.ndarray] = None
        self.bg_surf: Optional[pygame.Surface] = None
        self.prev_bg_surf: Optional[pygame.Surface] = None
        self.bg_trans_alpha: float = 1.0
        self.active_wipe_mask: Optional[np.ndarray] = None
        self._pending_wipe_aqdata: Optional[int] = None
        self.overlay_surf: Optional[pygame.Surface] = None
        self.particle_mode: int = 0
        self._particle_t: float = 0.0
        self.tint_color: Optional[Tuple[int, int, int, int]] = None

        self.grayscale_mode: bool = False
        self._hold_black: bool = False
        self.water_fx_mode: int = 0  # 0 = off, 1+ = refractive water ripples
        self._ripples: List[_Ripple] = []
        self._ripple_spawn: float = 0.0

        self.orb_fx_color: Tuple[int, int, int] = (255, 30, 30)
        self.orb_fx_timer: float = 0.0
        self.orb_fx_dur: float = 0.0
        self._orb_glow_cache: Dict[Tuple[int, int, int], pygame.Surface] = {}
        self.ips_flash_timer: float = 0.0
        self.ips_flash_dur: float = 1.33

        self.sprites: Dict[int, int] = {}
        self.sprite_layers: Dict[int, int] = {}
        self.sprite_surfs: Dict[int, pygame.Surface] = {}
        self.prev_sprite_surfs: Dict[int, pygame.Surface] = {}
        self.sprite_rgba: Dict[int, np.ndarray] = {}
        self.prev_sprite_rgba: Dict[int, np.ndarray] = {}
        self._sprite_blend_box: Dict[int, Tuple[int, int, int, int]] = {}
        self._sprite_blend_prep: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[pygame.Surface]]] = {}
        self.sprite_alpha: Dict[int, float] = {}
        self.sprite_speed: Dict[int, float] = {}

        self.fade_color = (0, 0, 0)
        self.fade_alpha: float = 0.0
        self.fade_target: float = 0.0
        self.fade_rate: float = 2.0  # alpha units per second

        self.shake_timer: float = 0.0
        self.shake_dur: float = 0.0
        self.shake_amp: float = 0.0

        self.canvas = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)

    @staticmethod
    def get_viewport_rect(screen_size: Tuple[int, int]) -> pygame.Rect:
        """Compute the centered 640x480 (4:3) viewport rect inside any screen size with black pillarboxes."""
        tw, th = screen_size
        scale = min(tw / float(DISPLAY_W), th / float(DISPLAY_H))
        sw = max(1, int(round(DISPLAY_W * scale)))
        sh = max(1, int(round(DISPLAY_H * scale)))
        ox = (tw - sw) // 2
        oy = (th - sh) // 2
        return pygame.Rect(ox, oy, sw, sh)

    def get_title_bg(self) -> Optional[pygame.Surface]:
        """Load the PS2 water caustics + school gate menu background from AQDATA[2]#3."""
        if self._title_bg_surf is not None:
            return self._title_bg_surf
        assets = self.get_title_assets()
        if "menu_bg" in assets:
            self._title_bg_surf = assets["menu_bg"]
            return self._title_bg_surf
        try:
            rgba = self._load_bg_rgba(2174)
            if rgba is not None:
                f = rgba.astype(np.float32)
                f[:, :, 0] = np.clip(f[:, :, 0] * 1.15 + 32.0, 0, 255)
                f[:, :, 1] = np.clip(f[:, :, 1] * 1.32 + 52.0, 0, 255)
                f[:, :, 2] = np.clip(f[:, :, 2] * 1.48 + 86.0, 0, 255)
                self._title_bg_surf = _rgba_to_surface(f.astype(np.uint8))
                return self._title_bg_surf
        except Exception:
            pass
        return None

    def get_tonkin_splash(self) -> Optional[pygame.Surface]:
        """Fast standalone loader for AQDATA[25]#0 Tonkin House splash so launch never waits on AQDATA[2/3/21]."""
        if self._tonkin_splash_surf is not None:
            return self._tonkin_splash_surf
        try:
            with self._asset_lock:
                dec25 = decompress_pfw3(self.data_arc.read_raw(25))
            off25 = dec25.find(b"TIM2")
            if off25 >= 0:
                self._tonkin_splash_surf = _rgba_to_surface(decode_tim2(dec25[off25:]))
        except Exception:
            pass
        return self._tonkin_splash_surf

    def get_title_assets(self) -> Dict[str, object]:
        """Extract all official PS2 title intro frames, menu sprites, and page-flip icons from AQDATA."""
        if self._title_assets is not None:
            return self._title_assets
        with self._asset_lock:
            if self._title_assets is not None:
                return self._title_assets
            return self._load_title_assets_locked()

    def _load_title_assets_locked(self) -> Dict[str, object]:
        assets: Dict[str, object] = {}
        try:
            dec2 = decompress_pfw3(self.data_arc.read_raw(2))
            tim2_list: List[np.ndarray] = []
            pos = 0
            while len(tim2_list) < 5:
                t = dec2.find(b"TIM2", pos)
                if t < 0:
                    break
                tim2_list.append(decode_tim2(dec2[t:]))
                pos = t + 4
            for i in range(min(4, len(tim2_list))):
                assets[f"intro_{i}"] = _rgba_to_surface(tim2_list[i])
            if len(tim2_list) >= 4:
                # Menu BG: neutral silver-slate darkening over intro_3 so caustics stay silvery-white against deep navy (matches PS2)
                m_arr = tim2_list[3].astype(np.float32)
                m_arr[:, :, 0] = np.clip(m_arr[:, :, 0] * 0.67, 0, 255)
                m_arr[:, :, 1] = np.clip(m_arr[:, :, 1] * 0.70, 0, 255)
                m_arr[:, :, 2] = np.clip(m_arr[:, :, 2] * 0.78, 0, 255)
                assets["menu_bg"] = _rgba_to_surface(m_arr.astype(np.uint8))
            if len(tim2_list) >= 5:
                sh = tim2_list[4]
                crops = {
                    "press_start": (1, 0, 260, 32),
                    "copyright": (260, 4, 479, 32),
                    "logo_small": (3, 32, 302, 115),
                    "cursor_bar": (1, 128, 215, 195),
                    "illustration": (0, 195, 225, 232),
                    "logo_large": (3, 232, 508, 355),
                    "item_newgame": (302, 32, 488, 82),
                    "item_loadgame": (302, 82, 494, 127),
                    "item_config": (305, 132, 432, 178),
                    "item_bonus": (306, 180, 430, 226),
                }
                for key, (x0, y0, x1, y1) in crops.items():
                    assets[key] = _rgba_to_surface(np.ascontiguousarray(sh[y0:y1, x0:x1]))
                assets["logo"] = assets["logo_small"]
        except Exception:
            pass
        try:
            dec3 = decompress_pfw3(self.data_arc.read_raw(3))
            t0 = dec3.find(b"TIM2")
            t1 = dec3.find(b"TIM2", t0 + 4) if t0 >= 0 else -1
            if t0 >= 0:
                rgba30 = decode_tim2(dec3[t0:])
                assets["pause_emblem"] = _rgba_to_surface(rgba30)
            if t1 >= 0:
                rgba31 = decode_tim2(dec3[t1:])
                bands = [(4, 29), (29, 54), (54, 79), (79, 105), (105, 131), (131, 157)]
                assets["page_icons"] = []
                for y0, y1 in bands:
                    ic = np.ascontiguousarray(rgba31[y0:y1, 208:235])
                    assets["page_icons"].append(_rgba_to_surface(ic))
                pause_crops = {
                    "pause_bar_idle": (0, 0, 208, 41),
                    "pause_bar_active": (0, 44, 208, 95),
                    "pause_item_config": (0, 105, 208, 152),
                    "pause_item_load": (0, 159, 208, 205),
                    "pause_item_3dmap": (0, 212, 208, 257),
                    "pause_item_save": (0, 263, 208, 309),
                    "ps2_btn_circle": (52, 308, 78, 338),
                    "ps2_btn_cross": (78, 308, 104, 338),
                    "ps2_btn_square": (104, 308, 130, 338),
                    "ps2_btn_triangle": (130, 308, 156, 338),
                }
                for key, (x0, y0, x1, y1) in pause_crops.items():
                    assets[key] = _rgba_to_surface(np.ascontiguousarray(rgba31[y0:y1, x0:x1]))
        except Exception:
            pass
        try:
            dec21 = decompress_pfw3(self.data_arc.read_raw(21))
            off21 = dec21.find(b"TIM2")
            if off21 >= 0:
                rgba21 = decode_tim2(dec21[off21:])
                swirl = np.ascontiguousarray(rgba21[292:398, 212:298])
                sh_y, sh_x = swirl.shape[:2]
                yy, xx = np.ogrid[:sh_y, :sh_x]
                mask = ((xx - sh_x * 0.5) ** 2 + (yy - sh_y * 0.5) ** 2) > (min(sh_x, sh_y) * 0.49) ** 2
                swirl[mask, 3] = 0
                assets["orb_swirl"] = _rgba_to_surface(swirl)
                assets["orb_dark"] = _rgba_to_surface(np.ascontiguousarray(rgba21[305:372, 330:399]))
                glow = np.ascontiguousarray(rgba21[292:385, 430:530])
                gh, gw = glow.shape[:2]
                gy, gx = np.ogrid[:gh, :gw]
                gmask = ((gx - gw * 0.5) ** 2 + (gy - gh * 0.5) ** 2) > (min(gw, gh) * 0.46) ** 2
                glow[gmask, 3] = 0
                assets["orb_glow"] = _rgba_to_surface(glow)
                aq21_crops = {
                    "cfg_voice": (0, 0, 72, 24),
                    "cfg_bgm": (72, 0, 136, 24),
                    "cfg_se": (0, 24, 40, 48),
                    "cfg_message": (40, 24, 144, 48),
                    "cfg_on": (96, 72, 136, 96),
                    "cfg_off": (96, 96, 144, 120),
                    "cfg_default": (0, 168, 96, 192),
                    "cfg_save": (152, 192, 216, 216),
                    "cfg_load": (216, 192, 280, 216),
                    "cfg_arrow_r": (112, 126, 125, 139),
                    "cfg_frame_l": (168, 264, 176, 288),
                    "cfg_frame_m": (176, 264, 200, 288),
                    "sl_blue_bar": (156, 0, 286, 25),
                    "sl_prologue": (296, 0, 426, 25),
                    "sl_epilogue": (432, 0, 562, 25),
                    "sl_arrow_up": (574, 27, 598, 51),
                    "sl_arrow_down": (599, 27, 624, 51),
                    "sl_file": (502, 104, 590, 128),
                    "sl_memo": (515, 130, 573, 146),
                    "sl_route_rate": (156, 130, 312, 156),
                    "sl_clear_cnt": (338, 130, 494, 156),
                    "sl_play_time": (208, 156, 364, 182),
                    "sl_cg_rate": (390, 156, 546, 182),
                    "bonus_complete": (524, 289, 640, 316),
                }
                for key, (x0, y0, x1, y1) in aq21_crops.items():
                    assets[key] = _rgba_to_surface(np.ascontiguousarray(rgba21[y0:y1, x0:x1]))
                if "cfg_frame_l" in assets:
                    assets["cfg_frame_r"] = pygame.transform.flip(assets["cfg_frame_l"], True, False)
        except Exception:
            pass
        if self._tonkin_splash_surf is not None:
            assets["tonkin_splash"] = self._tonkin_splash_surf
        else:
            try:
                dec25 = decompress_pfw3(self.data_arc.read_raw(25))
                off25 = dec25.find(b"TIM2")
                if off25 >= 0:
                    self._tonkin_splash_surf = _rgba_to_surface(decode_tim2(dec25[off25:]))
                    assets["tonkin_splash"] = self._tonkin_splash_surf
            except Exception:
                pass
        self._title_assets = assets
        return assets

    def get_nameplate(self, speaker_id: int) -> Optional[pygame.Surface]:
        """Return the official metallic-silver speaker nameplate surface from AQDATA[23]."""
        sid = speaker_id & 0x7F
        if sid <= 0 or sid not in SPEAKER_PLATES:
            return None
        if sid in self._nameplate_cache:
            return self._nameplate_cache[sid]
        if self._nameplate_sheet is None:
            try:
                dec23 = decompress_pfw3(self.data_arc.read_raw(23))
                t = dec23.find(b"TIM2")
                if t >= 0:
                    self._nameplate_sheet = decode_tim2(dec23[t:])
            except Exception:
                return None
        if self._nameplate_sheet is None:
            return None
        u, v, w, h = SPEAKER_PLATES[sid]
        crop = np.ascontiguousarray(self._nameplate_sheet[v : v + h, u : u + w]).astype(np.float32)
        # Keep the dark kanji strokes crisp and high-contrast when scaled
        lum = crop[:, :, :3].mean(axis=2)
        dark = lum < 120.0
        crop[dark, :3] *= 0.65
        surf = _rgba_to_surface(np.clip(crop, 0, 255).astype(np.uint8))
        # Apply PS2 rounded top corners (pill/tab shape) cleanly
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, w, h), border_top_left_radius=6, border_top_right_radius=6)
        surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self._nameplate_cache[sid] = surf
        return surf

    def _load_bg_rgba(self, bg_id: int) -> Optional[np.ndarray]:
        with self._asset_lock:
            if bg_id in self._bg_rgba_cache:
                return self._bg_rgba_cache[bg_id]
        if 0 <= bg_id < len(self.back_arc):
            rgba = decode_tim2(decompress_pfw3(self.back_arc.read_raw(bg_id)))
            with self._asset_lock:
                if len(self._bg_rgba_cache) > 16:
                    self._bg_rgba_cache.clear()
                self._bg_rgba_cache[bg_id] = rgba
            return rgba
        return None

    def get_bg_thumb(self, bg_id: Optional[int]) -> Optional[pygame.Surface]:
        """Return a cached 80x56 thumbnail surface for Save/Load slot cards."""
        if bg_id is None:
            return None
        if bg_id in self._bg_thumb_cache:
            return self._bg_thumb_cache[bg_id]
        rgba = self._load_bg_rgba(bg_id)
        if rgba is None:
            return None
        surf = _rgba_to_surface(rgba)
        thumb = pygame.transform.smoothscale(surf, (80, 56))
        if len(self._bg_thumb_cache) > 24:
            self._bg_thumb_cache.clear()
        self._bg_thumb_cache[bg_id] = thumb
        return thumb

    def get_save_thumb(
        self,
        bg_id: Optional[int],
        sprites: Optional[Dict[int, int]] = None,
        sprite_layers: Optional[Dict[int, int]] = None,
        grayscale: bool = False,
    ) -> Optional[pygame.Surface]:
        """Return a cached 80x56 composite thumbnail (BG + active sprites + grayscale) for Save/Load cards."""
        sp_dict = sprites or {}
        lay_dict = sprite_layers or {}
        if bg_id is None and not sp_dict:
            return None
        key = (
            bg_id,
            tuple(sorted((int(k), int(v), int(lay_dict.get(k, 0))) for k, v in sp_dict.items())),
            bool(grayscale),
        )
        if key in self._save_thumb_cache:
            return self._save_thumb_cache[key]
        comp = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)
        comp.fill((0, 0, 0, 255))
        if bg_id is not None:
            rgba = self._load_bg_rgba(bg_id)
            if rgba is not None:
                arr = _to_grayscale_rgba(rgba) if grayscale else rgba
                comp.blit(_rgba_to_surface(arr), (0, 0))
        for slot in sorted(sp_dict.keys(), key=lambda s: (lay_dict.get(s, 0), s)):
            csurf = self._load_char(sp_dict[slot])
            if csurf is not None:
                comp.blit(csurf, (SLOT_X_OFFSET.get(slot, 0), 0))
        thumb = pygame.transform.smoothscale(comp, (80, 56))
        if len(self._save_thumb_cache) > 48:
            self._save_thumb_cache.clear()
        self._save_thumb_cache[key] = thumb
        return thumb

    def _load_wipe_aqdata(self, idx: int) -> Optional[np.ndarray]:
        if idx < 4 or idx > 19:
            return None
        with self._asset_lock:
            if idx in self._wipe_cache:
                return self._wipe_cache[idx]
        try:
            mask = decode_wipe_mask(decompress_pfw3(self.data_arc.read_raw(idx)))
            with self._asset_lock:
                self._wipe_cache[idx] = mask
            return mask
        except Exception:
            return None

    def _load_wipe_mask(self, wipe_id: int) -> Optional[np.ndarray]:
        if wipe_id <= 0 or wipe_id == 0xFF:
            return None
        return self._load_wipe_aqdata(4 + (wipe_id - 1))

    def set_overlay(self, overlay_id: int) -> None:
        """SLPS_250.51 @ 0x134498: 0x54 preloads a secondary AQBACK image into VRAM slot 3 (not a persistent overlay)."""
        self.overlay_surf = None
        if overlay_id > 0:
            self._load_bg_rgba(overlay_id)

    def reset_transient_fx(self) -> None:
        """Clear all transient visual FX/overlays when loading a save, jumping, or starting a new game."""
        self.overlay_surf = None
        self.particle_mode = 0
        self.tint_color = None
        self.orb_fx_timer = 0.0
        self.ips_flash_timer = 0.0
        self.shake_timer = 0.0
        self._pending_wipe_aqdata = None
        self._hold_black = False
        self._ripples.clear()
        self.prev_bg_surf = None
        self.prev_bg_rgba = None
        self.bg_trans_alpha = 1.0
        self.active_wipe_mask = None
        self._wipe_cur_u16 = None
        self._wipe_prev_u16 = None
        self._wipe_mask_i16 = None

    def _load_char_rgba(self, char_id: int) -> Optional[np.ndarray]:
        with self._asset_lock:
            if char_id in self._char_rgba_cache:
                return self._char_rgba_cache[char_id]
        if 0 <= char_id < len(self.char_arc):
            rgba = decode_char_sprite(decompress_pfw3(self.char_arc.read_raw(char_id)))
            with self._asset_lock:
                if len(self._char_rgba_cache) > 64:
                    self._char_rgba_cache.clear()
                self._char_rgba_cache[char_id] = rgba
            return rgba
        return None

    def _load_char(self, char_id: int) -> Optional[pygame.Surface]:
        if char_id in self._char_cache:
            return self._char_cache[char_id]
        if self.upscaled_dir:
            for ext in (".webp", ".png"):
                p = self.upscaled_dir / "char" / f"{char_id:04d}{ext}"
                if p.is_file():
                    surf = pygame.image.load(str(p)).convert_alpha()
                    self._char_cache[char_id] = surf
                    return surf
        rgba = self._load_char_rgba(char_id)
        if rgba is not None:
            surf = _rgba_to_surface(rgba)
            if len(self._char_cache) > 64:
                self._char_cache.clear()
            self._char_cache[char_id] = surf
            return surf
        return None

    def prewarm_assets(self, bg_ids: List[int], char_ids: List[int], wipe_aq_idxs: List[int]) -> None:
        """Decode upcoming BG/char/wipe numpy arrays on a background thread."""
        for bid in bg_ids:
            self._load_bg_rgba(bid)
        for cid in char_ids:
            self._load_char_rgba(cid)
        for widx in wipe_aq_idxs:
            self._load_wipe_aqdata(widx)

    def _rebuild_bg_surface(self) -> None:
        if self.bg_rgba is None:
            return
        arr = _to_grayscale_rgba(self.bg_rgba) if self.grayscale_mode else self.bg_rgba
        self.bg_surf = _rgba_to_surface(arr)

    def set_bg(self, bg_id: int, instant: bool = False, wipe_id: int = 0, is_fx: bool = False) -> None:
        rgba = self._load_bg_rgba(bg_id)
        if rgba is None:
            return
        hidden_by_fade = self._hold_black or self.fade_alpha >= 0.90
        if is_fx:
            self.water_fx_mode = 0
            self._ripples.clear()
            self.particle_mode = 0
            self.overlay_surf = None
            self.tint_color = None
            if self._hold_black:
                # 0x58 0x03/0x04 cut to black before BG_LOAD_FX; keep black until 0x02/0x05 reveals it
                self._hold_black = False
                self.fade_color = (0, 0, 0)
                self.fade_alpha = 1.0
                self.fade_target = 1.0
            else:
                self.grayscale_mode = False
                self.fade_target = 0.0
                if self.fade_rate < 1.5:
                    self.fade_rate = 2.0
        elif self.fade_target >= 0.99 and not self._hold_black:
            self.fade_target = 0.0
            if self.fade_rate < 1.5:
                self.fade_rate = 2.0
        if bg_id != self.current_bg_id or (is_fx and hidden_by_fade):
            self.clear_chars()
        self.current_bg_id = bg_id
        arr = _to_grayscale_rgba(rgba) if self.grayscale_mode else rgba
        new_surf = _rgba_to_surface(arr)

        if instant or hidden_by_fade or self.bg_surf is None:
            self.bg_rgba = rgba
            self.prev_bg_rgba = None
            self.bg_surf = new_surf
            self.prev_bg_surf = None
            self.bg_trans_alpha = 1.0
            self.active_wipe_mask = None
            self._wipe_cur_u16 = None
            self._wipe_prev_u16 = None
            self._wipe_mask_i16 = None
            self._pending_wipe_aqdata = None
        else:
            self.prev_bg_rgba = self.bg_rgba
            self.prev_bg_surf = self.bg_surf
            self.bg_rgba = rgba
            self.bg_surf = new_surf
            self.bg_trans_alpha = 0.0
            mask = self._load_wipe_mask(wipe_id)
            if mask is None and self._pending_wipe_aqdata is not None:
                mask = self._load_wipe_aqdata(self._pending_wipe_aqdata)
            self._pending_wipe_aqdata = None
            self.active_wipe_mask = mask
            if mask is not None and self.prev_bg_rgba is not None:
                self._wipe_cur_u16 = arr.astype(np.uint16)
                self._wipe_prev_u16 = self.prev_bg_rgba.astype(np.uint16)
                self._wipe_mask_i16 = mask.astype(np.int16)
            else:
                self._wipe_cur_u16 = None
                self._wipe_prev_u16 = None
                self._wipe_mask_i16 = None

    def show_char(self, slot: int, char_id: int, instant: bool = False, speed: int = 0, layer: int = 0) -> None:
        surf = self._load_char(char_id)
        if surf is None:
            return
        old_id = self.sprites.get(slot)
        old_surf = self.sprite_surfs.get(slot)
        old_rgba = self.sprite_rgba.get(slot)
        new_rgba = self._load_char_rgba(char_id)
        self.sprites[slot] = char_id
        self.sprite_layers[slot] = layer
        self.sprite_surfs[slot] = surf
        if new_rgba is not None:
            self.sprite_rgba[slot] = new_rgba
        # Smooth ~11-frame (0.18s) crossfade at default speed=0; gentler for higher speed indices
        rate = 5.5 if speed == 0 else max(1.8, 5.2 - speed * 0.32)
        self.sprite_speed[slot] = rate
        if instant or (old_id == char_id and old_surf is not None):
            self.prev_sprite_surfs.pop(slot, None)
            self.prev_sprite_rgba.pop(slot, None)
            self._sprite_blend_box.pop(slot, None)
            self.sprite_alpha[slot] = 1.0
        else:
            if old_surf is not None:
                self.prev_sprite_surfs[slot] = old_surf
            self._sprite_blend_prep.pop(slot, None)
            if old_rgba is not None:
                self.prev_sprite_rgba[slot] = old_rgba
                if new_rgba is not None and old_rgba.shape == new_rgba.shape:
                    diff_m = np.any(old_rgba != new_rgba, axis=2)
                    ys = np.flatnonzero(diff_m.any(axis=1))
                    xs = np.flatnonzero(diff_m.any(axis=0))
                    if len(ys) and len(xs):
                        y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
                        self._sprite_blend_box[slot] = (y0, y1, x0, x1)
                        p_sub = old_rgba[y0:y1, x0:x1]
                        c_sub = new_rgba[y0:y1, x0:x1]
                        base_s = surf.copy()
                        base_s.fill((0, 0, 0, 0), pygame.Rect(x0, y0, x1 - x0, y1 - y0))
                        self._sprite_blend_prep[slot] = (
                            np.ascontiguousarray(p_sub[:, :, :3], dtype=np.uint16),
                            np.ascontiguousarray(c_sub[:, :, :3], dtype=np.uint16),
                            np.ascontiguousarray(p_sub[:, :, 3:4], dtype=np.uint16),
                            np.ascontiguousarray(c_sub[:, :, 3:4], dtype=np.uint16),
                            base_s,
                        )
                    else:
                        self.prev_sprite_surfs.pop(slot, None)
                        self.prev_sprite_rgba.pop(slot, None)
                        self.sprite_alpha[slot] = 1.0
                        return
            self.sprite_alpha[slot] = 0.0

    def hide_char(self, slot: int, instant: bool = False, speed: int = 0) -> None:
        self.sprites.pop(slot, None)
        self.prev_sprite_surfs.pop(slot, None)
        self.prev_sprite_rgba.pop(slot, None)
        self._sprite_blend_prep.pop(slot, None)
        if instant:
            self.sprite_layers.pop(slot, None)
            self.sprite_surfs.pop(slot, None)
            self.sprite_rgba.pop(slot, None)
            self.sprite_alpha.pop(slot, None)
            self.sprite_speed.pop(slot, None)
        elif slot in self.sprite_alpha:
            self.sprite_speed[slot] = 5.0 if speed == 0 else max(1.8, 4.8 - speed * 0.30)
            self.sprite_alpha[slot] = -1.0

    def trigger_ips_flash(self) -> None:
        """Trigger the OG cyan crystal/orb IPS flash (SLPS_250.51 @ 0x132f00: 32f in + 16f peak + 32f out)."""
        self.ips_flash_dur = 80.0 / 60.0
        self.ips_flash_timer = self.ips_flash_dur

    def clear_chars(self) -> None:
        self.sprites.clear()
        self.sprite_layers.clear()
        self.sprite_surfs.clear()
        self.prev_sprite_surfs.clear()
        self.sprite_rgba.clear()
        self.prev_sprite_rgba.clear()
        self._sprite_blend_box.clear()
        self._sprite_blend_prep.clear()
        self.sprite_alpha.clear()
        self.sprite_speed.clear()

    def trigger_screen_fx(self, fx_type: int, param: int, fast_pacing: bool = True) -> float:
        """Handle PS2 SCREEN_FX (0x58) commands reversed from SLPS_250.51 @ 0x001955a0.
        Returns blocking duration in seconds for full-screen fades/orbs (0.0 for non-blocking FX)."""
        frames = max(6, param if param > 0 else 30)
        if fast_pacing and frames > 30:
            frames = max(18, int(frames * 0.65))
        dur = frames / 60.0
        rate_per_sec = 60.0 / float(frames)

        if fx_type in (0x00, 0x01):  # Fade OUT to black (0x12dc80 flags=0x25 / 0x01)
            self._hold_black = False
            self.fade_color = (0, 0, 0)
            self.fade_target = 1.0
            self.fade_rate = rate_per_sec
            return dur
        elif fx_type == 0x02:  # Fade IN from black (0x12dc80 flags=0x03)
            self._hold_black = False
            self.fade_color = (0, 0, 0)
            if self.fade_alpha < 0.05:
                self.fade_alpha = 1.0
            self.fade_target = 0.0
            self.fade_rate = rate_per_sec
            return dur
        elif fx_type in (0x03, 0x04):  # Instant cut to black (0x12dec8 flags=0x25 / 0x01)
            self._hold_black = True
            self.fade_color = (0, 0, 0)
            self.fade_alpha = 1.0
            self.fade_target = 1.0
            self.water_fx_mode = 0
            self._ripples.clear()
            return 0.0
        elif fx_type == 0x05:  # Instant reveal from black (0x12dec8 flags=0x03)
            self._hold_black = False
            self.fade_color = (0, 0, 0)
            self.fade_alpha = 0.0
            self.fade_target = 0.0
            return 0.0
        elif fx_type == 0x06:  # Clear dim (0x12e428 mode 0)
            self.fade_color = (0, 0, 0)
            self.fade_target = 0.0
            self.fade_rate = rate_per_sec
        elif fx_type == 0x07:  # Dim screen (0x12e428 mode 0x80)
            self.fade_color = (0, 0, 0)
            self.fade_target = 0.5
            self.fade_rate = rate_per_sec
        elif fx_type == 0x08:  # Slow dim / fade to black (param = target alpha 0..0x80)
            self.fade_color = (0, 0, 0)
            self.fade_target = min(1.0, (param / 128.0) if param > 0 else 0.0)
            self.fade_rate = 0.22 if param >= 0x60 else 1.5
        elif fx_type == 0x09:  # Monochrome toggle (SLPS_250.51 @ 0x12ea78: param&0x7f==0 -> ON, !=0 -> OFF)
            want_gray = (param & 0x7F) == 0
            if self.grayscale_mode != want_gray:
                self.grayscale_mode = want_gray
                self._rebuild_bg_surface()
        elif fx_type == 0x0A:  # Sepia / flashback mode 2 toggle (SLPS_250.51 @ 0x12eac0)
            want_sepia = (param & 0x7F) == 0
            if want_sepia:
                self.grayscale_mode = True
                self.tint_color = (112, 72, 24, 58)
                self._rebuild_bg_surface()
            else:
                self.grayscale_mode = False
                self.tint_color = None
                self._rebuild_bg_surface()
        elif fx_type in (0x0B, 0x0C, 0x0D):  # Screen shake / impact
            dur = max(0.2, (param if param > 0 else 24) / 60.0)
            self.shake_dur = dur
            self.shake_timer = dur
            self.shake_amp = 7.0 if fx_type == 0x0C else 4.5
            if fx_type == 0x0D:
                self.fade_color = (255, 255, 255)
                self.fade_alpha = 0.55
                self.fade_target = 0.0
                self.fade_rate = 3.0
        elif fx_type == 0x0E:  # Silver-white fade OUT (0x12dc80 flags=0x15, color=0xc0c0c0)
            self._hold_black = False
            self.fade_color = (225, 225, 225)
            self.fade_target = 1.0
            self.fade_rate = rate_per_sec
            return dur
        elif fx_type == 0x0F:  # White flash
            self.fade_color = (255, 255, 255)
            self.fade_alpha = 0.85
            self.fade_target = 0.0
            self.fade_rate = 3.2
        elif fx_type == 0x10:  # Soft white pulse (0x12f808 mode 0x80)
            self.fade_color = (255, 255, 255)
            self.fade_alpha = 0.55
            self.fade_target = 0.0
            self.fade_rate = 2.6
        elif 0x11 <= fx_type <= 0x17:  # Wipe masks AQDATA[13..19] (SLPS_250.51 @ 0x195590)
            self._pending_wipe_aqdata = 13 + (fx_type - 0x11)
        elif 0x18 <= fx_type <= 0x1A:  # Wipe masks AQDATA[4..6]
            self._pending_wipe_aqdata = 4 + (fx_type - 0x18)
        elif fx_type == 0x1B:  # Particle overlay mode 4 (0x1328a0)
            self.particle_mode = 4
        elif fx_type == 0x1C:  # Focus vignette tint (0x1301b0)
            self.tint_color = (18, 28, 64, 52)
        elif fx_type == 0x1D:  # Mood tint pulse (0x130998)
            tints = [(255, 220, 180, 48), (160, 200, 255, 52), (240, 170, 200, 48), (0, 0, 0, 0)]
            c = tints[param % 4]
            self.tint_color = c if c[3] > 0 else None
        elif 0x1E <= fx_type <= 0x21:  # Wipe masks AQDATA[7..10]
            self._pending_wipe_aqdata = 7 + (fx_type - 0x1E)
        elif fx_type == 0x22:  # Fade IN from black (0x12dc80 mode 2)
            self.fade_color = (0, 0, 0)
            if self.fade_alpha < 0.05:
                self.fade_alpha = 1.0
            self.fade_target = 0.0
            self.fade_rate = rate_per_sec
            return dur
        elif fx_type == 0x23:  # Silver-gray fade (0x12dc80 mode 0x10)
            self.fade_color = (192, 192, 192)
            self.fade_target = 1.0 if param > 0 else 0.0
            self.fade_rate = rate_per_sec
        elif fx_type == 0x24:  # Clear pulse / fade in (0x12f808 mode 0x88)
            self.fade_target = 0.0
            self.fade_rate = 2.6
        elif fx_type == 0x25:  # Wipe mask AQDATA[11]
            self._pending_wipe_aqdata = 11
        elif fx_type == 0x28:  # Wipe mask AQDATA[12]
            self._pending_wipe_aqdata = 12
        elif fx_type == 0x29:  # Dim / restore (0x132cc8)
            self.fade_color = (0, 0, 0)
            self.fade_target = 0.0 if (param & 0x20) else 0.5
            self.fade_rate = rate_per_sec
        elif fx_type == 0x2A:  # Explicit no-op in SLPS_250.51 (0x00132e70)
            pass
        elif fx_type in (0x2B, 0x2C):  # Brief pale-blue flash (0x132470 / 0x132588)
            self.fade_color = (210, 235, 255)
            self.fade_alpha = 0.45
            self.fade_target = 0.0
            self.fade_rate = 2.8
        elif fx_type == 0x2D:  # Particle overlay mode 1 (0x1328a0)
            self.particle_mode = 1
        elif fx_type == 0x26:  # Pulsing glowing orb on pure black (1=red, 2=green)
            self.water_fx_mode = 0
            self._ripples.clear()
            if param == 1:
                self.fade_color = (0, 0, 0)
                self.fade_alpha = 1.0
                self.fade_target = 1.0
                self.orb_fx_color = (245, 25, 25)
                self.orb_fx_dur = 1.35
                self.orb_fx_timer = 1.35
                return 0.0
            elif param == 2:
                self.fade_color = (0, 0, 0)
                self.fade_alpha = 1.0
                self.fade_target = 1.0
                self.orb_fx_color = (25, 235, 45)
                self.orb_fx_dur = 1.65
                self.orb_fx_timer = 1.65
                return 1.65
            else:
                self.orb_fx_timer = 0.0
        elif fx_type == 0x27:  # Water ripple refraction on active BG
            if param == 0:
                self.orb_fx_timer = 0.0
                self.water_fx_mode = 1
                self.fade_alpha = 0.0
                self.fade_target = 0.0
                self._ripple_spawn = 0.0
            else:
                self.water_fx_mode = 0
                self._ripples.clear()
                if self.grayscale_mode:
                    self.grayscale_mode = False
                    self._rebuild_bg_surface()
        elif fx_type == 0x2E:  # Reset FX
            self.shake_timer = 0.0
            self.orb_fx_timer = 0.0
            self.water_fx_mode = 0
            self._ripples.clear()
            self._pending_wipe_aqdata = None
            self.particle_mode = 0
            self.overlay_surf = None
            self.tint_color = None
            self.fade_target = 0.0
            self.fade_rate = 4.0
        return 0.0

    def update(self, dt: float, fast_pacing: bool = True) -> None:
        step = dt * (4.0 if fast_pacing else 2.2)
        if self.bg_trans_alpha < 1.0:
            self.bg_trans_alpha = min(1.0, self.bg_trans_alpha + step)
            if self.bg_trans_alpha >= 1.0:
                self.prev_bg_surf = None
                self.prev_bg_rgba = None
                self.active_wipe_mask = None
                self._wipe_cur_u16 = None
                self._wipe_prev_u16 = None
                self._wipe_mask_i16 = None

        to_remove = []
        for slot, a in list(self.sprite_alpha.items()):
            sp_step = dt * self.sprite_speed.get(slot, step / max(dt, 1e-4))
            if slot not in self.sprites:
                if a < 0:
                    self.sprite_alpha[slot] = 0.92
                else:
                    na = a - sp_step
                    if na <= 0.0:
                        to_remove.append(slot)
                    else:
                        self.sprite_alpha[slot] = na
            elif a < 1.0:
                na = min(1.0, a + sp_step)
                self.sprite_alpha[slot] = na
                if na >= 1.0:
                    self.prev_sprite_surfs.pop(slot, None)
                    self.prev_sprite_rgba.pop(slot, None)
        for slot in to_remove:
            self.sprite_layers.pop(slot, None)
            self.sprite_surfs.pop(slot, None)
            self.prev_sprite_surfs.pop(slot, None)
            self.sprite_rgba.pop(slot, None)
            self.prev_sprite_rgba.pop(slot, None)
            self.sprite_alpha.pop(slot, None)
            self.sprite_speed.pop(slot, None)

        if self.fade_alpha < self.fade_target:
            self.fade_alpha = min(self.fade_target, self.fade_alpha + self.fade_rate * dt)
        elif self.fade_alpha > self.fade_target:
            self.fade_alpha = max(self.fade_target, self.fade_alpha - self.fade_rate * dt)

        if self.shake_timer > 0:
            self.shake_timer = max(0.0, self.shake_timer - dt)

        if self.orb_fx_timer > 0:
            self.orb_fx_timer = max(0.0, self.orb_fx_timer - dt)

        if self.ips_flash_timer > 0:
            self.ips_flash_timer = max(0.0, self.ips_flash_timer - dt)

        # Update dripping water / ripple FX
        if self.particle_mode > 0:
            self._particle_t += dt
        if self.water_fx_mode > 0:
            self._ripple_spawn -= dt
            if self._ripple_spawn <= 0:
                self._ripple_spawn = random.uniform(0.35, 0.75)
                self._ripples.append(
                    _Ripple(
                        x=random.uniform(90, BASE_W - 90),
                        y=random.uniform(70, BASE_H - 90),
                        age=0.0,
                        max_age=random.uniform(1.1, 1.6),
                        max_r=random.uniform(34, 62),
                    )
                )
            alive = []
            for r in self._ripples:
                r.age += dt
                if r.age < r.max_age:
                    alive.append(r)
            self._ripples = alive

    def _render_wipe_bg(self) -> None:
        if (
            self._wipe_mask_i16 is not None
            and self._wipe_prev_u16 is not None
            and self._wipe_cur_u16 is not None
        ):
            thresh_i = int(self.bg_trans_alpha * (255 + 36))
            w = np.clip((thresh_i - self._wipe_mask_i16) * 7, 0, 256).astype(np.uint16)[:, :, None]
            blended = ((self._wipe_cur_u16 * w + self._wipe_prev_u16 * (256 - w)) >> 8).astype(np.uint8)
            self.canvas.blit(_rgba_to_surface(blended), (0, 0))
        else:
            if self.prev_bg_surf is not None:
                self.canvas.blit(self.prev_bg_surf, (0, 0))
            if self.bg_surf is not None:
                tmp = self.bg_surf.copy()
                tmp.set_alpha(int(self.bg_trans_alpha * 255))
                self.canvas.blit(tmp, (0, 0))

    def render_to(self, target: pygame.Surface) -> pygame.Rect:
        """Render the 640x448 scene into target and return the scaled viewport Rect."""
        self.canvas.fill((0, 0, 0, 255))

        if self.prev_bg_surf is not None and self.bg_trans_alpha < 1.0:
            self._render_wipe_bg()
        elif self.bg_surf is not None:
            self.canvas.blit(self.bg_surf, (0, 0))

        if self.overlay_surf is not None:
            self.canvas.blit(self.overlay_surf, (0, 0))

        for slot in sorted(self.sprite_surfs.keys(), key=lambda s: (self.sprite_layers.get(s, 0), s)):
            surf = self.sprite_surfs[slot]
            x_off = SLOT_X_OFFSET.get(slot, 0)
            alpha = max(0.0, min(1.0, self.sprite_alpha.get(slot, 1.0)))
            prev_surf = self.prev_sprite_surfs.get(slot)
            prev_rgba = self.prev_sprite_rgba.get(slot)
            cur_rgba = self.sprite_rgba.get(slot)
            if (
                prev_rgba is not None
                and cur_rgba is not None
                and prev_rgba.shape == cur_rgba.shape
                and 0.0 < alpha < 0.99
            ):
                # Premultiplied-alpha crossfade cropped to changed diff bbox using pure uint16 math (zero ghosting)
                y0, y1, x0, x1 = self._sprite_blend_box.get(slot, (0, cur_rgba.shape[0], 0, cur_rgba.shape[1]))
                prep = self._sprite_blend_prep.get(slot)
                if prep is not None:
                    p_rgb, c_rgb, a0, a1, base_s = prep
                    if base_s is not None:
                        self.canvas.blit(base_s, (x_off, 0))
                else:
                    p_sub = prev_rgba[y0:y1, x0:x1]
                    c_sub = cur_rgba[y0:y1, x0:x1]
                    p_rgb = p_sub[:, :, :3].astype(np.uint16)
                    c_rgb = c_sub[:, :, :3].astype(np.uint16)
                    a0 = p_sub[:, :, 3:4].astype(np.uint16)
                    a1 = c_sub[:, :, 3:4].astype(np.uint16)
                t_i = max(1, min(255, int(alpha * 256)))
                inv = 256 - t_i
                w0 = (a0 * inv) >> 8
                w1 = (a1 * t_i) >> 8
                wsum = w0 + w1
                out = np.empty((y1 - y0, x1 - x0, 4), dtype=np.uint8)
                out[:, :, :3] = ((p_rgb * w0 + c_rgb * w1) // np.maximum(wsum, 1)).astype(np.uint8)
                out[:, :, 3] = wsum[:, :, 0].astype(np.uint8)
                self.canvas.blit(_rgba_to_surface(out), (x0 + x_off, y0))
            elif prev_surf is not None and alpha < 0.99:
                p_tmp = prev_surf.copy()
                p_tmp.set_alpha(int((1.0 - alpha) * 255))
                self.canvas.blit(p_tmp, (x_off, 0))
                if alpha > 0.0:
                    tmp = surf.copy()
                    tmp.set_alpha(int(alpha * 255))
                    self.canvas.blit(tmp, (x_off, 0))
            elif alpha >= 0.99:
                self.canvas.blit(surf, (x_off, 0))
            elif alpha > 0.0:
                tmp = surf.copy()
                tmp.set_alpha(int(alpha * 255))
                self.canvas.blit(tmp, (x_off, 0))

        # Draw refractive water ripple rings over the active underwater BG
        if self.water_fx_mode > 0 and self._ripples and self.bg_surf is not None:
            for r in self._ripples:
                t = r.age / r.max_age
                rad = max(4, int(r.max_r * t))
                fade = math.sin(t * math.pi)
                alpha = int(fade * 115)
                if alpha <= 2:
                    continue
                # Subtle refractive displacement: copy a small ring patch and shift it slightly
                box_r = rad + 6
                rx0 = max(0, int(r.x) - box_r)
                ry0 = max(0, int(r.y) - box_r)
                rx1 = min(BASE_W, int(r.x) + box_r)
                ry1 = min(BASE_H, int(r.y) + box_r)
                rw, rh = rx1 - rx0, ry1 - ry0
                if rw > 8 and rh > 8:
                    patch = pygame.Surface((rw, rh), pygame.SRCALPHA)
                    cx, cy = int(r.x) - rx0, int(r.y) - ry0
                    pygame.draw.circle(patch, (170, 220, 255, alpha), (cx, cy), rad, width=3)
                    if rad > 9:
                        pygame.draw.circle(patch, (220, 242, 255, alpha // 2), (cx, cy), rad - 5, width=2)
                    self.canvas.blit(patch, (rx0, ry0))

        if self.tint_color is not None and self.tint_color[3] > 0:
            tint = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)
            tint.fill(self.tint_color)
            self.canvas.blit(tint, (0, 0))

        if self.particle_mode > 0:
            p_layer = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)
            cnt = 18 if self.particle_mode == 4 else 10
            for i in range(cnt):
                seed = i * 2.39996
                px = int(((math.sin(seed * 3.7) * 0.5 + 0.5) * 0.92 + 0.04) * BASE_W + math.sin(self._particle_t * 0.8 + seed) * 16)
                py = int((self._particle_t * (22 + (i % 4) * 8) + i * 37) % (BASE_H + 20) - 10)
                rad = 2 + (i % 3)
                alpha = int((0.45 + 0.45 * math.sin(self._particle_t * 2.2 + seed)) * 160)
                pygame.draw.circle(p_layer, (235, 245, 255, max(10, alpha)), (px, py), rad)
            self.canvas.blit(p_layer, (0, 0))

        if self.fade_alpha > 0.01:
            overlay = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)
            overlay.fill((*self.fade_color, int(self.fade_alpha * 255)))
            self.canvas.blit(overlay, (0, 0))

        # Pulsing red/green prologue orb on black
        if self.orb_fx_timer > 0 and self.orb_fx_dur > 0:
            prog = 1.0 - (self.orb_fx_timer / self.orb_fx_dur)
            pulse = math.sin(min(1.0, prog) * math.pi)
            if self.orb_fx_color not in self._orb_glow_cache:
                sz = 160
                yy, xx = np.ogrid[:sz, :sz]
                dist2 = ((xx - sz * 0.5) ** 2 + (yy - sz * 0.5) ** 2) / (30.0 ** 2)
                glow_a = np.clip(np.exp(-dist2) * 255.0, 0, 255).astype(np.uint8)
                arr = np.zeros((sz, sz, 4), dtype=np.uint8)
                arr[:, :, 0] = self.orb_fx_color[0]
                arr[:, :, 1] = self.orb_fx_color[1]
                arr[:, :, 2] = self.orb_fx_color[2]
                arr[:, :, 3] = glow_a
                self._orb_glow_cache[self.orb_fx_color] = _rgba_to_surface(arr)
            orb_surf = self._orb_glow_cache[self.orb_fx_color].copy()
            orb_surf.set_alpha(int(max(0.0, min(1.0, pulse * 1.15)) * 255))
            self.canvas.blit(orb_surf, (BASE_W // 2 - 80, BASE_H // 2 - 80))

        # IPS cyan crystal/orb flash (SLPS_250.51 @ 0x132f00)
        if self.ips_flash_timer > 0 and self.ips_flash_dur > 0:
            elapsed = self.ips_flash_dur - self.ips_flash_timer
            t_in, t_peak = 32.0 / 60.0, 48.0 / 60.0
            if elapsed < t_in:
                p = elapsed / t_in
                orb_a = p
                scale = 0.35 + 0.65 * p
                flash_a = 0.0
            elif elapsed < t_peak:
                p = (elapsed - t_in) / (t_peak - t_in)
                orb_a = 1.0
                scale = 1.0 + 0.15 * p
                flash_a = 0.50 * p
            else:
                p = min(1.0, (elapsed - t_peak) / max(0.01, self.ips_flash_dur - t_peak))
                orb_a = 1.0 - p
                scale = 1.15 - 0.10 * p
                flash_a = 0.50 * (1.0 - p)
            if flash_a > 0.01:
                fl = pygame.Surface((BASE_W, BASE_H), pygame.SRCALPHA)
                fl.fill((210, 245, 255, int(flash_a * 255)))
                self.canvas.blit(fl, (0, 0))
            cyan_key = (80, 225, 255)
            if cyan_key not in self._orb_glow_cache:
                sz = 180
                yy, xx = np.ogrid[:sz, :sz]
                dist2 = ((xx - sz * 0.5) ** 2 + (yy - sz * 0.5) ** 2) / (34.0 ** 2)
                glow = np.exp(-dist2)
                core = np.exp(-dist2 * 4.5)
                arr = np.zeros((sz, sz, 4), dtype=np.uint8)
                arr[:, :, 0] = np.clip(80 + 175 * core, 0, 255).astype(np.uint8)
                arr[:, :, 1] = np.clip(225 + 30 * core, 0, 255).astype(np.uint8)
                arr[:, :, 2] = 255
                arr[:, :, 3] = np.clip(glow * 245.0, 0, 255).astype(np.uint8)
                self._orb_glow_cache[cyan_key] = _rgba_to_surface(arr)
            base_orb = self._orb_glow_cache[cyan_key]
            dsz = max(24, int(180 * scale))
            orb_s = pygame.transform.smoothscale(base_orb, (dsz, dsz))
            orb_s.set_alpha(int(max(0.0, min(1.0, orb_a)) * 255))
            self.canvas.blit(orb_s, (BASE_W // 2 - dsz // 2, BASE_H // 2 - dsz // 2))
            assets = self.get_title_assets()
            swirl = assets.get("orb_swirl")
            if isinstance(swirl, pygame.Surface):
                ssz = max(18, int(92 * scale))
                sw = pygame.transform.smoothscale(swirl, (ssz, ssz))
                sw.set_alpha(int(max(0.0, min(1.0, orb_a * 0.85)) * 255))
                self.canvas.blit(sw, (BASE_W // 2 - ssz // 2, BASE_H // 2 - ssz // 2))

        vp = self.get_viewport_rect(target.get_size())
        target.fill((0, 0, 0))
        scaled = pygame.transform.smoothscale(self.canvas, (vp.w, vp.h))
        dx, dy = 0, 0
        if self.shake_timer > 0 and self.shake_dur > 0:
            frac = self.shake_timer / self.shake_dur
            amp = self.shake_amp * frac * (vp.w / BASE_W)
            dx = int(round(math.sin(self.shake_timer * 65.0) * amp))
            dy = int(round(math.cos(self.shake_timer * 52.0) * amp * 0.6))
        target.blit(scaled, (vp.x + dx, vp.y + dy))
        return vp
