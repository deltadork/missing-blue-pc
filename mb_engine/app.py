"""Main application shell and runtime loop for Missing Blue PC Port."""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
import pygame

from .audio_player import MIXER_RATE, AudioEngine
from .bonus import BonusIndex, ROUTE_AQDATA_TABLE, build_bonus_index, get_ending_pack, load_ending_slides
from .clipboard import copy_text
from .flowchart import FlowchartAssets, FlowchartViewer, build_flowchart_data
from .iso import MissingBlueIso, find_iso
from .lzss import decompress_pfw3
from .script import FIXED_ARG_SIZES
from .saves import (
    SaveState,
    Settings,
    StatsData,
    capture_save,
    list_saves,
    load_read_lines,
    load_settings,
    load_stats,
    read_save,
    save_read_lines,
    save_settings,
    save_stats,
    write_save,
)
from .scene import SceneCompositor
from .textcodec import Ps2BitmapFont
from .ui import BacklogEntry, UIOverlay
from .video import iter_mpeg2_frames
from .vm import ScriptVM


@dataclass
class StepSnapshot:
    script_id: int
    pc: int
    flags: int
    call_stack: List[int]
    ram: bytes
    bg_id: Optional[int]
    sprites: Dict[int, int]
    sprite_layers: Dict[int, int]
    bgm_id: Optional[int]
    text: str
    voice_id: Optional[int]
    speaker_id: int
    textbox_mode: int
    pending_clear: bool
    pending_newline: bool
    grayscale: bool
    water_fx: int
    tint_color: Optional[Tuple[int, int, int, int]]
    particle_mode: int
    ips_armed: bool
    in_ips_callback: bool
    callback_pc: Optional[int]


class MissingBlueApp:
    """Runs the Missing Blue engine loop from the ISO (Opening -> Title -> Gameplay)."""

    def __init__(self, iso_path: Optional[str | Path] = None, skip_opening: bool = False):
        self.iso_path = find_iso(iso_path)
        self.iso = MissingBlueIso(self.iso_path)
        self.settings: Settings = load_settings()
        if self.settings.iso_path != str(self.iso_path):
            self.settings.iso_path = str(self.iso_path)
            save_settings(self.settings)

        pygame.mixer.pre_init(frequency=MIXER_RATE, size=-16, channels=2, buffer=1024)
        pygame.init()
        pygame.display.set_caption("Missing Blue — PC Port")

        self.windowed_size = (960, 720)
        flags = pygame.RESIZABLE | (pygame.FULLSCREEN if self.settings.fullscreen else 0)
        if self.settings.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), flags)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, flags)

        self.exe_arc = self.iso.open_archive("AQEXE.PFW")
        self.data_arc = self.iso.open_archive("AQDATA.PFW")
        self.back_arc = self.iso.open_archive("AQBACK.PFW")
        self.char_arc = self.iso.open_archive("AQCHAR.PFW")
        self.bgm_arc = self.iso.open_archive("AQBGM.PFW")
        self.pcm_arc = self.iso.open_archive("AQPCM.PFW")
        self.mvp_arc = self.iso.open_archive("AQMVP.PFW")

        upscaled_dir = Path(__file__).resolve().parent.parent / "data" / "upscaled"
        self.scene = SceneCompositor(
            self.back_arc,
            self.char_arc,
            self.data_arc,
            upscaled_dir=upscaled_dir if upscaled_dir.is_dir() else None,
        )
        self.audio = AudioEngine(self.pcm_arc, self.bgm_arc)
        self.audio.set_volumes(self.settings.bgm_volume, self.settings.voice_volume, self.settings.sfx_volume)
        ps2_font: Optional[Ps2BitmapFont] = None
        try:
            ps2_font = Ps2BitmapFont(decompress_pfw3(self.data_arc.read_raw(1)), glyph_size=26)
        except Exception:
            pass
        self.ui = UIOverlay(self.settings, ps2_font=ps2_font)

        self.vm = ScriptVM()
        self.read_lines = load_read_lines()
        self.stats: StatsData = load_stats()
        self._cg_thumbs: Dict[int, Optional[pygame.Surface]] = {}
        self._cg_full_surf: Optional[pygame.Surface] = None
        self._cg_full_id: Optional[int] = None

        self.current_text: str = ""
        self.speaker_id: int = 0
        self.textbox_mode: int = 0
        self.visible_chars: int = 0
        self.char_accum: float = 0.0
        self.waiting_click: bool = False
        self.ips_ready: bool = False
        self.pending_newline: bool = False
        self.pending_clear: bool = False
        self.wait_timer: float = 0.0
        self.wait_skippable: bool = True

        self.active_choices: Optional[List[Tuple[int, str]]] = None
        self.choice_cursor: int = 0

        self.auto_mode: bool = False
        self.auto_timer: float = 0.0
        self.skip_toggle: bool = False
        self.skip_timer: float = 0.0
        self.current_line_read: bool = False
        self._dragging_opt_bar: Optional[int] = None

        self.last_voice_id: Optional[int] = None
        self.current_bgm_id: Optional[int] = None
        self._preloaded_bg_id: Optional[int] = None
        self.backlog: List[BacklogEntry] = []
        self.history: List[StepSnapshot] = []
        self._hooked_for_line: bool = False

        # Opening movie state
        self._op_gen: Optional[Iterator[Tuple[float, np.ndarray]]] = None
        self._op_start_t: float = 0.0
        self._op_next_frame: Optional[Tuple[float, np.ndarray]] = None
        self._op_surf: Optional[pygame.Surface] = None
        self._op_return_bonus: bool = False
        self._ed_slides: List[pygame.Surface] = []
        self._ed_start_t: float = 0.0
        self._ed_total_s: float = 135.0
        self._ed_return_bonus: bool = False

        self.running: bool = True
        self._title_fade_t: float = 0.0
        self._tonkin_t: float = 0.0
        self._saves_cache: Optional[List[Optional[SaveState]]] = None
        self._flowchart_viewer: Optional[FlowchartViewer] = None
        self.player_surname: str = "牧村"
        self.player_given: str = "功司"
        self.name_field: int = 0
        self.use_system_data: bool = True
        self._sysdata_fade_t: float = 0.0
        self._newgame_fade_t: Optional[float] = None
        self._prewarm_pool = ThreadPoolExecutor(max_workers=1)
        self._flowchart_data_future = None
        self._bonus_index: Optional[BonusIndex] = None
        self._bonus_index_future = None
        if skip_opening:
            self._enter_title(play_intro=True)
        else:
            self.audio.prewarm_bgm(1)
            self._prewarm_pool.submit(self.scene.get_title_assets)
            self._start_tonkin_splash()

    def _start_tonkin_splash(self) -> None:
        self._stop_opening_movie()
        self.ui.mode = "tonkin_splash"
        self._tonkin_t = 0.0

    def _get_bonus_index(self) -> BonusIndex:
        if self._bonus_index is None:
            self._bonus_index = (
                self._bonus_index_future.result()
                if self._bonus_index_future is not None
                else build_bonus_index(self.exe_arc)
            )
        return self._bonus_index

    def _start_opening_movie(self, return_to_bonus: bool = False) -> None:
        self._stop_opening_movie()
        self._stop_ending_movie()
        self.audio.stop_bgm()
        self.audio.stop_voice()
        self._op_return_bonus = return_to_bonus
        self.ui.mode = "opening"
        try:
            off0 = self.mvp_arc.entry_byte_offset(0)
            sz0 = self.mvp_arc.entries[0].size
            self._op_gen = iter_mpeg2_frames(str(self.iso_path), off0, sz0)
            self._op_next_frame = next(self._op_gen, None)
            if len(self.mvp_arc) > 10:
                self.audio.play_raw_stereo_pcm(self.mvp_arc.read_raw(10))
            self._op_start_t = time.perf_counter()
        except Exception:
            self._finish_opening_movie()

    def _finish_opening_movie(self) -> None:
        ret_bonus = self._op_return_bonus
        self._op_return_bonus = False
        self._stop_opening_movie()
        if ret_bonus:
            self.audio.play_bgm(1, fade_ms=300)
            self.ui.mode = "bonus"
            self.ui.bonus_submode = "movie"
        else:
            self._enter_title(play_intro=True)

    def _start_ending_movie(self, aqdata_idx: int, mvp_audio_idx: int, return_to_bonus: bool = False) -> None:
        self._stop_opening_movie()
        self._stop_ending_movie()
        self.audio.stop_bgm()
        self.audio.stop_voice()
        self._ed_return_bonus = return_to_bonus
        self._ed_slides = load_ending_slides(self.data_arc, aqdata_idx)
        if not self._ed_slides:
            self._finish_ending_movie()
            return
        self._ed_total_s = 135.0
        if 0 <= mvp_audio_idx < len(self.mvp_arc):
            raw_pcm = self.mvp_arc.read_raw(mvp_audio_idx)
            # 44100/48000 Hz 16-bit stereo PCM (~176400 bytes/sec)
            self._ed_total_s = max(20.0, min(145.0, len(raw_pcm) / 176400.0))
            self.audio.play_raw_stereo_pcm(raw_pcm)
        self._ed_start_t = time.perf_counter()
        self.ui.mode = "ending_movie"

    def _stop_ending_movie(self) -> None:
        self._ed_slides = []
        self.audio.stop_bgm()

    def _finish_ending_movie(self) -> None:
        ret_bonus = self._ed_return_bonus
        self._ed_return_bonus = False
        self._stop_ending_movie()
        if ret_bonus:
            self.audio.play_bgm(1, fade_ms=300)
            self.ui.mode = "bonus"
            self.ui.bonus_submode = "movie"
        else:
            self._enter_title()

    def _stop_opening_movie(self) -> None:
        if self._op_gen is not None:
            try:
                self._op_gen.close()
            except Exception:
                pass
            self._op_gen = None
        self._op_next_frame = None
        self._op_surf = None
        self.audio.stop_bgm()

    def _enter_title(self, play_intro: bool = False) -> None:
        self._stop_opening_movie()
        self.ui.title_cursor = 0
        self.ui.title_ripple_t = 0.0
        self._title_fade_t = 0.0
        self.audio.play_bgm(1, fade_ms=300)
        self.ui.mode = "title"

    def _prewarm_upcoming(self) -> None:
        code = self.vm.code
        pc = self.vm.pc
        n = min(len(code), pc + 1400)
        bgs: List[int] = []
        chars: List[int] = []
        wipes: List[int] = []
        pcms: List[int] = []
        bgms: List[int] = []
        hops = 0
        while pc < n and hops < 220:
            hops += 1
            op = code[pc]
            pc += 1
            if op == 0x19 and pc + 3 <= len(code):
                pc = int.from_bytes(code[pc : pc + 3], "little")
                n = min(len(code), pc + 960)
                continue
            if op in (0x20, 0x21, 0x22, 0x23, 0x2F, 0x44):
                break
            if op == 0x31:
                while pc < n and code[pc] != 0:
                    pc += 2
                pc += 1
                continue
            sz = FIXED_ARG_SIZES.get(op)
            if sz is None or pc + sz > len(code):
                break
            if op in (0x50, 0x51):
                bgs.append(int.from_bytes(code[pc : pc + 2], "little") & 0x0FFF)
            elif op == 0x55:
                chars.append(int.from_bytes(code[pc : pc + 2], "little") & 0x0FFF)
            elif op in (0x60, 0x61):
                bgms.append(code[pc] & 0x7F)
            elif op == 0x65:
                pcms.append(int.from_bytes(code[pc : pc + 2], "little"))
            elif op == 0x64:
                pcms.append(code[pc])
            elif op == 0x58:
                fx = code[pc]
                if 0x11 <= fx <= 0x17:
                    wipes.append(13 + (fx - 0x11))
                elif 0x18 <= fx <= 0x1A:
                    wipes.append(4 + (fx - 0x18))
                elif 0x1E <= fx <= 0x21:
                    wipes.append(7 + (fx - 0x1E))
                elif fx == 0x25:
                    wipes.append(11)
                elif fx == 0x28:
                    wipes.append(12)
            pc += sz
        for bid in bgms:
            self.audio.preload_bgm(bid)
        if bgs or chars or wipes or pcms:
            def _job() -> None:
                self.scene.prewarm_assets(bgs, chars, wipes)
                self.audio.prewarm_pcm(pcms)
            self._prewarm_pool.submit(_job)

    def _begin_new_game_fade(self) -> None:
        if self._newgame_fade_t is None:
            self._newgame_fade_t = 0.0
            self.audio.stop_bgm(fade_ms=350)

    def _write_bitmask_to_ram(self, base: int, max_bytes: int, bits: List[int]) -> None:
        max_bits = max_bytes * 8
        for bit in bits:
            if 0 <= bit < max_bits:
                self.vm.ram[base + (bit >> 3)] |= 1 << (bit & 7)

    def _read_bitmask_from_ram(self, base: int, num_bytes: int) -> Set[int]:
        out: Set[int] = set()
        for byte_i in range(num_bytes):
            b = self.vm.ram[base + byte_i]
            if b:
                for bit in range(8):
                    if b & (1 << bit):
                        out.add(byte_i * 8 + bit)
        return out

    def _sync_system_data_from_ram(self) -> None:
        """Merge current playthrough scene/block/ending/CG bitmasks into persistent StatsData."""
        changed = False
        cur_scenes = self._read_bitmask_from_ram(0x01E0, 0x1B0)
        if cur_scenes:
            merged = set(self.stats.seen_scenes) | cur_scenes
            if len(merged) > len(self.stats.seen_scenes):
                self.stats.seen_scenes = sorted(merged)
                changed = True
        cur_blocks = self._read_bitmask_from_ram(0x03A0, 0x10)
        if cur_blocks:
            merged = set(self.stats.seen_blocks) | cur_blocks
            if len(merged) > len(self.stats.seen_blocks):
                self.stats.seen_blocks = sorted(merged)
                changed = True
        cur_endings = self._read_bitmask_from_ram(0x01C0, 0x08)
        if cur_endings:
            merged = set(self.stats.cleared_endings) | cur_endings
            if len(merged) > len(self.stats.cleared_endings):
                self.stats.cleared_endings = sorted(merged)
                changed = True
        cur_cgs = self._read_bitmask_from_ram(0x01C8, 0x18)
        if cur_cgs:
            merged = set(self.stats.seen_cgs) | cur_cgs
            if len(merged) > len(self.stats.seen_cgs):
                self.stats.seen_cgs = sorted(merged)
                changed = True
        if changed:
            save_stats(self.stats)

    def _start_new_game(self) -> None:
        self._newgame_fade_t = None
        self.audio.stop_bgm()
        self.audio.stop_voice()
        self.scene.clear_chars()
        self.scene.reset_transient_fx()
        self.scene.grayscale_mode = False
        self.scene.water_fx_mode = 0
        self.scene.fade_alpha = 0.0
        self.scene.fade_target = 0.0
        self.current_text = ""
        self.speaker_id = 0
        self.textbox_mode = 0
        self.visible_chars = 0
        self.waiting_click = False
        self.ips_ready = False
        self.active_choices = None
        self.wait_timer = 0.0
        self.backlog.clear()
        self.history.clear()
        self.vm.ram[:] = b"\x00" * len(self.vm.ram)
        self.vm.flags = 0
        # Populate persistent System Data regions (SLPS_250.51 @ 0x138e60) when enabled in sysdata_prompt
        if self.use_system_data:
            self._write_bitmask_to_ram(0x0000, 0x1B0, self.stats.seen_scenes)
            self._write_bitmask_to_ram(0x01B0, 0x10, self.stats.seen_blocks)
            self._write_bitmask_to_ram(0x01C0, 0x08, self.stats.cleared_endings)
            self._write_bitmask_to_ram(0x01C8, 0x18, self.stats.seen_cgs)
        self.ui.textbox_anim = 0.02
        self.ui.mode = "adv"
        self._load_script(0)
        self._advance_vm()

    def _load_script(self, script_id: int) -> None:
        if 0 <= script_id < len(self.exe_arc):
            code = decompress_pfw3(self.exe_arc.read_raw(script_id))
            self.vm.load_script(script_id, code)
            if script_id not in self.stats.seen_scripts:
                self.stats.seen_scripts.append(script_id)

    def _toggle_fullscreen(self) -> None:
        self.settings.fullscreen = not self.settings.fullscreen
        save_settings(self.settings)
        if self.settings.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.RESIZABLE)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)

    def _push_history(self) -> None:
        snap = StepSnapshot(
            script_id=self.vm.script_id,
            pc=self.vm.pc,
            flags=self.vm.flags,
            call_stack=list(self.vm.call_stack),
            ram=bytes(self.vm.ram),
            bg_id=self.scene.current_bg_id,
            sprites=dict(self.scene.sprites),
            sprite_layers=dict(self.scene.sprite_layers),
            bgm_id=self.current_bgm_id,
            text=self.current_text,
            voice_id=self.last_voice_id,
            speaker_id=self.speaker_id,
            textbox_mode=self.textbox_mode,
            pending_clear=self.pending_clear,
            pending_newline=self.pending_newline,
            grayscale=self.scene.grayscale_mode,
            water_fx=self.scene.water_fx_mode,
            tint_color=self.scene.tint_color,
            particle_mode=self.scene.particle_mode,
            ips_armed=self.vm.ips_armed,
            in_ips_callback=self.vm.in_ips_callback,
            callback_pc=self.vm.callback_pc,
        )
        self.history.append(snap)
        if len(self.history) > 60:
            self.history.pop(0)

    def _step_back_one(self) -> None:
        if len(self.history) < 2:
            return
        self.history.pop()
        prev = self.history[-1]
        if prev.script_id != self.vm.script_id:
            self._load_script(prev.script_id)
        self.vm.pc = prev.pc
        self.vm.flags = prev.flags
        self.vm.call_stack = list(prev.call_stack)
        self.vm.ips_armed = prev.ips_armed
        self.vm.in_ips_callback = prev.in_ips_callback
        self.vm.callback_pc = prev.callback_pc
        self.vm.ram[:] = prev.ram
        self.ips_ready = bool(self.vm.ips_armed and self.vm.callback_pc is not None and not self.vm.in_ips_callback)
        self.scene.reset_transient_fx()
        self.scene.grayscale_mode = prev.grayscale
        self.scene.water_fx_mode = prev.water_fx
        self.scene.tint_color = prev.tint_color
        self.scene.particle_mode = prev.particle_mode
        if prev.bg_id is not None:
            self.scene.set_bg(prev.bg_id, instant=True)
        self.scene.clear_chars()
        for slot, cid in prev.sprites.items():
            self.scene.show_char(slot, cid, instant=True, layer=prev.sprite_layers.get(slot, 0))
        if prev.bgm_id is not None and prev.bgm_id != self.current_bgm_id:
            self.current_bgm_id = prev.bgm_id
            self.audio.play_bgm(prev.bgm_id)
        self.speaker_id = prev.speaker_id
        self.textbox_mode = prev.textbox_mode
        self.ui.textbox_visible = bool(self.textbox_mode > 0)
        self.pending_clear = prev.pending_clear
        self.pending_newline = prev.pending_newline
        self.current_text = prev.text
        self.visible_chars = len(prev.text)
        self.waiting_click = True
        self.active_choices = None
        if prev.voice_id is not None:
            self.audio.play_voice(prev.voice_id)

    def _quicksave(self, slot: int = 0) -> None:
        self._sync_system_data_from_ram()
        st = capture_save(
            slot=slot,
            vm=self.vm,
            bg_id=self.scene.current_bg_id,
            sprites=self.scene.sprites,
            bgm_id=self.current_bgm_id,
            preview_text=self.current_text,
            speaker_id=self.speaker_id,
            textbox_mode=self.textbox_mode,
            grayscale=self.scene.grayscale_mode,
            water_fx=self.scene.water_fx_mode,
            pending_clear=self.pending_clear,
            pending_newline=self.pending_newline,
            sprite_layers=self.scene.sprite_layers,
            tint_color=self.scene.tint_color,
            particle_mode=self.scene.particle_mode,
        )
        write_save(st)
        save_read_lines(self.read_lines)
        if self._saves_cache is not None and 0 <= slot < len(self._saves_cache):
            self._saves_cache[slot] = st
        self.ui.notify("クイックセーブしました" if slot == 0 else f"File {slot:02d} にセーブしました")

    def _get_saves_cached(self) -> List[Optional[SaveState]]:
        if self._saves_cache is None:
            self._saves_cache = list_saves(101)
        return self._saves_cache

    def _sync_save_scroll(self) -> None:
        if self.ui.save_cursor < self.ui.save_scroll:
            self.ui.save_scroll = self.ui.save_cursor
        elif self.ui.save_cursor >= self.ui.save_scroll + 5:
            self.ui.save_scroll = self.ui.save_cursor - 4
        self.ui.save_scroll = max(0, min(96, self.ui.save_scroll))

    def _quickload(self, slot: int = 0) -> bool:
        st = read_save(slot)
        if st is None:
            self.ui.notify("セーブデータがありません")
            return False
        self._apply_save(st)
        self.ui.notify("クイックロードしました" if slot == 0 else f"Slot {slot:02d} をロードしました")
        return True

    def _handle_save_load_slot(self, slot: int) -> None:
        existing = read_save(slot)
        if self.ui.mode == "save":
            if existing is None:
                self._quicksave(slot)
            else:
                self.ui.save_confirm_slot = slot
                self.ui.save_confirm_cursor = 1
        elif self.ui.mode == "load":
            if existing is None:
                self.ui.notify("セーブデータがありません")
            else:
                self.ui.save_confirm_slot = slot
                self.ui.save_confirm_cursor = 0

    def _confirm_save_load(self, accepted: bool) -> None:
        slot = self.ui.save_confirm_slot
        self.ui.save_confirm_slot = None
        if not accepted or slot is None:
            self.audio.play_ui_sfx("cancel")
            return
        self.audio.play_ui_sfx("confirm")
        if self.ui.mode == "save":
            self._quicksave(slot)
        else:
            self._quickload(slot)

    def _apply_save(self, st: SaveState) -> None:
        self._load_script(st.script_id)
        self.vm.pc = st.pc
        self.vm.flags = st.flags
        self.vm.call_stack = list(st.call_stack)
        self.vm.ips_armed = bool(st.ips_armed)
        self.vm.in_ips_callback = bool(st.in_ips_callback)
        self.vm.callback_pc = st.callback_pc
        self.vm.ram[:] = base64.b64decode(st.ram_b64)
        self.ips_ready = bool(self.vm.ips_armed and self.vm.callback_pc is not None and not self.vm.in_ips_callback)
        self.scene.clear_chars()
        self.scene.reset_transient_fx()
        self.scene.grayscale_mode = st.grayscale
        self.scene.water_fx_mode = st.water_fx
        self.scene.tint_color = tuple(st.tint_color) if st.tint_color is not None and len(st.tint_color) == 4 else None
        self.scene.particle_mode = int(st.particle_mode)
        self.scene.fade_alpha = 0.0
        self.scene.fade_target = 0.0
        if st.bg_id is not None:
            self.scene.set_bg(st.bg_id, instant=True)
        for slot, cid in st.sprites.items():
            self.scene.show_char(slot, cid, instant=True, layer=st.sprite_layers.get(slot, 0))
        if st.bgm_id is not None:
            self.current_bgm_id = st.bgm_id
            self.audio.play_bgm(st.bgm_id)
        else:
            self.audio.stop_bgm()
        self.speaker_id = st.speaker_id
        self.current_text = st.full_text or st.preview_text
        self.visible_chars = len(self.current_text)
        self.waiting_click = bool(self.current_text)
        self.pending_clear = bool(st.pending_clear)
        self.pending_newline = bool(st.pending_newline)
        self.textbox_mode = st.textbox_mode if st.textbox_mode > 0 else (1 if self.current_text else 0)
        self.ui.textbox_visible = bool(self.textbox_mode > 0)
        self.ui.textbox_open_t = 0.0
        self.ui.hidden = False
        self.active_choices = None
        self.wait_timer = 0.0
        self.skip_toggle = False
        self.current_line_read = (self.vm.script_id, self.vm.pc) in self.read_lines if self.waiting_click else False
        self._hooked_for_line = True
        self.ui.mode = "adv"
        if not self.waiting_click:
            self._advance_vm()

    def _advance_vm(self) -> None:
        while self.running and not self.waiting_click and self.active_choices is None and self.wait_timer <= 0:
            ev = self.vm.step_until_event()
            if ev is None:
                break
            k = ev.kind
            p = ev.params

            if k == "halt":
                self.stats.clears += 1
                save_stats(self.stats)
                self.ui.notify("タイトルへ戻ります")
                self._enter_title()
                break
            elif k == "text":
                txt = p["text"]
                if self.pending_clear:
                    self.current_text = ""
                    self.visible_chars = 0
                    self.pending_clear = False
                elif self.pending_newline and self.current_text:
                    self.current_text += "\n"
                    self.pending_newline = False
                self.current_text += txt
                self._hooked_for_line = False
                if self.settings.text_speed_cps == 0:
                    self.visible_chars = len(self.current_text)
            elif k == "text_newline":
                self.current_text += "\n"
            elif k == "text_clear":
                self.current_text = ""
                self.visible_chars = 0
            elif k == "wait_click":
                self.waiting_click = True
                self.ips_ready = bool(p.get("ips_ready", False))
                self.pending_newline = bool(p.get("newline"))
                self.pending_clear = bool(p.get("clear"))
                self.auto_timer = 0.0
                line_key = (self.vm.script_id, self.vm.pc)
                was_read = line_key in self.read_lines
                self.current_line_read = was_read
                if self.current_text:
                    self.backlog.append(BacklogEntry(self.current_text, self.last_voice_id))
                    if len(self.backlog) > 200:
                        self.backlog.pop(0)
                if self.skip_toggle and self.settings.skip_read_only and not was_read and not self._is_force_skipping():
                    self.skip_toggle = False
                    self.skip_timer = 0.0
                    if self.last_voice_id is not None:
                        self.audio.play_voice(self.last_voice_id)
                self._push_history()
                self._prewarm_upcoming()
            elif k == "ips_arm":
                self.scene.trigger_ips_flash()
                if not self._is_skipping():
                    self.audio.play_sfx(7)
                continue
            elif k == "choice_wait":
                self.active_choices = p["choices"]
                self.choice_cursor = 0
                self.auto_mode = False
                if self.settings.skip_stop_on_choice:
                    self.skip_toggle = False
                self._prewarm_upcoming()
            elif k == "wait":
                if self._is_skipping():
                    continue
                frames = int(p.get("frames", 0))
                scale = 0.65 if (self.settings.fast_pacing and frames > 30) else 1.0
                dur = (frames / 60.0) * scale
                is_black = (
                    self.scene.fade_target >= 0.95
                    or self.scene.fade_alpha >= 0.95
                    or self.scene.bg_surf is None
                    or self.scene.current_bg_id in (None, 0)
                )
                if self.settings.fast_pacing:
                    if is_black and frames > 45:
                        dur = min(dur, 0.55)
                    elif frames > 90:
                        dur = min(dur, 1.1)
                elif frames > 180:
                    dur = min(dur, 2.5)
                self.wait_timer = dur
                self.wait_skippable = bool(p.get("skippable", True))
            elif k == "bg_load":
                bg_id = p["bg_id"]
                is_fx = p.get("mode") is not None
                if not is_fx:
                    # SLPS_250.51 @ 0x134390: 0x50 BG_LOAD preloads into VRAM slot 2 without displaying yet
                    self._preloaded_bg_id = bg_id if bg_id > 0 else None
                    if bg_id > 0:
                        self.scene._load_bg_rgba(bg_id)
                    continue
                self._preloaded_bg_id = None
                if bg_id not in self.stats.seen_bgs:
                    self.stats.seen_bgs.append(bg_id)
                self.scene.set_bg(
                    bg_id,
                    instant=self._is_skipping(),
                    wipe_id=p.get("wipe_id", 0),
                    is_fx=True,
                )
            elif k == "bg_mode":
                if self._preloaded_bg_id is not None:
                    bg_id = self._preloaded_bg_id
                    self._preloaded_bg_id = None
                    if bg_id not in self.stats.seen_bgs:
                        self.stats.seen_bgs.append(bg_id)
                    self.scene.set_bg(bg_id, instant=self._is_skipping(), wipe_id=self.vm.wipe_id, is_fx=False)
                continue
            elif k == "char_show":
                # Character appearing in a normal scene clears monochrome flashback
                if self.scene.grayscale_mode:
                    self.scene.grayscale_mode = False
                    self.scene._rebuild_bg_surface()
                for sp in p["sprites"]:
                    self.scene.show_char(
                        sp["slot"],
                        sp["char_id"],
                        instant=self._is_skipping(),
                        speed=int(p.get("speed", 0)),
                        layer=int(sp.get("layer", 0)),
                    )
            elif k == "char_hide":
                for sl in p["slots"]:
                    self.scene.hide_char(sl, instant=self._is_skipping(), speed=int(p.get("speed", 0)))
            elif k == "screen_fx":
                fx_dur = self.scene.trigger_screen_fx(p["type"], p["param"], fast_pacing=self.settings.fast_pacing)
                if p["type"] == 0x26 and p["param"] in (1, 2):
                    self.ui.textbox_visible = False
                    self.ui.textbox_anim = 0.0
                if self._is_skipping():
                    self.scene.fade_alpha = self.scene.fade_target
                    self.scene.orb_fx_timer = 0.0
                elif fx_dur > 0.0:
                    self.wait_timer = fx_dur
                    self.wait_skippable = True
            elif k == "bgm_load":
                self.audio.preload_bgm(p["bgm_id"])
                continue
            elif k == "bgm_play":
                self.current_bgm_id = p["bgm_id"]
                self.audio.play_bgm(p["bgm_id"], fade_ms=1000 if p.get("fade") else 0)
            elif k == "bgm_stop":
                self.current_bgm_id = None
                self.audio.stop_bgm(fade_ms=500 if p.get("fade") else 0)
            elif k == "sfx_play":
                self.audio.play_sfx(p["sfx_id"])
            elif k == "voice_play":
                self.last_voice_id = p["voice_id"]
                if not self._is_skipping():
                    self.audio.play_voice(p["voice_id"])
            elif k == "voice_stop":
                self.audio.stop_voice()
                self.last_voice_id = None
            elif k == "sys_event":
                ev_id = int(p.get("event_id", 0))
                self._sync_system_data_from_ram()
                if 0 <= ev_id < len(self.exe_arc) and ev_id != 21:
                    self._load_script(ev_id)
                    continue
            elif k == "sys_mode":
                mode = int(p.get("mode", 0))
                # SLPS_250.51 @ 0x133568 / 0x133378: 0x28 & 0x29 are mid-route transitions; all others are endings/clear
                if mode != 0xFF:
                    if mode < 64:
                        self.vm.ram[0x01C0 + (mode >> 3)] |= 1 << (mode & 7)
                    if mode not in self.stats.cleared_endings:
                        self.stats.cleared_endings.append(mode)
                        self.stats.cleared_endings.sort()
                self._sync_system_data_from_ram()
                if mode in (0x28, 0x29):
                    save_stats(self.stats)
                    continue
                self.stats.clears += 1
                save_stats(self.stats)
                if mode == 0xFF:
                    self.ui.notify("クリア！タイトルへ戻ります")
                    self._enter_title()
                else:
                    _ridx, aq_idx, mvp_audio = get_ending_pack(mode)
                    self.ui.notify(f"Ending #{mode:02d} クリア！")
                    self._start_ending_movie(aq_idx, mvp_audio, return_to_bonus=False)
                break
            elif k == "textbox_mode":
                raw_mode = int(p.get("mode", 0))
                self.textbox_mode = raw_mode & 0x7F
                self.ui.textbox_visible = bool(self.textbox_mode > 0)
                if raw_mode & 0x80:
                    self.ui.textbox_anim = 1.0 if self.ui.textbox_visible else 0.0
                if self.textbox_mode in (0, 1):
                    self.speaker_id = 0
                if not self.ui.textbox_visible:
                    self.current_text = ""
                    self.visible_chars = 0
                continue
            elif k == "text_pos":
                if "x" in p:
                    self.speaker_id = int(p["x"]) & 0x7F
                continue
            elif k == "overlay_load":
                self.scene.set_overlay(int(p.get("id", 0)))
                continue
            elif k == "sys_72":
                continue

    def _is_force_skipping(self) -> bool:
        mods = pygame.key.get_mods()
        return bool(mods & pygame.KMOD_CTRL)

    def _is_skipping(self) -> bool:
        if self.active_choices is not None:
            return False
        if self._is_force_skipping():
            return True
        if not self.skip_toggle:
            return False
        if self.settings.skip_read_only and self.waiting_click and not self.current_line_read:
            return False
        return True

    def _toggle_auto_skip(self) -> None:
        if self.skip_toggle:
            self.skip_toggle = False
            self.skip_timer = 0.0
            return
        if self.active_choices is not None and self.settings.skip_stop_on_choice:
            return
        if self.settings.skip_read_only and self.waiting_click and not self.current_line_read:
            self.ui.notify("未読テキストです (Ctrlで強制スキップ)")
            return
        self.skip_toggle = True
        self.auto_mode = False
        self.skip_timer = 0.0

    def _on_ips_action(self) -> None:
        if not self.ips_ready or not self.waiting_click:
            return
        if self.vm.trigger_ips():
            self.audio.play_ui_sfx("confirm")
            self.ips_ready = False
            self.waiting_click = False
            self.last_voice_id = None
            self.current_text = ""
            self.visible_chars = 0
            self.pending_clear = False
            self.pending_newline = False
            self._advance_vm()

    def _on_advance_action(self) -> None:
        if self.ui.hidden:
            self.ui.hidden = False
            return
        if self.wait_timer > 0 and self.wait_skippable:
            self.wait_timer = 0.0
            self.scene.fade_alpha = self.scene.fade_target
            self.scene.orb_fx_timer = 0.0
            self._advance_vm()
            return
        if self.visible_chars < len(self.current_text):
            self.visible_chars = len(self.current_text)
            return
        if self.waiting_click:
            if self.current_text and not self._is_force_skipping():
                self.read_lines.add((self.vm.script_id, self.vm.pc))
            if self.ips_ready:
                self.vm.cancel_ips()
                self.ips_ready = False
            self.waiting_click = False
            self.last_voice_id = None
            if self.pending_clear:
                self.current_text = ""
                self.visible_chars = 0
                self.pending_clear = False
            self._advance_vm()

    def _adjust_option(self, row: int, delta: int) -> None:
        s = self.settings
        if row == 0:
            speeds = [0, 30, 45, 60, 90, 120]
            cur = speeds.index(s.text_speed_cps) if s.text_speed_cps in speeds else 3
            s.text_speed_cps = speeds[(cur + delta) % len(speeds)]
        elif row == 1:
            s.auto_delay_ms = max(300, min(4000, s.auto_delay_ms + delta * 300))
        elif row == 2:
            s.fast_pacing = not s.fast_pacing
        elif row == 3:
            s.skip_read_only = not s.skip_read_only
        elif row == 4:
            s.skip_stop_on_choice = not s.skip_stop_on_choice
        elif row == 5:
            s.texthooker = not s.texthooker
        elif row == 6:
            s.bgm_volume = round(max(0.0, min(1.0, s.bgm_volume + delta * 0.05)), 2)
        elif row == 7:
            s.voice_volume = round(max(0.0, min(1.0, s.voice_volume + delta * 0.05)), 2)
        elif row == 8:
            s.sfx_volume = round(max(0.0, min(1.0, s.sfx_volume + delta * 0.05)), 2)
        elif row == 9 and self.ui.fonts:
            s.font_index = (s.font_index + delta) % len(self.ui.fonts)
            self.ui.reload_fonts()
        elif row == 10:
            self._toggle_fullscreen()
        self.audio.set_volumes(s.bgm_volume, s.voice_volume, s.sfx_volume)
        save_settings(s)

    def _set_volume_from_bar(self, row: int, mouse_x: int, bar_rect: pygame.Rect) -> None:
        s = self.settings
        raw = (mouse_x - (bar_rect.x + 2)) / max(1, bar_rect.w - 4)
        val = round(max(0.0, min(1.0, raw)) * 20.0) / 20.0
        if row == 6:
            s.bgm_volume = round(val, 2)
        elif row == 7:
            s.voice_volume = round(val, 2)
        elif row == 8:
            s.sfx_volume = round(val, 2)
        else:
            return
        self.audio.set_volumes(s.bgm_volume, s.voice_volume, s.sfx_volume)
        save_settings(s)

    def _activate_title(self, idx: int) -> None:
        self.audio.play_ui_sfx("confirm")
        self.ui.title_cursor = idx
        self.ui.title_ripple_t = 0.0
        if idx == 0:
            self.ui.mode = "sysdata_prompt"
            self.ui.sysdata_cursor = 0
            self._sysdata_fade_t = 0.0
            self._newgame_fade_t = None
            self.name_field = 0
            self.ui.name_editing = False
        elif idx == 1:
            self.ui.return_mode = "title"
            self.ui.mode = "load"
        elif idx == 2:
            self.ui.return_mode = "title"
            self.ui.mode = "options"
            self.ui.opt_open_t = 0.0
            self.ui.opt_idle_t = 0.0
        elif idx == 3:
            self.ui.mode = "bonus"
            self.ui.bonus_submode = "hub"
            self.ui.bonus_cursor = 0
            self.ui.bonus_open_t = 0.0
            self.ui.bonus_idle_t = 0.0
            self.ui.cg_viewing = None
            self.ui.playing_test_id = None

    def _activate_bonus_hub(self, idx: int) -> None:
        unlocked_clear = self.stats.clears >= 1 or self.ui.cg_unlock_all
        if idx >= 3 and not unlocked_clear:
            self.audio.play_ui_sfx("cancel")
            return
        self.audio.play_ui_sfx("confirm")
        if idx == 0:
            self.ui.bonus_submode = "cg"
            self.ui.cg_tab = 0
            self.ui.cg_cursor = 0
            self.ui.cg_viewing = None
        elif idx == 1:
            self._open_flowchart(return_mode="bonus")
        elif idx == 2:
            self.ui.bonus_submode = "se"
            self.ui.sound_cursor = 0
            self.ui.sound_scroll = 0
            self.ui.playing_test_id = None
        elif idx == 3:
            self.ui.bonus_submode = "bgm"
            self.ui.sound_cursor = 0
            self.ui.sound_scroll = 0
            self.ui.playing_test_id = None
        elif idx == 4:
            self.ui.bonus_submode = "voice"
            self.ui.voice_tab = 0
            self.ui.sound_cursor = 0
            self.ui.sound_scroll = 0
            self.ui.playing_test_id = None
        elif idx == 5:
            self.ui.bonus_submode = "movie"
            self.ui.sound_cursor = 0
            self.ui.sound_scroll = 0

    def _get_cg_thumb(self, bg_id: int) -> Optional[pygame.Surface]:
        if bg_id in self._cg_thumbs:
            return self._cg_thumbs[bg_id]
        rgba = self.scene._load_bg_rgba(bg_id)
        if rgba is None:
            self._cg_thumbs[bg_id] = None
            return None
        surf = pygame.image.frombuffer(rgba.tobytes(), (rgba.shape[1], rgba.shape[0]), "RGBA").convert_alpha()
        thumb = pygame.transform.smoothscale(surf, (160, 112))
        if len(self._cg_thumbs) > 64:
            self._cg_thumbs.clear()
        self._cg_thumbs[bg_id] = thumb
        return thumb

    def _open_cg_full(self, bg_id: int) -> None:
        rgba = self.scene._load_bg_rgba(bg_id)
        if rgba is not None:
            self._cg_full_surf = pygame.image.frombuffer(rgba.tobytes(), (rgba.shape[1], rgba.shape[0]), "RGBA").convert_alpha()
            self._cg_full_id = bg_id
            self.ui.cg_viewing = bg_id

    def _get_visited_a0_blocks(self) -> Set[int]:
        visited: Set[int] = set(self.stats.seen_blocks)
        base = 0x03A0
        for byte_i in range(0x20):
            b = self.vm.ram[base + byte_i]
            if b:
                for bit in range(8):
                    if b & (1 << bit):
                        visited.add(byte_i * 8 + bit)
        if len(visited) > len(self.stats.seen_blocks):
            self.stats.seen_blocks = sorted(visited)
        return visited

    def _get_current_ram_e0_flags(self) -> Set[int]:
        cur: Set[int] = set()
        base = 0x01E0
        for byte_i in range(0x180):
            b = self.vm.ram[base + byte_i]
            if b:
                for bit in range(8):
                    if b & (1 << bit):
                        cur.add(byte_i * 8 + bit)
        return cur

    def _get_visited_e0_flags(self) -> Set[int]:
        visited = set(self.stats.seen_scenes) | self._get_current_ram_e0_flags()
        if len(visited) > len(self.stats.seen_scenes):
            self.stats.seen_scenes = sorted(visited)
        return visited

    def _open_flowchart(self, return_mode: str = "menu") -> None:
        if self._flowchart_viewer is None:
            data = (
                self._flowchart_data_future.result()
                if self._flowchart_data_future is not None
                else build_flowchart_data(self.exe_arc, self.data_arc)
            )
            assets = FlowchartAssets(self.data_arc)
            self._flowchart_viewer = FlowchartViewer(data, assets)
        if self.vm.script_id >= 0:
            self._flowchart_viewer.sync_to_vm(self.vm.script_id, self.vm.pc, self._get_current_ram_e0_flags())
        self.ui.return_mode = return_mode
        self.ui.mode = "flowchart"

    def _jump_to_flowchart_node(self) -> None:
        fv = self._flowchart_viewer
        if fv is None or not fv.data.blocks:
            return
        blk = fv.data.blocks[fv.selected_block]
        if not blk.nodes:
            return
        node_idx = min(fv.selected_node, len(blk.nodes) - 1)
        if not fv.is_node_unlocked(fv.selected_block, node_idx, self._get_visited_e0_flags()):
            self.audio.play_ui_sfx("cancel")
            self.ui.notify("未到達のシーンです")
            return
        nd = blk.nodes[node_idx]
        self.audio.stop_voice()
        self.scene.clear_chars()
        self.scene.reset_transient_fx()
        self.scene.grayscale_mode = False
        self.scene.water_fx_mode = 0
        self.scene.fade_alpha = 0.0
        self.scene.fade_target = 0.0
        self.current_text = ""
        self.speaker_id = 0
        self.textbox_mode = 0
        self.ui.textbox_visible = False
        self.visible_chars = 0
        self.waiting_click = False
        self.pending_clear = False
        self.pending_newline = False
        self.active_choices = None
        self.wait_timer = 0.0
        self.auto_mode = False
        self.skip_toggle = False
        if self.vm.script_id != nd.script_id:
            self._load_script(nd.script_id)
        self.vm.pc = nd.pc
        self.vm.halted = False
        self.vm.pending_choices.clear()
        self.vm.pending_choice_var = None
        self.vm._last_choice_id = None
        self.ui.mode = "adv"
        self._advance_vm()

    def _open_pause_menu(self) -> None:
        self.skip_toggle = False
        self.auto_mode = False
        self.ui.mode = "menu"
        self.ui.menu_cursor = 0
        self.ui.menu_open_t = 0.0
        self.ui.menu_ripple_t = 0.0

    def _activate_menu(self, idx: int) -> None:
        if idx == 0:
            self._open_flowchart()
        elif idx == 1:
            self.ui.return_mode = "menu"
            self.ui.mode = "save"
        elif idx == 2:
            self.ui.return_mode = "menu"
            self.ui.mode = "options"
            self.ui.opt_open_t = 0.0
            self.ui.opt_idle_t = 0.0
        elif idx == 3:
            self.ui.return_mode = "menu"
            self.ui.mode = "load"
        elif idx == 4:
            self.ui.mode = "backlog"
            self.ui.backlog_scroll = 0
        elif idx == 5:
            self._enter_title()
        elif idx == 6:
            self.running = False

    def run(self) -> None:
        clock = pygame.time.Clock()
        title_items = ["NewGame", "LoadGame", "Config", "Bonus"]
        menu_count = 7

        bgm_total = max(1, len(self.bgm_arc) // 3)
        def _get_bgm_test_items() -> List[Tuple[int, str]]:
            cp_full = len(set(self.stats.seen_blocks)) >= 98 or self.ui.cg_unlock_all
            items = []
            for t in range(1, bgm_total):
                if t > bgm_total - 4:
                    if cp_full:
                        items.append((t, f"BonusTrack {t - (bgm_total - 4)}"))
                else:
                    items.append((t, f"BGM {t:02d}"))
            return items
        bgm_test_items = _get_bgm_test_items()
        se_test_items = [(i, f"SE {i:03d}") for i in range(min(150, len(self.pcm_arc)))]
        voice_test_items = [(i, f"Voice {i:05d}") for i in range(150, min(len(self.pcm_arc), 150 + 300))]

        title_rects: List[pygame.Rect] = []
        sysdata_rects: List[pygame.Rect] = []
        name_rects: List[pygame.Rect] = []
        name_change_rect: Optional[pygame.Rect] = None
        name_start_rect: Optional[pygame.Rect] = None
        choice_rects: List[pygame.Rect] = []
        menu_rects: List[pygame.Rect] = []
        save_rects: List[Tuple[pygame.Rect, int]] = []
        opt_rects: List[pygame.Rect] = []
        bonus_hub_rects: List[pygame.Rect] = []
        def _get_cg_tab_data() -> Tuple[List[str], List[Tuple[int, bool]]]:
            bidx = self._get_bonus_index()
            labels = [lbl for lbl, _ in bidx.cg_tabs] + ["背景 (BG)"]
            t = max(0, min(len(labels) - 1, self.ui.cg_tab))
            self.ui.cg_tab = t
            seen_cgs = set(self.stats.seen_cgs)
            seen_bgs = set(self.stats.seen_bgs)
            if t < len(bidx.cg_tabs):
                entries = [
                    (bg_id, self.ui.cg_unlock_all or (cg_bit in seen_cgs) or (bg_id in seen_bgs))
                    for cg_bit, bg_id in bidx.cg_tabs[t][1]
                ]
            else:
                if self.ui.cg_unlock_all:
                    entries = [(bid, True) for bid in range(len(self.back_arc))]
                else:
                    entries = [(bid, True) for bid in sorted(seen_bgs)]
            return labels, entries

        def _get_voice_tab_data() -> Tuple[List[Tuple[int, Optional[pygame.Surface]]], List[Tuple[int, str]]]:
            bidx = self._get_bonus_index()
            if not bidx.voice_tabs:
                return [], voice_test_items
            t = max(0, min(len(bidx.voice_tabs) - 1, self.ui.voice_tab))
            self.ui.voice_tab = t
            char_tabs = [(spk, self.scene.get_nameplate(spk)) for spk, _ in bidx.voice_tabs]
            _spk, vids = bidx.voice_tabs[t]
            items = [(vid, f"Voice #{i + 1:04d} (ID {vid:05d})") for i, vid in enumerate(vids)]
            return char_tabs, items

        def _get_movie_list() -> List[Tuple[str, bool, int, int]]:
            # (label, unlocked, kind_or_aqdata, mvp_audio) -> kind=-1 means Opening Movie
            cleared_routes = {get_ending_pack(e)[0] for e in self.stats.cleared_endings}
            out: List[Tuple[str, bool, int, int]] = [("Opening Movie", True, -1, 10)]
            for ridx, aq_idx in enumerate(ROUTE_AQDATA_TABLE):
                unlocked = self.ui.cg_unlock_all or (ridx in cleared_routes)
                lbl = f"Ending Credits #{ridx + 1:02d}" + (" (Normal)" if ridx == 12 else "")
                mvp_aud = 12 if ridx == 12 else 11
                out.append((lbl, unlocked, aq_idx, mvp_aud))
            return out

        cg_hits: List[Tuple[pygame.Rect, int, bool]] = []
        sound_hits: List[Tuple[pygame.Rect, int]] = []
        movie_hits: List[Tuple[pygame.Rect, int]] = []
        voice_hits: List[Tuple[pygame.Rect, int]] = []
        last_vp = self.scene.get_viewport_rect(self.screen.get_size())

        while self.running:
            dt = min(0.05, clock.tick(60) / 1000.0)
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.VIDEORESIZE and not self.settings.fullscreen:
                    self.windowed_size = (event.w, event.h)
                    self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
                elif event.type == pygame.MOUSEMOTION:
                    if self.ui.mode == "flowchart" and self._flowchart_viewer is not None:
                        self._flowchart_viewer.handle_mouse_motion(event.pos, last_vp)
                    elif self.ui.mode == "adv" and self.active_choices:
                        for i, r in enumerate(choice_rects):
                            if r.collidepoint(event.pos):
                                if self.choice_cursor != i:
                                    self.choice_cursor = i
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode == "menu":
                        for i, r in enumerate(menu_rects):
                            if r.collidepoint(event.pos):
                                if self.ui.menu_cursor != i:
                                    self.ui.menu_cursor = i
                                    self.ui.menu_ripple_t = 0.0
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode == "title":
                        for i, r in enumerate(title_rects):
                            if r.collidepoint(event.pos):
                                if self.ui.title_cursor != i:
                                    self.ui.title_cursor = i
                                    self.ui.title_ripple_t = 0.0
                                    self.ui.spawn_title_ripple(strength=11.0, radius=2.0)
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode == "sysdata_prompt":
                        for i, r in enumerate(sysdata_rects):
                            if r.collidepoint(event.pos):
                                if self.ui.sysdata_cursor != i:
                                    self.ui.sysdata_cursor = i
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode == "options":
                        if self._dragging_opt_bar is not None and pygame.mouse.get_pressed()[0]:
                            bar_r = self.ui.opt_bar_rects.get(self._dragging_opt_bar)
                            if bar_r is not None:
                                self._set_volume_from_bar(self._dragging_opt_bar, event.pos[0], bar_r)
                        for i, r in enumerate(opt_rects):
                            if r.collidepoint(event.pos):
                                if self.ui.opt_cursor != i:
                                    self.ui.opt_cursor = i
                                    self.ui.opt_idle_t = 0.0
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode == "bonus" and self.ui.bonus_submode == "hub":
                        for i, r in enumerate(bonus_hub_rects):
                            if r.collidepoint(event.pos):
                                if self.ui.bonus_cursor != i:
                                    self.ui.bonus_cursor = i
                                    self.ui.bonus_idle_t = 0.0
                                    self.audio.play_ui_sfx("move")
                                break
                    elif self.ui.mode in ("save", "load") and self.ui.save_confirm_slot is None:
                        for r, slot_idx in save_rects:
                            if r.collidepoint(event.pos):
                                if self.ui.save_cursor != slot_idx:
                                    self.ui.save_cursor = slot_idx
                                    self.audio.play_ui_sfx("move")
                                break
                elif event.type == pygame.KEYDOWN:
                    k = event.key
                    mods = event.mod
                    if k == pygame.K_F11 or (k == pygame.K_RETURN and (mods & pygame.KMOD_ALT)):
                        self._toggle_fullscreen()
                        continue

                    if self.ui.mode == "tonkin_splash":
                        self._start_opening_movie()

                    elif self.ui.mode == "opening":
                        if k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_z, pygame.K_x):
                            self._finish_opening_movie()

                    elif self.ui.mode == "ending_movie":
                        if k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_z, pygame.K_x):
                            self._finish_ending_movie()

                    elif self.ui.mode == "title":
                        if k == pygame.K_UP:
                            self.ui.title_cursor = (self.ui.title_cursor - 1) % len(title_items)
                            self.ui.title_ripple_t = 0.0
                            self.ui.spawn_title_ripple(strength=11.0, radius=2.0)
                            self.audio.play_ui_sfx("move")
                        elif k == pygame.K_DOWN:
                            self.ui.title_cursor = (self.ui.title_cursor + 1) % len(title_items)
                            self.ui.title_ripple_t = 0.0
                            self.ui.spawn_title_ripple(strength=11.0, radius=2.0)
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            self._activate_title(self.ui.title_cursor)

                    elif self.ui.mode == "sysdata_prompt" and self._newgame_fade_t is None:
                        if k in (pygame.K_ESCAPE, pygame.K_x):
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = "title"
                        elif k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN, pygame.K_TAB):
                            self.ui.sysdata_cursor = 1 - self.ui.sysdata_cursor
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            self.audio.play_ui_sfx("start")
                            self.use_system_data = (self.ui.sysdata_cursor == 0)
                            self._begin_new_game_fade()

                    elif self.ui.mode == "adv":
                        if k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_DOWN):
                            if self.active_choices:
                                if k == pygame.K_DOWN:
                                    self.choice_cursor = (self.choice_cursor + 1) % len(self.active_choices)
                                    self.audio.play_ui_sfx("move")
                                else:
                                    self.audio.play_ui_sfx("confirm")
                                    cid = self.active_choices[self.choice_cursor][0]
                                    self.active_choices = None
                                    self.vm.resolve_choice(cid)
                                    self._advance_vm()
                            else:
                                if self.skip_toggle:
                                    self.skip_toggle = False
                                else:
                                    self._on_advance_action()
                        elif k == pygame.K_UP and self.active_choices:
                            self.choice_cursor = (self.choice_cursor - 1) % len(self.active_choices)
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_UP, pygame.K_PAGEUP):
                            self.skip_toggle = False
                            self.ui.mode = "backlog"
                            self.ui.backlog_scroll = 0
                        elif k in (pygame.K_ESCAPE, pygame.K_x):
                            self._open_pause_menu()
                        elif k == pygame.K_i and self.ips_ready and self.waiting_click and not self.active_choices:
                            self.skip_toggle = False
                            self._on_ips_action()
                        elif k == pygame.K_BACKSPACE:
                            self.skip_toggle = False
                            self._step_back_one()
                        elif k in (pygame.K_e, pygame.K_TAB):
                            self._toggle_auto_skip()
                        elif k == pygame.K_a:
                            self.auto_mode = not self.auto_mode
                            if self.auto_mode:
                                self.skip_toggle = False
                            self.auto_timer = 0.0
                        elif k == pygame.K_h:
                            self.ui.hidden = not self.ui.hidden
                        elif k == pygame.K_F5:
                            self._quicksave(0)
                        elif k == pygame.K_F9:
                            self._quickload(0)

                    elif self.ui.mode == "backlog":
                        if k in (pygame.K_ESCAPE, pygame.K_x, pygame.K_DOWN):
                            self.ui.mode = "adv"
                        elif k in (pygame.K_UP, pygame.K_PAGEUP):
                            self.ui.backlog_scroll = min(max(0, len(self.backlog) - 1), self.ui.backlog_scroll + 1)

                    elif self.ui.mode == "menu":
                        if k in (pygame.K_ESCAPE, pygame.K_x):
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = "adv"
                        elif k in (pygame.K_LEFT, pygame.K_RIGHT):
                            c = self.ui.menu_cursor
                            if c < 4:
                                self.ui.menu_cursor = c ^ 1
                            else:
                                step = -1 if k == pygame.K_LEFT else 1
                                self.ui.menu_cursor = 4 + ((c - 4 + step) % 3)
                            self.ui.menu_ripple_t = 0.0
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_UP, pygame.K_DOWN):
                            c = self.ui.menu_cursor
                            if k == pygame.K_UP:
                                if c in (0, 1):
                                    self.ui.menu_cursor = 4 + (c % 2)
                                elif c in (2, 3):
                                    self.ui.menu_cursor = c - 2
                                else:
                                    self.ui.menu_cursor = 2 if c == 4 else 3
                            else:
                                if c in (0, 1):
                                    self.ui.menu_cursor = c + 2
                                elif c in (2, 3):
                                    self.ui.menu_cursor = 4 if c == 2 else 6
                                else:
                                    self.ui.menu_cursor = 0 if c == 4 else 1
                            self.ui.menu_ripple_t = 0.0
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            self.audio.play_ui_sfx("confirm")
                            self._activate_menu(self.ui.menu_cursor)

                    elif self.ui.mode == "flowchart" and self._flowchart_viewer is not None:
                        fv = self._flowchart_viewer
                        if k in (pygame.K_ESCAPE, pygame.K_x):
                            self.audio.play_ui_sfx("cancel")
                            if fv.submode == "detail":
                                fv.exit_detail()
                            else:
                                self.ui.mode = self.ui.return_mode
                        elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            if fv.submode == "macro":
                                self.audio.play_ui_sfx("confirm")
                                fv.enter_detail()
                            else:
                                self._jump_to_flowchart_node()
                        elif k == pygame.K_LEFT:
                            if fv.step_selection(-1, 0, self._get_visited_a0_blocks(), self._get_visited_e0_flags()):
                                self.audio.play_ui_sfx("move")
                        elif k == pygame.K_RIGHT:
                            if fv.step_selection(1, 0, self._get_visited_a0_blocks(), self._get_visited_e0_flags()):
                                self.audio.play_ui_sfx("move")
                        elif k == pygame.K_UP:
                            if fv.step_selection(0, -1, self._get_visited_a0_blocks(), self._get_visited_e0_flags()):
                                self.audio.play_ui_sfx("move")
                        elif k == pygame.K_DOWN:
                            if fv.step_selection(0, 1, self._get_visited_a0_blocks(), self._get_visited_e0_flags()):
                                self.audio.play_ui_sfx("move")
                        elif k == pygame.K_h:
                            fv.reset_camera()
                        elif k == pygame.K_q:
                            fv.yaw -= 0.14
                        elif k == pygame.K_e:
                            fv.yaw += 0.14
                        elif k == pygame.K_w:
                            fv.pitch = max(-1.25, fv.pitch - 0.12)
                        elif k == pygame.K_s:
                            fv.pitch = min(1.25, fv.pitch + 0.12)
                        elif k in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                            fv.handle_wheel(1)
                        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            fv.handle_wheel(-1)

                    elif self.ui.mode in ("save", "load"):
                        if self.ui.save_confirm_slot is not None:
                            if k in (pygame.K_ESCAPE, pygame.K_x):
                                self._confirm_save_load(False)
                            elif k in (pygame.K_LEFT, pygame.K_RIGHT):
                                self.ui.save_confirm_cursor = 1 - self.ui.save_confirm_cursor
                                self.audio.play_ui_sfx("move")
                            elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                                self._confirm_save_load(self.ui.save_confirm_cursor == 0)
                        elif k in (pygame.K_ESCAPE, pygame.K_x):
                            self.audio.play_ui_sfx("cancel")
                            self.ui.save_confirm_slot = None
                            self.ui.mode = self.ui.return_mode
                        elif k == pygame.K_UP:
                            self.ui.save_cursor = (self.ui.save_cursor - 1) % 101
                            self._sync_save_scroll()
                            self.audio.play_ui_sfx("move")
                        elif k == pygame.K_DOWN:
                            self.ui.save_cursor = (self.ui.save_cursor + 1) % 101
                            self._sync_save_scroll()
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_LEFT, pygame.K_PAGEUP):
                            self.ui.save_cursor = max(0, self.ui.save_cursor - 10)
                            self._sync_save_scroll()
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_RIGHT, pygame.K_PAGEDOWN):
                            self.ui.save_cursor = min(100, self.ui.save_cursor + 10)
                            self._sync_save_scroll()
                            self.audio.play_ui_sfx("move")
                        elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            self.audio.play_ui_sfx("confirm")
                            self._handle_save_load_slot(self.ui.save_cursor)

                    elif self.ui.mode == "options":
                        if k in (pygame.K_ESCAPE, pygame.K_x):
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = self.ui.return_mode
                        elif k == pygame.K_UP:
                            self.ui.opt_cursor = (self.ui.opt_cursor - 1) % 11
                            self.ui.opt_idle_t = 0.0
                            self.audio.play_ui_sfx("move")
                        elif k == pygame.K_DOWN:
                            self.ui.opt_cursor = (self.ui.opt_cursor + 1) % 11
                            self.ui.opt_idle_t = 0.0
                            self.audio.play_ui_sfx("move")
                        elif k == pygame.K_LEFT:
                            self.ui.opt_idle_t = 0.0
                            self._adjust_option(self.ui.opt_cursor, -1)
                        elif k in (pygame.K_RIGHT, pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                            self.ui.opt_idle_t = 0.0
                            self._adjust_option(self.ui.opt_cursor, 1)

                    elif self.ui.mode == "bonus":
                        sub = self.ui.bonus_submode
                        if sub == "hub":
                            if k in (pygame.K_ESCAPE, pygame.K_x):
                                self.audio.play_ui_sfx("cancel")
                                self._enter_title()
                            elif k == pygame.K_UP:
                                self.ui.bonus_cursor = (self.ui.bonus_cursor - 1) % 6
                                self.ui.bonus_idle_t = 0.0
                                self.audio.play_ui_sfx("move")
                            elif k == pygame.K_DOWN:
                                self.ui.bonus_cursor = (self.ui.bonus_cursor + 1) % 6
                                self.ui.bonus_idle_t = 0.0
                                self.audio.play_ui_sfx("move")
                            elif k == pygame.K_F1:
                                self.ui.cg_unlock_all = not self.ui.cg_unlock_all
                                bgm_test_items = _get_bgm_test_items()
                                self.ui.bonus_idle_t = 0.0
                                self.audio.play_ui_sfx("confirm")
                                self.ui.notify("DEBUG: 全解放 ON" if self.ui.cg_unlock_all else "DEBUG: 全解放 OFF")
                            elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                                self._activate_bonus_hub(self.ui.bonus_cursor)
                        elif sub == "cg":
                            tab_labels, cg_entries = _get_cg_tab_data()
                            unlocked_bgs = [bid for bid, u in cg_entries if u]
                            if self.ui.cg_viewing is not None:
                                if k in (pygame.K_ESCAPE, pygame.K_x, pygame.K_RETURN, pygame.K_SPACE):
                                    self.ui.cg_viewing = None
                                elif k == pygame.K_RIGHT and unlocked_bgs:
                                    cur_i = unlocked_bgs.index(self.ui.cg_viewing) if self.ui.cg_viewing in unlocked_bgs else 0
                                    self._open_cg_full(unlocked_bgs[(cur_i + 1) % len(unlocked_bgs)])
                                elif k == pygame.K_LEFT and unlocked_bgs:
                                    cur_i = unlocked_bgs.index(self.ui.cg_viewing) if self.ui.cg_viewing in unlocked_bgs else 0
                                    self._open_cg_full(unlocked_bgs[(cur_i - 1) % len(unlocked_bgs)])
                            else:
                                if k in (pygame.K_ESCAPE, pygame.K_x):
                                    self.ui.bonus_submode = "hub"
                                elif k == pygame.K_TAB and tab_labels:
                                    self.ui.cg_tab = (self.ui.cg_tab + 1) % len(tab_labels)
                                    self.ui.cg_cursor = 0
                                    self.audio.play_ui_sfx("move")
                                elif k == pygame.K_F1:
                                    self.ui.cg_unlock_all = not self.ui.cg_unlock_all
                                    self.ui.cg_cursor = 0
                                elif cg_entries:
                                    if k == pygame.K_RIGHT:
                                        self.ui.cg_cursor = min(len(cg_entries) - 1, self.ui.cg_cursor + 1)
                                    elif k == pygame.K_LEFT:
                                        self.ui.cg_cursor = max(0, self.ui.cg_cursor - 1)
                                    elif k == pygame.K_DOWN:
                                        self.ui.cg_cursor = min(len(cg_entries) - 1, self.ui.cg_cursor + 4)
                                    elif k == pygame.K_UP:
                                        self.ui.cg_cursor = max(0, self.ui.cg_cursor - 4)
                                    elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z):
                                        bid, unl = cg_entries[self.ui.cg_cursor]
                                        if unl:
                                            self._open_cg_full(bid)
                                        else:
                                            self.audio.play_ui_sfx("cancel")
                        elif sub == "movie":
                            movies = _get_movie_list()
                            if k in (pygame.K_ESCAPE, pygame.K_x):
                                self.audio.play_ui_sfx("cancel")
                                self.ui.bonus_submode = "hub"
                            elif k == pygame.K_F1:
                                self.ui.cg_unlock_all = not self.ui.cg_unlock_all
                                self.audio.play_ui_sfx("confirm")
                            elif k == pygame.K_UP and movies:
                                self.ui.sound_cursor = (self.ui.sound_cursor - 1) % len(movies)
                                self.audio.play_ui_sfx("move")
                            elif k == pygame.K_DOWN and movies:
                                self.ui.sound_cursor = (self.ui.sound_cursor + 1) % len(movies)
                                self.audio.play_ui_sfx("move")
                            elif k in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z) and movies:
                                _lbl, unl, aq_idx, mvp_aud = movies[self.ui.sound_cursor % len(movies)]
                                if not unl:
                                    self.audio.play_ui_sfx("cancel")
                                elif aq_idx < 0:
                                    self._start_opening_movie(return_to_bonus=True)
                                else:
                                    self._start_ending_movie(aq_idx, mvp_aud, return_to_bonus=True)
                        elif sub in ("bgm", "se", "voice"):
                            if sub == "voice":
                                char_tabs, s_items = _get_voice_tab_data()
                            else:
                                char_tabs = []
                                s_items = _get_bgm_test_items() if sub == "bgm" else se_test_items
                            if k in (pygame.K_ESCAPE, pygame.K_x):
                                self.audio.stop_voice()
                                self.audio.play_bgm(1, fade_ms=300)
                                self.ui.playing_test_id = None
                                self.ui.bonus_submode = "hub"
                            elif sub == "voice" and char_tabs and k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_TAB):
                                delta = -1 if k == pygame.K_LEFT else 1
                                self.ui.voice_tab = (self.ui.voice_tab + delta) % len(char_tabs)
                                self.ui.sound_cursor = 0
                                self.ui.sound_scroll = 0
                                self.audio.play_ui_sfx("move")
                            elif k == pygame.K_UP and s_items:
                                self.ui.sound_cursor = (self.ui.sound_cursor - 1) % len(s_items)
                            elif k == pygame.K_DOWN and s_items:
                                self.ui.sound_cursor = (self.ui.sound_cursor + 1) % len(s_items)
                            elif k == pygame.K_SPACE:
                                self.audio.stop_bgm()
                                self.audio.stop_voice()
                                self.ui.playing_test_id = None
                            elif k in (pygame.K_RETURN, pygame.K_z) and s_items:
                                item_id, _ = s_items[self.ui.sound_cursor % len(s_items)]
                                self.ui.playing_test_id = item_id
                                if sub == "bgm":
                                    self.audio.play_bgm(item_id, fade_ms=200)
                                elif sub == "se":
                                    self.audio.play_sfx(item_id)
                                else:
                                    self.audio.play_voice(item_id)

                elif event.type == pygame.TEXTINPUT and self.ui.mode == "name_entry" and self._newgame_fade_t is None:
                    ch = event.text.strip()
                    if ch:
                        self.ui.name_editing = True
                        if self.name_field == 0 and len(self.player_surname) < 6:
                            self.player_surname += ch
                        elif self.name_field == 1 and len(self.player_given) < 6:
                            self.player_given += ch

                elif event.type == pygame.MOUSEWHEEL:
                    if self.ui.mode == "flowchart" and self._flowchart_viewer is not None:
                        self._flowchart_viewer.handle_wheel(event.y)
                    elif self.ui.mode == "adv":
                        if event.y > 0:
                            self.ui.mode = "backlog"
                            self.ui.backlog_scroll = 0
                        elif event.y < 0 and not self.active_choices:
                            self._on_advance_action()
                    elif self.ui.mode == "backlog":
                        self.ui.backlog_scroll = max(0, min(max(0, len(self.backlog) - 1), self.ui.backlog_scroll + event.y))
                    elif self.ui.mode in ("save", "load") and self.ui.save_confirm_slot is None:
                        self.ui.save_scroll = max(0, min(96, self.ui.save_scroll - event.y * 2))
                    elif self.ui.mode == "bonus" and self.ui.bonus_submode in ("bgm", "se", "voice", "movie"):
                        if self.ui.bonus_submode == "voice":
                            _, s_items = _get_voice_tab_data()
                            n_items = len(s_items)
                        elif self.ui.bonus_submode == "movie":
                            n_items = len(_get_movie_list())
                        else:
                            n_items = len(_get_bgm_test_items() if self.ui.bonus_submode == "bgm" else se_test_items)
                        if n_items:
                            self.ui.sound_cursor = max(0, min(n_items - 1, self.ui.sound_cursor - event.y))
                    elif self.ui.mode == "bonus" and self.ui.bonus_submode == "cg" and self.ui.cg_viewing is None:
                        _, cg_entries = _get_cg_tab_data()
                        if cg_entries:
                            self.ui.cg_cursor = max(0, min(len(cg_entries) - 1, self.ui.cg_cursor - event.y * 4))

                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        self._dragging_opt_bar = None
                    if self.ui.mode == "flowchart" and self._flowchart_viewer is not None and event.button in (1, 3):
                        act = self._flowchart_viewer.handle_mouse_up(
                            event.button,
                            event.pos,
                            self._get_visited_a0_blocks(),
                            self._get_visited_e0_flags(),
                        )
                        if act == "select":
                            self.audio.play_ui_sfx("move")
                        elif act == "locked":
                            self.audio.play_ui_sfx("cancel")
                            self.ui.notify("未到達のシーンです")
                        elif act == "enter_detail":
                            self.audio.play_ui_sfx("confirm")
                        elif act == "jump_node":
                            self.audio.play_ui_sfx("confirm")
                            self._jump_to_flowchart_node()
                        elif act == "back":
                            self.audio.play_ui_sfx("cancel")
                            if self._flowchart_viewer.submode == "detail":
                                self._flowchart_viewer.exit_detail()
                            else:
                                self.ui.mode = self.ui.return_mode
                        elif act == "exit":
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = self.ui.return_mode
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if self.ui.mode == "flowchart" and self._flowchart_viewer is not None and event.button in (1, 3):
                        self._flowchart_viewer.handle_mouse_down(event.button, event.pos)
                        continue
                    if event.button == 3:
                        if self.ui.mode == "tonkin_splash":
                            self._start_opening_movie()
                        elif self.ui.mode == "opening":
                            self._finish_opening_movie()
                        elif self.ui.mode == "ending_movie":
                            self._finish_ending_movie()
                        elif self.ui.mode == "sysdata_prompt" and self._newgame_fade_t is None:
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = "title"
                        elif self.ui.mode == "bonus":
                            if self.ui.bonus_submode == "cg" and self.ui.cg_viewing is not None:
                                self.ui.cg_viewing = None
                            elif self.ui.bonus_submode != "hub":
                                self.audio.stop_voice()
                                self.audio.play_bgm(1, fade_ms=300)
                                self.ui.playing_test_id = None
                                self.ui.bonus_submode = "hub"
                            else:
                                self._enter_title()
                        elif self.ui.mode == "adv":
                            self._open_pause_menu()
                        elif self.ui.mode in ("save", "load"):
                            if self.ui.save_confirm_slot is not None:
                                self._confirm_save_load(False)
                            else:
                                self.audio.play_ui_sfx("cancel")
                                self.ui.mode = self.ui.return_mode
                        elif self.ui.mode in ("options", "flowchart"):
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = self.ui.return_mode
                        elif self.ui.mode == "menu":
                            self.audio.play_ui_sfx("cancel")
                            self.ui.mode = "adv"
                        elif self.ui.mode != "title":
                            self.ui.mode = "adv"
                    elif event.button == 1:
                        if self.ui.mode == "tonkin_splash":
                            self._start_opening_movie()
                        elif self.ui.mode == "opening":
                            self._finish_opening_movie()
                        elif self.ui.mode == "ending_movie":
                            self._finish_ending_movie()
                        elif self.ui.mode == "title":
                            for i, r in enumerate(title_rects):
                                if r.collidepoint(event.pos):
                                    self._activate_title(i)
                                    break
                        elif self.ui.mode == "sysdata_prompt" and self._newgame_fade_t is None:
                            for i, r in enumerate(sysdata_rects):
                                if r.collidepoint(event.pos):
                                    self.audio.play_ui_sfx("start")
                                    self.use_system_data = (i == 0)
                                    self._begin_new_game_fade()
                                    break
                        elif self.ui.mode == "adv":
                            if self.active_choices:
                                for i, r in enumerate(choice_rects):
                                    if r.collidepoint(event.pos):
                                        self.audio.play_ui_sfx("confirm")
                                        cid = self.active_choices[i][0]
                                        self.active_choices = None
                                        self.vm.resolve_choice(cid)
                                        self._advance_vm()
                                        break
                            elif self.ips_ready and self.ui.ips_btn_rect and self.ui.ips_btn_rect.collidepoint(event.pos):
                                self.skip_toggle = False
                                self._on_ips_action()
                            else:
                                if self.skip_toggle:
                                    self.skip_toggle = False
                                else:
                                    self._on_advance_action()
                        elif self.ui.mode == "backlog":
                            for r, vid in voice_hits:
                                if r.collidepoint(event.pos):
                                    self.audio.play_voice(vid)
                                    break
                        elif self.ui.mode == "menu":
                            for i, r in enumerate(menu_rects):
                                if r.collidepoint(event.pos):
                                    self.ui.menu_cursor = i
                                    self.ui.menu_ripple_t = 0.0
                                    self.audio.play_ui_sfx("confirm")
                                    self._activate_menu(i)
                                    break
                        elif self.ui.mode in ("save", "load"):
                            if self.ui.save_confirm_slot is not None:
                                if self.ui.save_confirm_yes_rect and self.ui.save_confirm_yes_rect.collidepoint(event.pos):
                                    self._confirm_save_load(True)
                                elif self.ui.save_confirm_no_rect and self.ui.save_confirm_no_rect.collidepoint(event.pos):
                                    self._confirm_save_load(False)
                            else:
                                handled = False
                                for pr, p_start in self.ui.save_page_rects:
                                    if pr.collidepoint(event.pos):
                                        self.ui.save_cursor = p_start
                                        self.ui.save_scroll = min(96, p_start)
                                        self.audio.play_ui_sfx("move")
                                        handled = True
                                        break
                                if not handled and self.ui.save_up_rect and self.ui.save_up_rect.collidepoint(event.pos):
                                    self.ui.save_scroll = max(0, self.ui.save_scroll - 1)
                                    self.audio.play_ui_sfx("move")
                                    handled = True
                                elif not handled and self.ui.save_down_rect and self.ui.save_down_rect.collidepoint(event.pos):
                                    self.ui.save_scroll = min(96, self.ui.save_scroll + 1)
                                    self.audio.play_ui_sfx("move")
                                    handled = True
                                if not handled:
                                    for r, slot_idx in save_rects:
                                        if r.collidepoint(event.pos):
                                            self.ui.save_cursor = slot_idx
                                            self.audio.play_ui_sfx("confirm")
                                            self._handle_save_load_slot(slot_idx)
                                            break
                        elif self.ui.mode == "options":
                            for i, r in enumerate(opt_rects):
                                if r.collidepoint(event.pos):
                                    self.ui.opt_cursor = i
                                    self.ui.opt_idle_t = 0.0
                                    if i < len(self.ui.opt_minus_rects) and self.ui.opt_minus_rects[i].collidepoint(event.pos):
                                        self.audio.play_ui_sfx("move")
                                        self._adjust_option(i, -1)
                                    elif i < len(self.ui.opt_plus_rects) and self.ui.opt_plus_rects[i].collidepoint(event.pos):
                                        self.audio.play_ui_sfx("move")
                                        self._adjust_option(i, 1)
                                    elif i in self.ui.opt_bar_rects and self.ui.opt_bar_rects[i].collidepoint(event.pos):
                                        self.audio.play_ui_sfx("move")
                                        self._set_volume_from_bar(i, event.pos[0], self.ui.opt_bar_rects[i])
                                        self._dragging_opt_bar = i
                                    else:
                                        self.audio.play_ui_sfx("confirm")
                                        self._adjust_option(i, 1)
                                    break
                        elif self.ui.mode == "bonus":
                            sub = self.ui.bonus_submode
                            if sub == "hub":
                                for i, r in enumerate(bonus_hub_rects):
                                    if r.collidepoint(event.pos):
                                        self.ui.bonus_cursor = i
                                        self._activate_bonus_hub(i)
                                        break
                            elif sub == "cg":
                                if self.ui.cg_viewing is not None:
                                    self.ui.cg_viewing = None
                                else:
                                    hit_tab = False
                                    for tr, tidx in self.ui.cg_tab_rects:
                                        if tr.collidepoint(event.pos):
                                            self.ui.cg_tab = tidx
                                            self.ui.cg_cursor = 0
                                            self.audio.play_ui_sfx("move")
                                            hit_tab = True
                                            break
                                    if not hit_tab:
                                        for r, bg_id, unl in cg_hits:
                                            if r.collidepoint(event.pos):
                                                if unl:
                                                    self._open_cg_full(bg_id)
                                                else:
                                                    self.audio.play_ui_sfx("cancel")
                                                break
                            elif sub == "movie":
                                movies = _get_movie_list()
                                for r, idx in movie_hits:
                                    if r.collidepoint(event.pos):
                                        self.ui.sound_cursor = idx
                                        _lbl, unl, aq_idx, mvp_aud = movies[idx]
                                        if not unl:
                                            self.audio.play_ui_sfx("cancel")
                                        elif aq_idx < 0:
                                            self._start_opening_movie(return_to_bonus=True)
                                        else:
                                            self._start_ending_movie(aq_idx, mvp_aud, return_to_bonus=True)
                                        break
                            elif sub in ("bgm", "se", "voice"):
                                hit_tab = False
                                if sub == "voice":
                                    for tr, tidx in self.ui.voice_tab_rects:
                                        if tr.collidepoint(event.pos):
                                            self.ui.voice_tab = tidx
                                            self.ui.sound_cursor = 0
                                            self.ui.sound_scroll = 0
                                            self.audio.play_ui_sfx("move")
                                            hit_tab = True
                                            break
                                if not hit_tab:
                                    if sub == "voice":
                                        _, s_items = _get_voice_tab_data()
                                    else:
                                        s_items = _get_bgm_test_items() if sub == "bgm" else se_test_items
                                    for r, idx in sound_hits:
                                        if r.collidepoint(event.pos) and idx < len(s_items):
                                            self.ui.sound_cursor = idx
                                            item_id, _ = s_items[idx]
                                            self.ui.playing_test_id = item_id
                                            if sub == "bgm":
                                                self.audio.play_bgm(item_id, fade_ms=200)
                                            elif sub == "se":
                                                self.audio.play_sfx(item_id)
                                            else:
                                                self.audio.play_voice(item_id)
                                            break

            # --- Update ---
            self.ui.update(dt)
            vp = self.scene.get_viewport_rect(self.screen.get_size())

            if self.ui.mode == "tonkin_splash":
                self._tonkin_t += dt
                self.ui.draw_tonkin_splash(
                    self.screen, vp, self.scene.get_tonkin_splash(), self._tonkin_t
                )
                if self._tonkin_t >= 3.80:
                    self._start_opening_movie()
                pygame.display.flip()
                continue

            if self.ui.mode == "opening":
                elapsed = time.perf_counter() - self._op_start_t
                while self._op_next_frame is not None and self._op_next_frame[0] <= elapsed:
                    _pts, rgb = self._op_next_frame
                    h, w, _ = rgb.shape
                    self._op_surf = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
                    self._op_next_frame = next(self._op_gen, None) if self._op_gen else None
                if self._op_next_frame is None:
                    self._finish_opening_movie()
                else:
                    self.screen.fill((0, 0, 0))
                    if self._op_surf is not None:
                        scaled = pygame.transform.smoothscale(self._op_surf, (vp.w, vp.h))
                        self.screen.blit(scaled, vp.topleft)
                pygame.display.flip()
                continue

            if self.ui.mode == "ending_movie":
                elapsed = time.perf_counter() - self._ed_start_t
                if elapsed >= self._ed_total_s or not self._ed_slides:
                    self._finish_ending_movie()
                else:
                    self.ui.draw_ending_movie(self.screen, vp, self._ed_slides, elapsed, self._ed_total_s)
                    self.ui.draw_toast(self.screen, vp)
                pygame.display.flip()
                continue

            if self.ui.mode == "title":
                self.ui.title_ripple_t += dt
                self.ui.update_title_water(dt)
                self._title_fade_t += dt
                title_rects = self.ui.draw_title(
                    self.screen,
                    vp,
                    self.scene.get_title_bg(),
                    title_items,
                    mouse_pos,
                    pygame.time.get_ticks(),
                    title_assets=self.scene.get_title_assets(),
                )
                if self._title_fade_t < 0.55:
                    a = int((1.0 - self._title_fade_t / 0.55) * 255)
                    self.ui._blit_alpha_rect(self.screen, vp, (205, 212, 222, a))
                self.ui.draw_toast(self.screen, vp)
                pygame.display.flip()
                continue

            if self.ui.mode == "sysdata_prompt":
                self._sysdata_fade_t += dt
                sysdata_rects = self.ui.draw_sysdata_prompt(
                    self.screen,
                    vp,
                    self.scene.get_title_bg(),
                    mouse_pos,
                    self._sysdata_fade_t,
                    title_assets=self.scene.get_title_assets(),
                    tick_ms=pygame.time.get_ticks(),
                )
                if self._newgame_fade_t is not None:
                    self._newgame_fade_t += dt
                    a = int(min(1.0, self._newgame_fade_t / 0.38) * 255)
                    fade = pygame.Surface((vp.w, vp.h), pygame.SRCALPHA)
                    fade.fill((0, 0, 0, a))
                    self.screen.blit(fade, vp.topleft)
                    if self._newgame_fade_t >= 0.38:
                        self._start_new_game()
                        continue
                self.ui.draw_toast(self.screen, vp)
                pygame.display.flip()
                continue

            if self.ui.mode == "bonus":
                t_bg = self.scene.get_title_bg()
                sub = self.ui.bonus_submode
                if sub == "hub":
                    self.ui.bonus_open_t = min(1.0, self.ui.bonus_open_t + dt / 0.22)
                    self.ui.bonus_idle_t += dt
                    bonus_hub_rects = self.ui.draw_bonus_hub(
                        self.screen,
                        vp,
                        t_bg,
                        self.stats,
                        len(self.back_arc),
                        mouse_pos,
                        title_assets=self.scene.get_title_assets(),
                    )
                elif sub == "cg":
                    if self.ui.cg_viewing is not None and self._cg_full_surf is not None:
                        self.screen.fill((0, 0, 0))
                        self.screen.blit(pygame.transform.smoothscale(self._cg_full_surf, (vp.w, vp.h)), vp.topleft)
                    else:
                        tab_labels, cg_entries = _get_cg_tab_data()
                        per_page = 12
                        page = self.ui.cg_cursor // per_page
                        for bid, unl in cg_entries[page * per_page : (page + 1) * per_page]:
                            if unl:
                                self._get_cg_thumb(bid)
                        cg_hits = self.ui.draw_cg_gallery(
                            self.screen, vp, t_bg, cg_entries, self._cg_thumbs, mouse_pos, tab_labels=tab_labels
                        )
                elif sub == "movie":
                    movies = _get_movie_list()
                    movie_hits = self.ui.draw_movie_theater(
                        self.screen, vp, t_bg, [(lbl, unl) for lbl, unl, _, _ in movies], mouse_pos
                    )
                elif sub == "voice":
                    char_tabs, s_items = _get_voice_tab_data()
                    sound_hits = self.ui.draw_voice_test(self.screen, vp, t_bg, char_tabs, s_items, mouse_pos)
                elif sub in ("bgm", "se"):
                    s_items = _get_bgm_test_items() if sub == "bgm" else se_test_items
                    s_title = "BGM.Test" if sub == "bgm" else "SE.Test"
                    sound_hits = self.ui.draw_sound_test(self.screen, vp, t_bg, s_title, s_items, mouse_pos)
                self.ui.draw_toast(self.screen, vp)
                pygame.display.flip()
                continue

            # In-game simulation (adv / menu / save / load / options / backlog)
            self.scene.update(dt, fast_pacing=self.settings.fast_pacing)

            if self.ui.mode == "adv":
                self.stats.play_seconds += dt
                if self.wait_timer > 0:
                    if self._is_skipping():
                        self.wait_timer = 0.0
                        self.scene.fade_alpha = self.scene.fade_target
                        self.scene.orb_fx_timer = 0.0
                        self._advance_vm()
                    else:
                        self.wait_timer = max(0.0, self.wait_timer - dt)
                        if self.wait_timer <= 0:
                            self.scene.fade_alpha = self.scene.fade_target
                            self._advance_vm()

                if self.visible_chars < len(self.current_text):
                    if self._is_skipping() or self.settings.text_speed_cps == 0:
                        self.visible_chars = len(self.current_text)
                    else:
                        self.char_accum += dt * self.settings.text_speed_cps
                        add = int(self.char_accum)
                        if add > 0:
                            self.char_accum -= add
                            self.visible_chars = min(len(self.current_text), self.visible_chars + add)

                if (
                    self.settings.texthooker
                    and not self._hooked_for_line
                    and self.current_text
                    and self.visible_chars >= len(self.current_text)
                    and not self._is_skipping()
                ):
                    copy_text(self.current_text)
                    self._hooked_for_line = True

                if self._is_skipping() and self.waiting_click and not self.active_choices:
                    self.skip_timer += dt
                    if self.skip_timer >= 0.033:
                        self.skip_timer = 0.0
                        self._on_advance_action()
                elif (
                    self.auto_mode
                    and self.waiting_click
                    and not self.active_choices
                    and self.visible_chars >= len(self.current_text)
                    and not self.audio.is_voice_playing()
                ):
                    self.auto_timer += dt * 1000.0
                    if self.auto_timer >= self.settings.auto_delay_ms:
                        self.auto_timer = 0.0
                        self._on_advance_action()

            # --- Render in-game ---
            vp = self.scene.render_to(self.screen)
            last_vp = vp
            if self.ui.mode == "adv":
                if self.active_choices:
                    choice_rects = self.ui.draw_choices(self.screen, vp, self.active_choices, mouse_pos, self.choice_cursor)
                else:
                    self.ui.draw_textbox(
                        self.screen,
                        vp,
                        self.current_text,
                        self.visible_chars,
                        self.waiting_click,
                        self.auto_mode,
                        self._is_skipping(),
                        pygame.time.get_ticks(),
                        title_assets=self.scene.get_title_assets(),
                        nameplate=self.scene.get_nameplate(self.speaker_id),
                        textbox_mode=self.textbox_mode,
                        ips_ready=self.ips_ready,
                        mouse_pos=mouse_pos,
                    )
                if self._is_skipping() and not self.ui.hidden:
                    self.ui.draw_skip_indicator(
                        self.screen,
                        vp,
                        pygame.time.get_ticks(),
                        is_force=self._is_force_skipping(),
                        read_only=self.settings.skip_read_only,
                    )
            elif self.ui.mode == "backlog":
                voice_hits = self.ui.draw_backlog(self.screen, vp, self.backlog, mouse_pos)
            elif self.ui.mode == "menu":
                self.ui.menu_open_t = min(1.0, self.ui.menu_open_t + dt / 0.18)
                self.ui.menu_ripple_t += dt
                menu_rects = self.ui.draw_menu(
                    self.screen, vp, mouse_pos, title_assets=self.scene.get_title_assets(), tick_ms=pygame.time.get_ticks()
                )
            elif self.ui.mode == "flowchart" and self._flowchart_viewer is not None:
                self._flowchart_viewer.update(dt)
                self._flowchart_viewer.draw(
                    self.screen,
                    vp,
                    self._get_visited_a0_blocks(),
                    self._get_visited_e0_flags(),
                    self.stats.play_seconds,
                    self.ui.get_font,
                    pygame.time.get_ticks(),
                    current_ram_e0=self._get_current_ram_e0_flags(),
                )
            elif self.ui.mode in ("save", "load"):
                title = "Save" if self.ui.mode == "save" else "Load"
                sl_bg = self.scene.get_title_bg() if self.ui.return_mode == "title" else None
                route_rate = int(min(100, round(len(self._get_visited_a0_blocks()) * 100.0 / 98.0)))
                bidx = getattr(self, "_bonus_index", None)
                cg_total = max(1, len(bidx.event_cgs)) if (bidx is not None and bidx.event_cgs) else 192
                cg_rate = int(min(100, round(len(set(self.stats.seen_cgs)) * 100.0 / cg_total)))
                stats_summary = {
                    "route_rate": route_rate,
                    "clears": self.stats.clears,
                    "cg_rate": cg_rate,
                    "play_seconds": self.stats.play_seconds,
                }
                save_rects = self.ui.draw_save_load(
                    self.screen,
                    vp,
                    title,
                    self._get_saves_cached(),
                    mouse_pos,
                    bg_surf=sl_bg,
                    thumb_fn=lambda st: self.scene.get_save_thumb(st.bg_id, st.sprites, st.sprite_layers, st.grayscale),
                    title_assets=self.scene.get_title_assets(),
                    stats_summary=stats_summary,
                )
            elif self.ui.mode == "options":
                self.ui.opt_open_t = min(1.0, self.ui.opt_open_t + dt / 0.18)
                self.ui.opt_idle_t += dt
                opt_bg = self.scene.get_title_bg() if self.ui.return_mode == "title" else None
                opt_rects = self.ui.draw_options(
                    self.screen,
                    vp,
                    mouse_pos,
                    bg_surf=opt_bg,
                    title_assets=self.scene.get_title_assets(),
                )

            self.ui.draw_toast(self.screen, vp)
            pygame.display.flip()

        self._stop_opening_movie()
        self._sync_system_data_from_ram()
        save_read_lines(self.read_lines)
        save_stats(self.stats)
        self.iso.close()
        pygame.quit()
