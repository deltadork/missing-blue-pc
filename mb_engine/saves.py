"""Save/load, quicksave (F5/F9), settings, and read-line tracking in %APPDATA%\\MissingBluePort\\."""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .vm import ScriptVM


def get_save_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    d = Path(appdata) / "MissingBluePort"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Settings:
    text_speed_cps: int = 60          # 0 = instant
    auto_delay_ms: int = 1200         # wait after voice finishes
    fast_pacing: bool = True          # shorten long PS2 waits/fades
    skip_read_only: bool = True       # E auto-skip skips only read text (Ctrl always force-skips)
    skip_stop_on_choice: bool = True  # stop auto-skip mode completely when a choice appears
    texthooker: bool = False          # copy each line to clipboard
    bgm_volume: float = 0.65
    voice_volume: float = 0.90
    sfx_volume: float = 0.75
    font_index: int = 0
    fullscreen: bool = False
    iso_path: str = ""


def load_settings() -> Settings:
    p = get_save_dir() / "settings.json"
    if not p.is_file():
        return Settings()
    try:
        raw = json.loads(p.read_text("utf-8-sig"))
        s = Settings()
        for k, v in raw.items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s
    except Exception:
        return Settings()


def save_settings(s: Settings) -> None:
    p = get_save_dir() / "settings.json"
    p.write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


@dataclass
class SaveState:
    slot: int
    timestamp: float
    script_id: int
    pc: int
    flags: int
    call_stack: List[int]
    ram_b64: str
    bg_id: Optional[int]
    sprites: Dict[int, int]  # slot -> char_id
    bgm_id: Optional[int]
    preview_text: str
    speaker_id: int = 0
    textbox_mode: int = 1
    full_text: str = ""
    grayscale: bool = False
    water_fx: int = 0
    ips_armed: bool = False
    in_ips_callback: bool = False
    callback_pc: Optional[int] = None
    pending_clear: bool = True
    pending_newline: bool = False
    sprite_layers: Dict[int, int] = field(default_factory=dict)
    tint_color: Optional[List[int]] = None
    particle_mode: int = 0


def capture_save(
    slot: int,
    vm: ScriptVM,
    bg_id: Optional[int],
    sprites: Dict[int, int],
    bgm_id: Optional[int],
    preview_text: str,
    speaker_id: int = 0,
    textbox_mode: int = 1,
    grayscale: bool = False,
    water_fx: int = 0,
    pending_clear: bool = True,
    pending_newline: bool = False,
    sprite_layers: Optional[Dict[int, int]] = None,
    tint_color: Optional[Tuple[int, int, int, int]] = None,
    particle_mode: int = 0,
) -> SaveState:
    return SaveState(
        slot=slot,
        timestamp=time.time(),
        script_id=vm.script_id,
        pc=vm.pc,
        flags=vm.flags,
        call_stack=list(vm.call_stack),
        ram_b64=base64.b64encode(bytes(vm.ram)).decode("ascii"),
        bg_id=bg_id,
        sprites=dict(sprites),
        bgm_id=bgm_id,
        preview_text=preview_text[:80],
        speaker_id=speaker_id,
        textbox_mode=textbox_mode,
        full_text=preview_text,
        grayscale=grayscale,
        water_fx=water_fx,
        ips_armed=vm.ips_armed,
        in_ips_callback=vm.in_ips_callback,
        callback_pc=vm.callback_pc,
        pending_clear=pending_clear,
        pending_newline=pending_newline,
        sprite_layers=dict(sprite_layers or {}),
        tint_color=list(tint_color) if tint_color is not None else None,
        particle_mode=particle_mode,
    )


def write_save(state: SaveState) -> None:
    p = get_save_dir() / f"save_{state.slot:02d}.json"
    p.write_text(json.dumps(asdict(state), ensure_ascii=False, indent=2), encoding="utf-8")


def read_save(slot: int) -> Optional[SaveState]:
    p = get_save_dir() / f"save_{slot:02d}.json"
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text("utf-8"))
        d["sprites"] = {int(k): int(v) for k, v in d.get("sprites", {}).items()}
        if "sprite_layers" in d and isinstance(d["sprite_layers"], dict):
            d["sprite_layers"] = {int(k): int(v) for k, v in d["sprite_layers"].items()}
        return SaveState(**d)
    except Exception:
        return None


def list_saves(num_slots: int = 101) -> List[Optional[SaveState]]:
    return [read_save(i) for i in range(num_slots)]


def load_read_lines() -> Set[Tuple[int, int]]:
    p = get_save_dir() / "read_lines.json"
    if not p.is_file():
        return set()
    try:
        return {tuple(pair) for pair in json.loads(p.read_text("utf-8"))}
    except Exception:
        return set()


def save_read_lines(seen: Set[Tuple[int, int]]) -> None:
    p = get_save_dir() / "read_lines.json"
    p.write_text(json.dumps([list(x) for x in sorted(seen)]), encoding="utf-8")


@dataclass
class StatsData:
    play_seconds: float = 0.0
    clears: int = 0
    seen_bgs: List[int] = field(default_factory=list)
    seen_scripts: List[int] = field(default_factory=list)
    seen_blocks: List[int] = field(default_factory=list)
    seen_scenes: List[int] = field(default_factory=list)
    cleared_endings: List[int] = field(default_factory=list)
    seen_cgs: List[int] = field(default_factory=list)


def load_stats() -> StatsData:
    p = get_save_dir() / "stats.json"
    if not p.is_file():
        return StatsData()
    try:
        raw = json.loads(p.read_text("utf-8-sig"))
        return StatsData(
            play_seconds=float(raw.get("play_seconds", 0.0)),
            clears=int(raw.get("clears", 0)),
            seen_bgs=[int(x) for x in raw.get("seen_bgs", [])],
            seen_scripts=[int(x) for x in raw.get("seen_scripts", [])],
            seen_blocks=[int(x) for x in raw.get("seen_blocks", [])],
            seen_scenes=[int(x) for x in raw.get("seen_scenes", [])],
            cleared_endings=[int(x) for x in raw.get("cleared_endings", [])],
            seen_cgs=[int(x) for x in raw.get("seen_cgs", [])],
        )
    except Exception:
        return StatsData()


def save_stats(st: StatsData) -> None:
    p = get_save_dir() / "stats.json"
    p.write_text(json.dumps(asdict(st), indent=2), encoding="utf-8")
