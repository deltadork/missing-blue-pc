"""Ending movie tables (SLPS_250.51 @ 0x1a2090 / 0x19a220) and Bonus gallery/voice indexers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame

from .image import decode_tim2
from .iso import PfwArchive
from .lzss import decompress_pfw3
from .script import parse_script, read_u16

# Exact route_idx -> AQDATA index table from SLPS_250.51 @ 0x19a220
ROUTE_AQDATA_TABLE: Tuple[int, ...] = (34, 35, 33, 36, 38, 29, 37, 32, 28, 30, 31, 27, 26)

# Exact ending_id (0..50) -> route_idx (0..12) from SLPS_250.51 @ 0x163ed0 / 0x1a2090
_ROUTE_ENDINGS: Dict[int, Tuple[int, ...]] = {
    0: (33, 34),
    1: (16, 17, 19),
    2: (29, 30, 31),
    3: (40, 41),
    4: (35, 36),
    5: (20, 21, 39),
    6: (8, 9, 49),
    7: (2, 3, 4, 47),
    8: (25, 26, 46),
    9: (43,),
    10: (44,),
    11: (48,),
    12: (0, 1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 18, 22, 23, 24, 27, 28, 32, 37, 38, 42, 45, 50),
}

ENDING_TO_ROUTE: Dict[int, int] = {
    eid: ridx for ridx, eids in _ROUTE_ENDINGS.items() for eid in eids
}


def get_ending_pack(ending_id: int) -> Tuple[int, int, int]:
    """Return (route_idx, aqdata_idx, mvp_audio_idx) for a 0x2B ending ID (0..50)."""
    ridx = ENDING_TO_ROUTE.get(ending_id, 12)
    aq_idx = ROUTE_AQDATA_TABLE[ridx] if 0 <= ridx < len(ROUTE_AQDATA_TABLE) else 26
    # AQMVP[11] = Good/True vocal ending theme; AQMVP[12] = Normal/Other vocal ending theme
    mvp_audio = 12 if ridx == 12 else 11
    return ridx, aq_idx, mvp_audio


def load_ending_slides(data_arc: PfwArchive, aqdata_idx: int) -> List[pygame.Surface]:
    """Decode all non-dummy (>32x32) TIM2 ending credit slides from AQDATA[26..38]."""
    slides: List[pygame.Surface] = []
    if not (0 <= aqdata_idx < len(data_arc)):
        return slides
    dec = decompress_pfw3(data_arc.read_raw(aqdata_idx))
    pos = 0
    while True:
        t = dec.find(b"TIM2", pos)
        if t < 0:
            break
        try:
            rgba = decode_tim2(dec[t:])
            h, w, _ = rgba.shape
            if w > 32 and h > 32:
                surf = pygame.image.frombuffer(rgba.tobytes(), (w, h), "RGBA").convert_alpha()
                slides.append(surf)
        except Exception:
            pass
        pos = t + 4
    return slides


@dataclass
class BonusIndex:
    """Pre-indexed Bonus Gallery & Voice Test character groups from AQEXE[0..20]."""
    # Official 0x01C8 Event CGs: list of (cg_bit, bg_id, script_id)
    event_cgs: List[Tuple[int, int, int]] = field(default_factory=list)
    # Event CGs grouped by script/chapter bucket: (label, [(cg_bit, bg_id), ...])
    cg_tabs: List[Tuple[str, List[Tuple[int, int]]]] = field(default_factory=list)
    # Voiced character tabs: (speaker_id, [voice_ids...])
    voice_tabs: List[Tuple[int, List[int]]] = field(default_factory=list)


def build_bonus_index(exe_arc: PfwArchive) -> BonusIndex:
    """Scan AQEXE[0..20] once to build Event CG tabs and per-character Voice.Test tabs."""
    cg_map: Dict[int, Tuple[int, int]] = {}  # cg_bit -> (bg_id, script_id)
    spk_voices: Dict[int, set] = {}

    for sid in range(min(21, len(exe_arc))):
        try:
            insns = parse_script(decompress_pfw3(exe_arc.read_raw(sid)))
        except Exception:
            continue
        last_bg: Optional[int] = None
        cur_spk = 0
        for idx, ins in enumerate(insns):
            op = ins.opcode
            if op in (0x50, 0x51):
                last_bg = read_u16(ins.raw_args, 0) & 0x0FFF
            elif op == 0x03 and read_u16(ins.raw_args, 0) == 0x01C8:
                bit = read_u16(ins.raw_args, 2)
                bg = last_bg
                for j in range(1, 8):
                    if idx + j < len(insns) and insns[idx + j].opcode in (0x50, 0x51):
                        bg = read_u16(insns[idx + j].raw_args, 0) & 0x0FFF
                        break
                if bg is not None and bit not in cg_map:
                    cg_map[bit] = (bg, sid)
            elif op == 0x3A:
                cur_spk = ins.raw_args[0] & 0x7F
            elif op == 0x30 and ins.raw_args[0] in (0, 1):
                cur_spk = 0
            elif op == 0x65:
                vid = read_u16(ins.raw_args, 0)
                if cur_spk > 0:
                    spk_voices.setdefault(cur_spk, set()).add(vid)

    event_cgs = [(bit, bg, sid) for bit, (bg, sid) in sorted(cg_map.items())]

    # Group Event CGs into clean chapter/route tabs without spoilers
    buckets: List[Tuple[str, Tuple[int, ...]]] = [
        ("ALL CG", tuple(range(21))),
        ("序盤 (0-6)", (0, 1, 2, 3, 4, 5, 6)),
        ("中盤 (7-12)", (7, 8, 9, 10, 11, 12)),
        ("終盤 (13-17)", (13, 14, 15, 16, 17)),
        ("結末 (18-20)", (18, 19, 20)),
    ]
    cg_tabs: List[Tuple[str, List[Tuple[int, int]]]] = []
    for lbl, sids in buckets:
        sid_set = set(sids)
        items = [(bit, bg) for bit, bg, sid in event_cgs if sid in sid_set]
        if items or lbl == "ALL CG":
            cg_tabs.append((lbl, items))

    # Top 12 main voiced characters (excluding narrator/misc 54) sorted by line count
    ranked = sorted(
        [(spk, sorted(vids)) for spk, vids in spk_voices.items() if spk != 54 and len(vids) >= 80],
        key=lambda kv: -len(kv[1]),
    )[:12]

    return BonusIndex(event_cgs=event_cgs, cg_tabs=cg_tabs, voice_tabs=ranked)
