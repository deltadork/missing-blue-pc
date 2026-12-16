"""Sony PS2 SCEI HD/BD/SQ sequenced music parser & renderer for AQBGM.PFW."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio_vag import decode_spu2_adpcm


@dataclass
class VagInfo:
    offset: int
    sample_rate: int
    loop: bool


@dataclass
class SampleSplit:
    vag_index: int
    vel_low: int
    vel_high: int
    crossfade: int
    adsr1: int
    adsr2: int
    key_low: int
    key_center: int
    key_high: int
    key_shift: int
    fine_tune: int
    volume: int
    pan: int


@dataclass
class ProgSplit:
    sset_idx: int
    key_low: int
    key_high: int
    volume: int
    pan: int


@dataclass
class ProgramBank:
    vagi: List[VagInfo] = field(default_factory=list)
    samples: List[SampleSplit] = field(default_factory=list)
    sample_sets: List[List[int]] = field(default_factory=list)  # list of sample indices
    programs: Dict[int, List[ProgSplit]] = field(default_factory=dict)  # prog_id -> list of ProgSplit


def _iter_iecs_chunks(data: bytes | memoryview) -> Dict[str, Tuple[int, int]]:
    chunks: Dict[str, Tuple[int, int]] = {}
    pos = 0
    n = len(data)
    while pos + 12 <= n:
        if data[pos : pos + 4] != b"IECS":
            break
        tag = bytes(data[pos : pos + 8]).decode("ascii", "ignore")
        sz = struct.unpack_from("<I", data, pos + 8)[0]
        chunks[tag] = (pos, sz)
        if sz <= 0:
            break
        pos += sz
    return chunks


def parse_hd(hd_data: bytes | memoryview) -> ProgramBank:
    """Parse a Sony PS2 SCEI .HD soundbank header."""
    chunks = _iter_iecs_chunks(hd_data)
    bank = ProgramBank()

    # 1. IECSigaV (Vagi chunk: VAG sample offsets & sample rates)
    if "IECSigaV" in chunks:
        base, _sz = chunks["IECSigaV"]
        max_idx = struct.unpack_from("<I", hd_data, base + 12)[0]
        for i in range(max_idx + 1):
            rel = struct.unpack_from("<I", hd_data, base + 16 + i * 4)[0]
            if rel == 0xFFFFFFFF:
                bank.vagi.append(VagInfo(0, 44100, False))
                continue
            off = base + rel
            vag_off, srate = struct.unpack_from("<IH", hd_data, off)
            flags = hd_data[off + 6] if off + 7 <= len(hd_data) else 0
            bank.vagi.append(VagInfo(offset=vag_off, sample_rate=srate or 44100, loop=bool(flags & 1)))

    # 2. IECSlpmS (Smpl chunk: sample descriptors)
    if "IECSlpmS" in chunks:
        base, _sz = chunks["IECSlpmS"]
        max_idx = struct.unpack_from("<I", hd_data, base + 12)[0]
        for i in range(max_idx + 1):
            rel = struct.unpack_from("<I", hd_data, base + 16 + i * 4)[0]
            if rel == 0xFFFFFFFF:
                bank.samples.append(SampleSplit(0, 0, 127, 0, 0, 0, 0, 60, 127, 0, 0, 127, 64))
                continue
            off = base + rel
            # SCEI SmplChunk entry (42 bytes)
            vag_idx = struct.unpack_from("<H", hd_data, off)[0]
            vel_low = hd_data[off + 2] if off + 2 < len(hd_data) else 0
            vel_xfade = hd_data[off + 3] if off + 3 < len(hd_data) else 0
            vel_high = hd_data[off + 4] if off + 4 < len(hd_data) else 127
            key_center = hd_data[off + 11] if off + 11 < len(hd_data) else 60
            fine_tune = struct.unpack_from("<b", hd_data, off + 12)[0] if off + 12 < len(hd_data) else 0
            pan = hd_data[off + 13] if off + 13 < len(hd_data) else 64
            vol = hd_data[off + 16] if off + 16 < len(hd_data) else 100
            adsr1, adsr2 = struct.unpack_from("<HH", hd_data, off + 18)
            bank.samples.append(
                SampleSplit(
                    vag_index=vag_idx,
                    vel_low=vel_low,
                    vel_high=vel_high or 127,
                    crossfade=vel_xfade,
                    adsr1=adsr1,
                    adsr2=adsr2,
                    key_low=0,
                    key_center=key_center if key_center > 0 else 60,
                    key_high=127,
                    key_shift=0,
                    fine_tune=fine_tune,
                    volume=vol or 100,
                    pan=pan,
                )
            )

    # 3. IECStesS (Sset chunk: sample sets)
    if "IECStesS" in chunks:
        base, _sz = chunks["IECStesS"]
        max_idx = struct.unpack_from("<I", hd_data, base + 12)[0]
        for i in range(max_idx + 1):
            rel = struct.unpack_from("<I", hd_data, base + 16 + i * 4)[0]
            if rel == 0xFFFFFFFF:
                bank.sample_sets.append([])
                continue
            off = base + rel
            n_samples = hd_data[off + 3]
            idxs = list(struct.unpack_from(f"<{n_samples}H", hd_data, off + 4))
            bank.sample_sets.append(idxs)

    # 4. IECSgorP (Prog chunk: MIDI programs -> split/sample sets)
    if "IECSgorP" in chunks:
        base, _sz = chunks["IECSgorP"]
        max_idx = struct.unpack_from("<I", hd_data, base + 12)[0]
        for i in range(max_idx + 1):
            rel = struct.unpack_from("<I", hd_data, base + 16 + i * 4)[0]
            if rel == 0xFFFFFFFF:
                continue
            off = base + rel
            split_off = struct.unpack_from("<I", hd_data, off)[0]
            n_splits = hd_data[off + 4]
            prog_vol = hd_data[off + 6] if off + 6 < len(hd_data) else 100
            splits: List[ProgSplit] = []
            for s in range(n_splits):
                soff = off + split_off + s * 20
                if soff + 20 <= len(hd_data):
                    sset_idx = struct.unpack_from("<H", hd_data, soff)[0]
                    k_lo = hd_data[soff + 2]
                    k_hi = hd_data[soff + 4]
                    s_vol = hd_data[soff + 16] or 100
                    vol = max(1, int(round((prog_vol / 100.0) * s_vol)))
                    pan = hd_data[soff + 17]
                    splits.append(ProgSplit(sset_idx=sset_idx, key_low=k_lo, key_high=k_hi, volume=vol, pan=pan))
            bank.programs[i] = splits

    return bank


@dataclass
class MidiEvent:
    tick: int
    status: int
    data1: int
    data2: int


@dataclass
class SequenceData:
    tpqn: int
    events: List[MidiEvent]
    tempo_changes: List[Tuple[int, int]]  # (tick, us_per_quarter)
    loop_start_tick: Optional[int] = None
    loop_end_tick: Optional[int] = None


def _read_vlq(data: bytes | memoryview, pos: int) -> Tuple[int, int]:
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_sq(sq_data: bytes | memoryview) -> SequenceData:
    """Parse a Sony PS2 SCEI .SQ sequence file (IECSidiM chunk, zero-delta compressed MIDI)."""
    chunks = _iter_iecs_chunks(sq_data)
    if "IECSidiM" not in chunks:
        raise ValueError("SQ data missing IECSidiM chunk")

    base, size = chunks["IECSidiM"]
    first_rel = struct.unpack_from("<I", sq_data, base + 16)[0]
    m_off = base + first_rel
    # SCEI MidiDataBlock: u32 data_rel_off (usually 6), u16 tpqn, then compressed MIDI stream
    data_rel = struct.unpack_from("<I", sq_data, m_off)[0]
    tpqn = struct.unpack_from("<H", sq_data, m_off + 4)[0] or 480
    pos = m_off + data_rel
    end = min(len(sq_data), base + size)

    tick = 0
    running_status = 0
    zero_delta_next = False
    events: List[MidiEvent] = []
    tempos: List[Tuple[int, int]] = [(0, 500000)]

    while pos < end:
        if not zero_delta_next:
            delta, pos = _read_vlq(sq_data, pos)
            tick += delta
        zero_delta_next = False
        if pos >= end:
            break

        b = sq_data[pos]
        if b & 0x80:
            status = b
            pos += 1
            if status < 0xF0:
                running_status = status
        else:
            status = running_status

        if status == 0xFF:  # Meta event
            if pos >= end:
                break
            meta_type = sq_data[pos]
            pos += 1
            if meta_type == 0x2F:  # End of track
                break
            mlen, pos = _read_vlq(sq_data, pos)
            mdata = sq_data[pos : pos + mlen]
            pos += mlen
            if meta_type == 0x51 and len(mdata) == 3:
                us_per_q = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                tempos.append((tick, us_per_q))
        elif status in (0xF0, 0xF7):  # SysEx
            slen, pos = _read_vlq(sq_data, pos)
            pos += slen
        elif 0x80 <= status <= 0xEF:
            hi = status & 0xF0
            if hi in (0x80, 0xC0, 0xD0):
                raw_d1 = sq_data[pos] if pos < end else 0
                pos += 1
                zero_delta_next = bool(raw_d1 & 0x80)
                events.append(MidiEvent(tick, status, raw_d1 & 0x7F, 0))
            else:
                d1 = sq_data[pos] if pos < end else 0
                raw_d2 = sq_data[pos + 1] if pos + 1 < end else 0
                pos += 2
                zero_delta_next = bool(raw_d2 & 0x80)
                events.append(MidiEvent(tick, status, d1 & 0x7F, raw_d2 & 0x7F))
        else:
            break

    return SequenceData(tpqn=tpqn, events=events, tempo_changes=tempos)


def decode_bd_samples(bd_data: bytes | memoryview, bank: ProgramBank) -> List[Tuple[np.ndarray, Optional[int], Optional[int], int]]:
    """Decode all VAG samples in a .BD archive using offsets from ProgramBank.vagi."""
    out: List[Tuple[np.ndarray, Optional[int], Optional[int], int]] = []
    n = len(bd_data)
    for i, vi in enumerate(bank.vagi):
        start = vi.offset
        # End at next valid VAG offset or end of BD
        next_offs = [v.offset for v in bank.vagi[i + 1 :] if v.offset > start]
        end = min(next_offs) if next_offs else n
        pcm, ls, le = decode_spu2_adpcm(bd_data[start:end], stop_on_end_flag=True)
        out.append((pcm, ls, le, vi.sample_rate))
    return out
