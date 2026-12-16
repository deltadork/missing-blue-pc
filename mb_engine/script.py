"""AX script bytecode parser and opcode definitions for Missing Blue (AQEXE.PFW)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Opcode mnemonic table (reversed from SLPS_250.51 @ 0x001395f8 / 0x0019aa30)
OP_NAMES: Dict[int, str] = {
    0x00: "NOP_YIELD",
    0x01: "MOV_VV",
    0x02: "MOV_VI",
    0x03: "BSET_VI",
    0x04: "BCLR_VI",
    0x05: "ADD_VVV",
    0x06: "SUB_VVV",
    0x07: "MUL_VVV",
    0x08: "DIV_VVV",
    0x09: "OR_VVV",
    0x0A: "AND_VVV",
    0x0B: "XOR_VVV",
    0x0C: "ADD_VVI",
    0x0D: "SUB_VVI",
    0x0E: "MUL_VVI",
    0x0F: "DIV_VVI",
    0x10: "OR_VVI",
    0x11: "AND_VVI",
    0x12: "XOR_VVI",
    0x13: "RSUB_VIV",
    0x14: "RDIV_VIV",
    0x15: "MOD_VVI",
    0x16: "CMP_VV",
    0x17: "CMP_VI",
    0x18: "BTST_VI",
    0x19: "JMP",
    0x1A: "JEQ",
    0x1B: "JNE",
    0x1C: "JGT",
    0x1D: "JLT",
    0x1E: "JGE",
    0x1F: "JLE",
    0x20: "CALL",
    0x21: "SWITCH_JMP",
    0x22: "SWITCH_CALL",
    0x23: "RET",
    0x24: "NOP_24",
    0x25: "NOP_25",
    0x2B: "SYS_MODE",
    0x2C: "WAIT_SKIP",
    0x2D: "WAIT",
    0x2E: "RAND_VI",
    0x2F: "SYS_EVENT",
    0x30: "TEXTBOX_MODE",
    0x31: "TEXT_STR",
    0x32: "TEXT_CHAR",
    0x33: "TEXT_NL",
    0x34: "TEXT_CLEAR",
    0x35: "TEXT_SPEED",
    0x36: "TEXT_STYLE",
    0x37: "PRINT_VAR",
    0x38: "PRINT_VAR_FMT",
    0x39: "CHOICE_ADD",
    0x3A: "TEXT_X",
    0x3B: "TEXT_Y",
    0x40: "WAIT_CLICK",
    0x41: "WAIT_CLICK_NL",
    0x42: "WAIT_CLICK_CLR",
    0x43: "CHOICE_WAIT",
    0x44: "SET_CALLBACK",
    0x45: "WAIT_45",
    0x50: "BG_LOAD",
    0x51: "BG_LOAD_FX",
    0x52: "BG_MODE",
    0x53: "WIPE_SET",
    0x54: "OVERLAY_LOAD",
    0x55: "CHAR_SHOW",
    0x56: "CHAR_HIDE",
    0x57: "CHAR_SPEED",
    0x58: "SCREEN_FX",
    0x60: "BGM_PLAY",
    0x61: "BGM_FADE_PLAY",
    0x62: "BGM_STOP",
    0x63: "BGM_FADE_OUT",
    0x64: "SFX_PLAY",
    0x65: "VOICE_PLAY",
    0x66: "VOICE_STOP",
    0x70: "ARGMAX",
    0x71: "ARGMIN",
    0x72: "SYS_72",
    0x73: "FLAG_BIT30",
}

FIXED_ARG_SIZES: Dict[int, int] = {
    0x00: 0, 0x01: 4, 0x02: 4, 0x03: 4, 0x04: 4,
    0x05: 6, 0x06: 6, 0x07: 6, 0x08: 6, 0x09: 6, 0x0A: 6, 0x0B: 6,
    0x0C: 6, 0x0D: 6, 0x0E: 6, 0x0F: 6, 0x10: 6, 0x11: 6, 0x12: 6, 0x13: 6, 0x14: 6, 0x15: 6,
    0x16: 4, 0x17: 4, 0x18: 4,
    0x19: 3, 0x1A: 3, 0x1B: 3, 0x1C: 3, 0x1D: 3, 0x1E: 3, 0x1F: 3, 0x20: 3,
    0x23: 0, 0x24: 0, 0x25: 0,
    0x2B: 1, 0x2C: 2, 0x2D: 2, 0x2E: 4, 0x2F: 1,
    0x30: 1, 0x32: 2, 0x33: 0, 0x34: 0, 0x35: 1, 0x36: 1, 0x37: 2, 0x38: 2, 0x39: 1, 0x3A: 1, 0x3B: 1,
    0x40: 0, 0x41: 0, 0x42: 0, 0x43: 2, 0x44: 3, 0x45: 2,
    0x50: 2, 0x51: 2, 0x52: 1, 0x53: 1, 0x54: 2, 0x55: 2, 0x56: 1, 0x57: 1, 0x58: 2,
    0x60: 1, 0x61: 1, 0x62: 0, 0x63: 0, 0x64: 1, 0x65: 2, 0x66: 0,
    0x72: 1, 0x73: 1,
}


@dataclass(frozen=True)
class Instruction:
    offset: int
    opcode: int
    size: int
    raw_args: bytes

    @property
    def name(self) -> str:
        return OP_NAMES.get(self.opcode, f"OP_{self.opcode:02X}")


def read_u16(buf: bytes | memoryview, pos: int) -> int:
    return struct.unpack_from("<H", buf, pos)[0]


def read_u24(buf: bytes | memoryview, pos: int) -> int:
    return buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)


def parse_ax_header(data: bytes | memoryview) -> Tuple[int, int]:
    """Verify AX magic and return (version_u16, entry_offset)."""
    if len(data) < 8 or data[:2] != b"AX":
        raise ValueError(f"Not an AX script: magic={bytes(data[:2])!r}")
    ver = struct.unpack_from("<H", data, 2)[0]
    entry = struct.unpack_from("<I", data, 4)[0]
    return ver, entry


def decode_ax_string(raw_sjis: bytes) -> str:
    """Decode a Shift-JIS string from an AX 0x31 opcode."""
    return raw_sjis.decode("cp932", errors="replace")


def parse_script(data: bytes | memoryview) -> List[Instruction]:
    """Parse an entire decompressed AX script into Instructions."""
    _ver, entry = parse_ax_header(data)
    pos = entry
    n = len(data)
    out: List[Instruction] = []

    while pos < n:
        start = pos
        op = data[pos]
        pos += 1
        if op == 0x31:
            # Exact 0x139120 loop: 2 bytes per non-null char, 1-byte null terminator
            str_start = pos
            while pos < n:
                if data[pos] == 0:
                    str_end = pos
                    pos += 1
                    break
                pos += 2
            else:
                str_end = n
            out.append(Instruction(start, op, pos - start, bytes(data[str_start:str_end])))
        elif op in (0x21, 0x22):
            cnt = data[pos + 2]
            arg_len = 3 + 3 * cnt
            out.append(Instruction(start, op, 1 + arg_len, bytes(data[pos : pos + arg_len])))
            pos += arg_len
        elif op in (0x70, 0x71):
            cnt = data[pos + 2]
            arg_len = 3 + 2 * cnt
            out.append(Instruction(start, op, 1 + arg_len, bytes(data[pos : pos + arg_len])))
            pos += arg_len
        elif op in FIXED_ARG_SIZES:
            arg_len = FIXED_ARG_SIZES[op]
            out.append(Instruction(start, op, 1 + arg_len, bytes(data[pos : pos + arg_len])))
            pos += arg_len
        else:
            raise ValueError(f"Unknown opcode 0x{op:02x} at offset 0x{start:x}")

    return out
