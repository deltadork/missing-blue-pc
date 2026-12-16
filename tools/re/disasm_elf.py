"""MIPS R5900 disassembly helper for SLPS_250.51."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import List, Tuple

import capstone

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mb_engine.iso import MissingBlueIso, find_iso

TEXT_VADDR = 0x00100000
TEXT_FOFF = 0x1000
TEXT_SIZE = 0x8F6E8
DATA_VADDR = 0x00190300
DATA_FOFF = 0x91300


class Ps2Elf:
    def __init__(self, data: bytes):
        self.data = data
        self.base_vaddr = 0x00100000
        self.base_foff = 0x1000
        self.filesz = 0xA5234
        self.md = capstone.Cs(capstone.CS_ARCH_MIPS, capstone.CS_MODE_MIPS64 | capstone.CS_MODE_LITTLE_ENDIAN)

    def vaddr_to_foff(self, vaddr: int) -> int:
        return self.base_foff + (vaddr - self.base_vaddr)

    def read_vaddr(self, vaddr: int, size: int) -> bytes:
        foff = self.vaddr_to_foff(vaddr)
        return self.data[foff : foff + size]

    def read_u32(self, vaddr: int) -> int:
        return struct.unpack("<I", self.read_vaddr(vaddr, 4))[0]

    def find_string_vaddrs(self, needle: bytes) -> List[int]:
        res = []
        start = self.base_foff
        end = self.base_foff + self.filesz
        pos = start
        while True:
            idx = self.data.find(needle, pos, end)
            if idx == -1:
                break
            res.append(self.base_vaddr + (idx - self.base_foff))
            pos = idx + 1
        return res

    def find_lui_addiu_refs(self, target_vaddr: int) -> List[int]:
        """Find MIPS lui + addiu/ori pairs loading target_vaddr."""
        hi = (target_vaddr >> 16) & 0xFFFF
        lo = target_vaddr & 0xFFFF
        if lo >= 0x8000:
            hi = (hi + 1) & 0xFFFF
        refs = []
        text = self.read_vaddr(TEXT_VADDR, TEXT_SIZE)
        for off in range(0, len(text) - 4, 4):
            insn = struct.unpack_from("<I", text, off)[0]
            op = (insn >> 26) & 0x3F
            if op == 0x0F and (insn & 0xFFFF) == hi:  # lui
                rt = (insn >> 16) & 0x1F
                # scan next 12 instructions for addiu/ori/lw/etc using rt and lo
                for j in range(1, 13):
                    if off + j * 4 >= len(text):
                        break
                    i2 = struct.unpack_from("<I", text, off + j * 4)[0]
                    op2 = (i2 >> 26) & 0x3F
                    rs2 = (i2 >> 21) & 0x1F
                    imm2 = i2 & 0xFFFF
                    if rs2 == rt and imm2 == lo and op2 in (0x09, 0x0D, 0x23, 0x20, 0x24, 0x21, 0x25):
                        refs.append(TEXT_VADDR + off)
                        break
        return refs

    def find_imm16(self, imm: int) -> List[int]:
        refs = []
        text = self.read_vaddr(TEXT_VADDR, TEXT_SIZE)
        for off in range(0, len(text), 4):
            insn = struct.unpack_from("<I", text, off)[0]
            if (insn & 0xFFFF) == (imm & 0xFFFF):
                refs.append(TEXT_VADDR + off)
        return refs

    def disasm(self, vaddr: int, count: int = 80) -> List[Tuple[int, str, str]]:
        out: List[Tuple[int, str, str]] = []
        cur = vaddr
        end = vaddr + count * 4
        while cur < end:
            code = self.read_vaddr(cur, end - cur)
            decoded = list(self.md.disasm(code, cur))
            for ins in decoded:
                out.append((ins.address, ins.mnemonic, ins.op_str))
            if decoded:
                cur = decoded[-1].address + 4
            if cur < end:
                # Skip one R5900-specific instruction that capstone couldn't decode
                word = self.read_u32(cur)
                out.append((cur, ".word", f"0x{word:08x}"))
                cur += 4
        return out

    def print_disasm(self, vaddr: int, count: int = 80) -> None:
        for addr, mnem, ops in self.disasm(vaddr, count):
            print(f"  0x{addr:08x}: {mnem:8s} {ops}")


def load_elf() -> Ps2Elf:
    with MissingBlueIso(find_iso()) as iso:
        return Ps2Elf(iso.read_file("SLPS_250.51"))


if __name__ == "__main__":
    elf = load_elf()
    for s in [b"AQEXE.PFW", b"AQDATA.PFW", b"AQCHAR.PFW", b"PFW3"]:
        vaddrs = elf.find_string_vaddrs(s)
        print(f"String {s!r}: {[hex(v) for v in vaddrs]}")
        for v in vaddrs:
            refs = elf.find_lui_addiu_refs(v)
            print(f"  refs to 0x{v:08x}: {[hex(r) for r in refs]}")
    # Also search for 0x33574650 ('PFW3' as 32-bit immediate: lui 0x3357, ori 0x4650)
    hi_refs = [a for a in elf.find_imm16(0x3357) if (elf.read_u32(a) >> 26) == 0x0F]
    print("lui 0x3357:", [hex(a) for a in hi_refs])
