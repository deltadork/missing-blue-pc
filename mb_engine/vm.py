"""Clean-room AX script virtual machine for Missing Blue (SLPS_250.51)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .script import decode_ax_string, parse_ax_header, read_u16, read_u24


@dataclass
class VmEvent:
    """High-level ADV command yielded by the VM to the runtime scene/UI."""
    kind: str
    params: Dict[str, Any] = field(default_factory=dict)


class ScriptVM:
    """Executes decompressed AQEXE.PFW bytecode and yields VmEvent actions."""

    def __init__(self, ram_size: int = 0x2000):
        self.ram = bytearray(ram_size)
        self.script_id: int = -1
        self.code: bytes = b""
        self.base_offset: int = 8
        self.pc: int = 0
        self.flags: int = 0  # bit 0 = Z/EQ, bit 1 = LT, bit 25 = IPS armed, bit 26 = in IPS, bit 30 = flag_bit30
        self.call_stack: List[int] = []
        self.callback_pc: Optional[int] = None
        self.ips_armed: bool = False
        self.in_ips_callback: bool = False
        self.pending_choices: List[Tuple[int, str]] = []
        self.pending_choice_var: Optional[int] = None
        self._last_choice_id: Optional[int] = None
        self.wipe_id: int = 0
        self.char_speed: int = 0
        self.text_speed: int = 0
        self.text_style: int = 0
        self.halted: bool = False

    def load_script(self, script_id: int, code: bytes) -> None:
        _ver, entry = parse_ax_header(code)
        self.script_id = script_id
        self.code = code
        self.base_offset = entry
        self.pc = entry
        self.call_stack.clear()
        self.callback_pc = None
        self.ips_armed = False
        self.in_ips_callback = False
        self.pending_choices.clear()
        self.pending_choice_var = None
        self._last_choice_id = None
        self.halted = False

    # --- Variable RAM helpers (byte-addressed u16 LE, matching 0x139200) ---

    def get_var(self, addr: int) -> int:
        return self.ram[addr] | (self.ram[addr + 1] << 8)

    def set_var(self, addr: int, val: int) -> None:
        v = val & 0xFFFF
        self.ram[addr] = v & 0xFF
        self.ram[addr + 1] = (v >> 8) & 0xFF

    def _bit_addr(self, base_addr: int, bit_idx: int) -> Tuple[int, int]:
        word_addr = base_addr + (bit_idx >> 4) * 2
        mask = 1 << (bit_idx & 0xF)
        return word_addr, mask

    def _read_var_addr(self) -> int:
        addr = read_u16(self.code, self.pc)
        self.pc += 2
        return addr

    def _read_u16(self) -> int:
        val = read_u16(self.code, self.pc)
        self.pc += 2
        return val

    def _read_u24(self) -> int:
        val = read_u24(self.code, self.pc)
        self.pc += 3
        return val

    def _read_u8(self) -> int:
        val = self.code[self.pc]
        self.pc += 1
        return val

    def _set_cmp_flags(self, a: int, b: int) -> None:
        a &= 0xFFFF
        b &= 0xFFFF
        if a == b:
            self.flags = (self.flags | 1) & ~2
        else:
            self.flags &= ~1
            if a < b:
                self.flags |= 2
            else:
                self.flags &= ~2

    def resolve_choice(self, choice_id: int) -> None:
        """Supply the player's chosen option ID after a 'choice_wait' event."""
        if self.pending_choice_var is not None:
            self.set_var(self.pending_choice_var, choice_id)
            self.pending_choice_var = None
        self.pending_choices.clear()
        self._last_choice_id = None

    def trigger_ips(self) -> bool:
        """Activate armed IPS callback (SLPS_250.51 @ 0x139088): push PC, jump to callback_pc."""
        if not self.ips_armed or self.callback_pc is None:
            return False
        self.call_stack.append(self.pc)
        self.pc = self.callback_pc
        self.in_ips_callback = True
        self.flags |= (1 << 26)
        return True

    def cancel_ips(self) -> None:
        """Ignore/dismiss armed IPS callback (SLPS_250.51 @ 0x1390d8)."""
        self.ips_armed = False
        self.callback_pc = None
        self.flags &= ~(1 << 25)

    def step_until_event(self, max_steps: int = 10000) -> Optional[VmEvent]:
        """Run pure VM instructions until an external ADV event or halt occurs."""
        n = len(self.code)
        steps = 0
        while not self.halted and self.pc < n and steps < max_steps:
            steps += 1
            op = self.code[self.pc]
            self.pc += 1

            # --- Core VM ALU & Control Flow (0x00..0x25, 0x2e, 0x70, 0x71, 0x73) ---
            if op == 0x00 or op in (0x24, 0x25):
                continue
            elif op == 0x01:  # MOV_VV
                dst = self._read_var_addr()
                src = self._read_var_addr()
                self.set_var(dst, self.get_var(src))
            elif op == 0x02:  # MOV_VI
                dst = self._read_var_addr()
                imm = self._read_u16()
                self.set_var(dst, imm)
            elif op == 0x03:  # BSET_VI
                dst = self._read_var_addr()
                bit = self._read_u16()
                wa, mask = self._bit_addr(dst, bit)
                self.set_var(wa, self.get_var(wa) | mask)
            elif op == 0x04:  # BCLR_VI
                dst = self._read_var_addr()
                bit = self._read_u16()
                wa, mask = self._bit_addr(dst, bit)
                self.set_var(wa, self.get_var(wa) & ~mask)
            elif 0x05 <= op <= 0x0B:  # ALU_VVV
                dst = self._read_var_addr()
                a = self.get_var(self._read_var_addr())
                b = self.get_var(self._read_var_addr())
                if op == 0x05:
                    res = a + b
                elif op == 0x06:
                    res = a - b
                elif op == 0x07:
                    res = a * b
                elif op == 0x08:
                    res = (a // b) if b else 0
                elif op == 0x09:
                    res = a | b
                elif op == 0x0A:
                    res = a & b
                else:
                    res = a ^ b
                self.set_var(dst, res)
            elif 0x0C <= op <= 0x12:  # ALU_VVI
                dst = self._read_var_addr()
                a = self.get_var(self._read_var_addr())
                b = self._read_u16()
                if op == 0x0C:
                    res = a + b
                elif op == 0x0D:
                    res = a - b
                elif op == 0x0E:
                    res = a * b
                elif op == 0x0F:
                    res = (a // b) if b else 0
                elif op == 0x10:
                    res = a | b
                elif op == 0x11:
                    res = a & b
                else:
                    res = a ^ b
                self.set_var(dst, res)
            elif op == 0x13:  # RSUB_VIV
                dst = self._read_var_addr()
                a = self._read_u16()
                b = self.get_var(self._read_var_addr())
                self.set_var(dst, a - b)
            elif op == 0x14:  # RDIV_VIV
                dst = self._read_var_addr()
                a = self._read_u16()
                b = self.get_var(self._read_var_addr())
                self.set_var(dst, (a // b) if b else 0)
            elif op == 0x15:  # MOD_VVI
                dst = self._read_var_addr()
                a = self.get_var(self._read_var_addr())
                b = self._read_u16()
                self.set_var(dst, (a % b) if b else 0)
            elif op == 0x16:  # CMP_VV
                a = self.get_var(self._read_var_addr())
                b = self.get_var(self._read_var_addr())
                self._set_cmp_flags(a, b)
            elif op == 0x17:  # CMP_VI
                a = self.get_var(self._read_var_addr())
                b = self._read_u16()
                self._set_cmp_flags(a, b)
            elif op == 0x18:  # BTST_VI (SLPS_250.51 @ 0x13a6f8: Zero Flag semantics: Z=1 if bit==0, Z=0 if bit!=0)
                base = self._read_var_addr()
                bit = self._read_u16()
                wa, mask = self._bit_addr(base, bit)
                if self.get_var(wa) & mask:
                    self.flags &= ~1
                else:
                    self.flags |= 1
            elif op == 0x19:  # JMP
                self.pc = self.base_offset + self._read_u24()
            elif op == 0x1A:  # JEQ
                tgt = self.base_offset + self._read_u24()
                if self.flags & 1:
                    self.pc = tgt
            elif op == 0x1B:  # JNE
                tgt = self.base_offset + self._read_u24()
                if not (self.flags & 1):
                    self.pc = tgt
            elif op == 0x1C:  # JGT
                tgt = self.base_offset + self._read_u24()
                if (self.flags & 3) == 0:
                    self.pc = tgt
            elif op == 0x1D:  # JLT
                tgt = self.base_offset + self._read_u24()
                if (self.flags & 3) == 2:
                    self.pc = tgt
            elif op == 0x1E:  # JGE
                tgt = self.base_offset + self._read_u24()
                if (self.flags & 1) or not (self.flags & 2):
                    self.pc = tgt
            elif op == 0x1F:  # JLE
                tgt = self.base_offset + self._read_u24()
                if (self.flags & 3) != 0:
                    self.pc = tgt
            elif op == 0x20:  # CALL
                tgt = self.base_offset + self._read_u24()
                self.call_stack.append(self.pc)
                self.pc = tgt
            elif op in (0x21, 0x22):  # SWITCH_JMP / SWITCH_CALL
                vaddr = self._read_var_addr()
                cnt = self._read_u8()
                val = self.get_var(vaddr)
                if cnt > 0:
                    idx = min(val, cnt - 1)
                    table_start = self.pc
                    after_table = table_start + 3 * cnt
                    tgt = self.base_offset + read_u24(self.code, table_start + idx * 3)
                    if op == 0x22:
                        self.call_stack.append(after_table)
                    self.pc = tgt
            elif op == 0x23:  # RET (SLPS_250.51 @ 0x13a5e0: also clears IPS bits 25 & 26 if returning from IPS)
                if self.call_stack:
                    self.pc = self.call_stack.pop()
                    if self.in_ips_callback:
                        self.in_ips_callback = False
                        self.ips_armed = False
                        self.callback_pc = None
                        self.flags &= ~((1 << 25) | (1 << 26))
                else:
                    self.halted = True
                    return VmEvent("halt")
            elif op == 0x2E:  # RAND_VI
                dst = self._read_var_addr()
                mod = self._read_u16()
                self.set_var(dst, random.randrange(mod) if mod else 0)
            elif op in (0x70, 0x71):  # ARGMAX / ARGMIN
                dst = self._read_var_addr()
                cnt = self._read_u8()
                vals = [self.get_var(self._read_var_addr()) for _ in range(cnt)]
                best_i = 0
                for idx in range(1, cnt):
                    if (op == 0x70 and vals[idx] > vals[best_i]) or (op == 0x71 and vals[idx] < vals[best_i]):
                        best_i = idx
                self.set_var(dst, best_i)
            elif op == 0x73:  # FLAG_BIT30
                bit = self._read_u8() & 1
                self.flags = (self.flags & ~(1 << 30)) | (bit << 30)

            # --- High-Level ADV Commands ---
            elif op == 0x2B:
                return VmEvent("sys_mode", {"mode": self._read_u8()})
            elif op in (0x2C, 0x2D, 0x45):
                frames = self._read_u16()
                return VmEvent("wait", {"frames": frames, "skippable": op in (0x2C, 0x45) or frames > 60})
            elif op == 0x2F:
                return VmEvent("sys_event", {"event_id": self._read_u8()})
            elif op == 0x30:
                return VmEvent("textbox_mode", {"mode": self._read_u8()})
            elif op == 0x31:
                s_start = self.pc
                while self.pc < n:
                    if self.code[self.pc] == 0:
                        s_end = self.pc
                        self.pc += 1
                        break
                    self.pc += 2
                else:
                    s_end = n
                text = decode_ax_string(self.code[s_start:s_end])
                if self._last_choice_id is not None:
                    self.pending_choices.append((self._last_choice_id, text))
                    self._last_choice_id = None
                    continue
                return VmEvent("text", {"text": text})
            elif op == 0x32:
                raw = self.code[self.pc : self.pc + 2]
                self.pc += 2
                return VmEvent("text", {"text": decode_ax_string(raw)})
            elif op == 0x33:
                return VmEvent("text_newline")
            elif op == 0x34:
                return VmEvent("text_clear")
            elif op == 0x35:
                self.text_speed = self._read_u8()
            elif op == 0x36:
                self.text_style = self._read_u8()
            elif op in (0x37, 0x38):
                val = self.get_var(self._read_var_addr())
                return VmEvent("text", {"text": str(val)})
            elif op == 0x39:
                self._last_choice_id = self._read_u8()
            elif op == 0x3A:
                return VmEvent("text_pos", {"x": self._read_u8()})
            elif op == 0x3B:
                return VmEvent("text_pos", {"y": self._read_u8()})
            elif op == 0x40:
                return VmEvent("wait_click", {"newline": False, "clear": False})
            elif op == 0x41:
                return VmEvent("wait_click", {"newline": True, "clear": False})
            elif op == 0x42:
                return VmEvent(
                    "wait_click",
                    {
                        "newline": False,
                        "clear": True,
                        "ips_ready": self.ips_armed and self.callback_pc is not None and not self.in_ips_callback,
                    },
                )
            elif op == 0x43:
                self.pending_choice_var = self._read_var_addr()
                return VmEvent("choice_wait", {"choices": list(self.pending_choices)})
            elif op == 0x44:
                self.callback_pc = self.base_offset + self._read_u24()
                self.ips_armed = True
                self.flags |= (1 << 25)
                return VmEvent("ips_arm", {"target": self.callback_pc})
            elif op in (0x50, 0x51):
                raw = self._read_u16()
                return VmEvent(
                    "bg_load",
                    {
                        "bg_id": raw & 0x0FFF,
                        "mode": (raw >> 14) & 3 if op == 0x51 else None,
                        "wipe_id": self.wipe_id,
                    },
                )
            elif op == 0x52:
                return VmEvent("bg_mode", {"mode": self._read_u8() & 3})
            elif op == 0x53:
                self.wipe_id = self._read_u8()
            elif op == 0x54:
                raw = self._read_u16()
                return VmEvent("overlay_load", {"id": raw & 0x0FFF})
            elif op == 0x55:
                batch = []
                while True:
                    raw = self._read_u16()
                    slot = (raw >> 14) & 3
                    if slot == 3:  # SLPS_250.51 @ 0x13b84c maps slot 3 -> 1
                        slot = 1
                    layer = (raw >> 12) & 3
                    char_id = raw & 0x0FFF
                    batch.append({"slot": slot, "layer": layer, "char_id": char_id})
                    if self.pc < n and self.code[self.pc] == 0x55:
                        self.pc += 1
                    else:
                        break
                return VmEvent("char_show", {"sprites": batch, "speed": self.char_speed})
            elif op == 0x56:
                slots = []
                while True:
                    sl = self._read_u8()
                    if sl == 3:
                        sl = 1
                    slots.append(sl)
                    if self.pc < n and self.code[self.pc] == 0x56:
                        self.pc += 1
                    else:
                        break
                return VmEvent("char_hide", {"slots": slots, "speed": self.char_speed})
            elif op == 0x57:
                self.char_speed = self._read_u8()
            elif op == 0x58:
                a = self._read_u8()
                b = self._read_u8()
                return VmEvent("screen_fx", {"type": a, "param": b})
            elif op == 0x60:
                return VmEvent("bgm_load", {"bgm_id": self._read_u8() & 0x7F})
            elif op == 0x61:
                raw = self._read_u8()
                return VmEvent("bgm_play", {"bgm_id": raw & 0x7F, "fade": bool(raw & 0x80)})
            elif op in (0x62, 0x63):
                return VmEvent("bgm_stop", {"fade": op == 0x63})
            elif op == 0x64:
                return VmEvent("sfx_play", {"sfx_id": self._read_u8()})
            elif op == 0x65:
                return VmEvent("voice_play", {"voice_id": self._read_u16()})
            elif op == 0x66:
                return VmEvent("voice_stop")
            elif op == 0x72:
                return VmEvent("sys_72", {"param": self._read_u8()})
            else:
                raise RuntimeError(f"Unhandled opcode 0x{op:02x} at 0x{self.pc - 1:x}")

        if self.pc >= n:
            self.halted = True
            return VmEvent("halt")
        return None
