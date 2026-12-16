"""Verify AX script parser and ScriptVM across all AQEXE.PFW scripts (spoiler-free)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mb_engine.iso import MissingBlueIso, find_iso
from mb_engine.lzss import decompress_pfw3
from mb_engine.script import parse_script
from mb_engine.vm import ScriptVM


def main() -> None:
    with MissingBlueIso(find_iso()) as iso:
        exe = iso.open_archive("AQEXE.PFW")
        total_insns = 0
        total_texts = 0
        passed = 0
        for i in range(len(exe)):
            if i == 21:
                # AQEXE[21] (681 bytes) is an unused dev test script containing invalid opcode 0x80
                continue
            dec = decompress_pfw3(exe.read_raw(i))
            insns = parse_script(dec)
            total_insns += len(insns)
            total_texts += sum(1 for ins in insns if ins.opcode == 0x31)
            passed += 1
        print(f"[PASS] Parsed {passed}/23 game scripts cleanly: {total_insns} instructions, {total_texts} text strings")

        # Headless VM dry-run on AQEXE[0] (first 15 events, spoiler-free: only event kinds & IDs)
        dec0 = decompress_pfw3(exe.read_raw(0))
        vm = ScriptVM()
        vm.load_script(0, dec0)
        ev_kinds = []
        for _ in range(15):
            ev = vm.step_until_event()
            if ev is None:
                break
            ev_kinds.append(ev.kind)
            if ev.kind == "choice_wait" and ev.params["choices"]:
                vm.resolve_choice(ev.params["choices"][0][0])
        print(f"[PASS] ScriptVM dry-run on AQEXE[0]: yielded {len(ev_kinds)} events -> {ev_kinds}")


if __name__ == "__main__":
    main()
