"""Verify image, voice ADPCM, BGM HD/BD/SQ, and MPEG2 movie decoders against Missing Blue ISO."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mb_engine.iso import MissingBlueIso, find_iso
from mb_engine.lzss import decompress_pfw3
from mb_engine.image import decode_tim2, decode_char_sprite, decode_wipe_mask, parse_aqdata_bundle
from mb_engine.audio_vag import decode_spu2_adpcm
from mb_engine.audio_seq import parse_hd, parse_sq, decode_bd_samples
from mb_engine.video import iter_mpeg2_frames


def main() -> None:
    iso_path = find_iso()
    with MissingBlueIso(iso_path) as iso:
        # 1. AQBACK TIM2
        back = iso.open_archive("AQBACK.PFW")
        for idx in (0, 500, 1500, len(back) - 1):
            rgba = decode_tim2(decompress_pfw3(back.read_raw(idx)))
            assert rgba.shape == (448, 640, 4), f"Unexpected BG shape: {rgba.shape}"
        print(f"[PASS] AQBACK TIM2: verified samples across {len(back)} entries (640x448 RGBA)")

        # 2. AQCHAR tiled sprites
        ch = iso.open_archive("AQCHAR.PFW")
        for idx in (0, 100, 1000, len(ch) - 1):
            rgba = decode_char_sprite(decompress_pfw3(ch.read_raw(idx)))
            assert rgba.shape == (448, 640, 4), f"Unexpected CHAR shape: {rgba.shape}"
            assert (rgba[:, :, 3] > 0).sum() > 0, f"Empty sprite at {idx}"
        print(f"[PASS] AQCHAR sprites: verified samples across {len(ch)} entries (640x448 RGBA)")

        # 3. AQDATA wipe masks
        dat = iso.open_archive("AQDATA.PFW")
        for idx in range(4, 20):
            mask = decode_wipe_mask(decompress_pfw3(dat.read_raw(idx)))
            assert mask.shape == (448, 640)
        b20 = parse_aqdata_bundle(decompress_pfw3(dat.read_raw(20)))
        print(f"[PASS] AQDATA: 16 wipe masks (640x448) + bundle[20] has {len(b20)} subfiles")

        # 4. AQPCM voices
        pcm_arc = iso.open_archive("AQPCM.PFW")
        for idx in (0, 100, 5000, len(pcm_arc) - 1):
            samples, ls, le = decode_spu2_adpcm(pcm_arc.read_raw(idx))
            assert len(samples) > 0
        print(f"[PASS] AQPCM SPU2 ADPCM: verified samples across {len(pcm_arc)} entries")

        # 5. AQBGM HD/BD/SQ triplets
        bgm = iso.open_archive("AQBGM.PFW")
        ok_triplets = 0
        total_events = 0
        for t in range(len(bgm) // 3):
            bd = bgm.read_raw(t * 3)
            hd = bgm.read_raw(t * 3 + 1)
            sq = bgm.read_raw(t * 3 + 2)
            bank = parse_hd(hd)
            assert len(bank.vagi) > 0
            if sq[:4] == b"IECS":
                seq = parse_sq(sq)
                total_events += len(seq.events)
            ok_triplets += 1
        # Decode BD samples of triplet 1
        b1 = parse_hd(bgm.read_raw(4))
        s1 = decode_bd_samples(bgm.read_raw(3), b1)
        print(f"[PASS] AQBGM HD/BD/SQ: parsed all {ok_triplets} triplets ({total_events} total MIDI events, triplet 1 has {len(s1)} VAG samples)")

        # 6. AQMVP MPEG2 streaming
        mvp = iso.open_archive("AQMVP.PFW")
        off0 = mvp.entry_byte_offset(0)
        sz0 = mvp.entries[0].size
        gen = iter_mpeg2_frames(str(iso_path), off0, sz0)
        pts0, frame0 = next(gen)
        gen.close()
        assert frame0.shape == (480, 640, 3)
        print(f"[PASS] AQMVP MPEG2-PS: streamed frame 0 ({frame0.shape[1]}x{frame0.shape[0]} RGB24, pts={pts0:.3f}s)")


if __name__ == "__main__":
    main()
