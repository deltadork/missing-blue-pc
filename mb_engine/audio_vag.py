"""Sony PS2 SPU2 ADPCM (VAG) decoder for AQPCM.PFW voices/SFX and AQBGM.PFW sample banks."""

from __future__ import annotations

import numpy as np

# Standard Sony PS1/PS2 SPU ADPCM filter coefficients (fixed-point / 64.0)
_F0 = (0.0, 60.0 / 64.0, 115.0 / 64.0, 98.0 / 64.0, 122.0 / 64.0)
_F1 = (0.0, 0.0, -52.0 / 64.0, -55.0 / 64.0, -60.0 / 64.0)


def decode_spu2_adpcm(data: bytes | memoryview, stop_on_end_flag: bool = True) -> tuple[np.ndarray, int | None, int | None]:
    """Decode raw PS2 SPU2 16-byte ADPCM blocks into int16 mono PCM.

    Returns (pcm_int16, loop_start_sample, loop_end_sample).
    """
    n_blocks = len(data) // 16
    if n_blocks == 0:
        return np.zeros(0, dtype=np.int16), None, None

    raw = np.frombuffer(data, dtype=np.uint8, count=n_blocks * 16).reshape((n_blocks, 16))
    out = np.empty(n_blocks * 28, dtype=np.int16)

    s1 = 0.0
    s2 = 0.0
    loop_start: int | None = None
    loop_end: int | None = None
    out_pos = 0

    for b in range(n_blocks):
        pred_shift = int(raw[b, 0])
        flags = int(raw[b, 1])

        if flags == 0x07:  # end without audio
            break

        shift = pred_shift & 0x0F
        if shift > 12:
            shift = 9  # PS2 SPU2 hardware clamp
        filt = (pred_shift >> 4) & 0x0F
        if filt > 4:
            filt = 0

        if flags & 0x04:  # loop start
            loop_start = out_pos

        f0 = _F0[filt]
        f1 = _F1[filt]
        scale = 1.0 / float(1 << shift) if shift > 0 else 1.0

        # Unpack 14 bytes -> 28 signed 4-bit nibbles (shifted left by 12, then >> shift)
        row = raw[b, 2:16]
        for byte_val in row:
            bv = int(byte_val)
            lo = bv & 0x0F
            if lo >= 8:
                lo -= 16
            hi = (bv >> 4) & 0x0F
            if hi >= 8:
                hi -= 16

            # Sample 0
            sample = (lo << 12) * scale + s1 * f0 + s2 * f1
            s2 = s1
            s1 = sample
            if sample > 32767.0:
                out[out_pos] = 32767
            elif sample < -32768.0:
                out[out_pos] = -32768
            else:
                out[out_pos] = int(sample)
            out_pos += 1

            # Sample 1
            sample = (hi << 12) * scale + s1 * f0 + s2 * f1
            s2 = s1
            s1 = sample
            if sample > 32767.0:
                out[out_pos] = 32767
            elif sample < -32768.0:
                out[out_pos] = -32768
            else:
                out[out_pos] = int(sample)
            out_pos += 1

        if flags & 0x01:  # loop end / stream end
            loop_end = out_pos
            if stop_on_end_flag:
                break

    return out[:out_pos], loop_start, loop_end
