"""Exact PFW3 LZSS decompressor reversed from SLPS_250.51 (0x0016bdc8).

Every compressed byte is rotated right by 3 bits: ror3(b) = ((b >> 3) | (b << 5)) & 0xFF.
Uses a 1024-byte zero-initialized ring buffer with initial write cursor 0x3EE.
"""

from __future__ import annotations

_ROR3 = bytes(((b >> 3) | ((b << 5) & 0xFF)) for b in range(256))


def decompress_pfw3(src: bytes | memoryview) -> bytes:
    """Decompress a PFW3 compressed entry (flags & 0x0001)."""
    n = len(src)
    if n == 0:
        return b""

    # Pre-rotate all bytes in C speed via bytes.translate
    data = bytes(src).translate(_ROR3)
    ring = bytearray(0x400)
    r = 0x3EE
    out = bytearray()
    out_append = out.append

    pos = 0
    while pos < n:
        flags = data[pos] | 0xFF00
        pos += 1
        while flags & 0x100:
            if flags & 1:
                if pos >= n:
                    return bytes(out)
                b = data[pos]
                pos += 1
                out_append(b)
                ring[r] = b
                r = (r + 1) & 0x3FF
            else:
                if pos + 1 >= n:
                    return bytes(out)
                b1 = data[pos]
                b2 = data[pos + 1]
                pos += 2
                offset = b1 | ((b2 & 0xF0) << 4)
                count = (b2 & 0x0F) + 3  # loop 0..( (b2&0xf)+2 ) inclusive
                for k in range(count):
                    b = ring[(offset + k) & 0x3FF]
                    out_append(b)
                    ring[r] = b
                    r = (r + 1) & 0x3FF
            flags >>= 1

    return bytes(out)
