"""Image decoders for Missing Blue (PS2): TIM2 (AQBACK), tiled sprites (AQCHAR), wipe masks & bundles (AQDATA)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def unswizzle_clut_csm1(clut: np.ndarray) -> np.ndarray:
    """Unswizzle a 256-entry PS2 GS CSM1 CLUT (swaps indices 8..15 with 16..23 in each block of 32)."""
    out = clut.copy()
    for base in range(0, 256, 32):
        out[base + 8 : base + 16] = clut[base + 16 : base + 24]
        out[base + 16 : base + 24] = clut[base + 8 : base + 16]
    return out


def ps2_alpha_to_pc(alpha: np.ndarray) -> np.ndarray:
    """Convert PS2 GS alpha (0x00..0x80) to standard 8-bit alpha (0..255)."""
    a = alpha.astype(np.uint16) * 2
    return np.clip(a, 0, 255).astype(np.uint8)


def decode_tim2(data: bytes | memoryview) -> np.ndarray:
    """Decode a Sony PS2 TIM2 image into an (H, W, 4) uint8 RGBA numpy array."""
    if data[:4] != b"TIM2":
        raise ValueError(f"Not a TIM2 image: magic={bytes(data[:4])!r}")

    _ver, align, _count = struct.unpack_from("<BBH", data, 4)
    pic_off = 128 if align == 1 else 16

    (
        _total_size,
        clut_size,
        img_size,
        hdr_size,
        clut_colors,
        _pict_fmt,
        _mipmaps,
        clut_type,
        img_type,
        width,
        height,
    ) = struct.unpack_from("<IIIHHBBBBHH", data, pic_off)

    pix_off = pic_off + hdr_size
    clut_off = pix_off + img_size

    if img_type == 5:  # 8bpp indexed
        indices = np.frombuffer(data, dtype=np.uint8, count=width * height, offset=pix_off).reshape((height, width))
        raw_clut = _decode_clut(data, clut_off, clut_size, clut_colors, clut_type, is_8bpp=True)
        return raw_clut[indices]
    elif img_type == 4:  # 4bpp indexed
        packed = np.frombuffer(data, dtype=np.uint8, count=(width * height) // 2, offset=pix_off)
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        indices = np.empty(width * height, dtype=np.uint8)
        indices[0::2] = lo
        indices[1::2] = hi
        indices = indices.reshape((height, width))
        raw_clut = _decode_clut(data, clut_off, clut_size, clut_colors, clut_type, is_8bpp=False)
        return raw_clut[indices]
    elif img_type == 3:  # 32bpp RGBA
        rgba = np.frombuffer(data, dtype=np.uint8, count=width * height * 4, offset=pix_off).reshape((height, width, 4)).copy()
        rgba[:, :, 3] = ps2_alpha_to_pc(rgba[:, :, 3])
        return rgba
    elif img_type == 2:  # 24bpp RGB
        rgb = np.frombuffer(data, dtype=np.uint8, count=width * height * 3, offset=pix_off).reshape((height, width, 3))
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        return rgba
    else:
        raise ValueError(f"Unsupported TIM2 img_type={img_type}")


def _decode_clut(
    data: bytes | memoryview,
    clut_off: int,
    clut_size: int,
    clut_colors: int,
    clut_type: int,
    is_8bpp: bool,
) -> np.ndarray:
    csm2 = bool(clut_type & 0x80)
    fmt = clut_type & 0x3F
    if fmt == 3:  # RGBA32
        clut = np.frombuffer(data, dtype=np.uint8, count=clut_colors * 4, offset=clut_off).reshape((clut_colors, 4)).copy()
        clut[:, 3] = ps2_alpha_to_pc(clut[:, 3])
    elif fmt == 1:  # RGBA16 (5551)
        raw16 = np.frombuffer(data, dtype=np.uint16, count=clut_colors, offset=clut_off)
        clut = np.empty((clut_colors, 4), dtype=np.uint8)
        clut[:, 0] = ((raw16 & 0x1F) * 255 // 31).astype(np.uint8)
        clut[:, 1] = (((raw16 >> 5) & 0x1F) * 255 // 31).astype(np.uint8)
        clut[:, 2] = (((raw16 >> 10) & 0x1F) * 255 // 31).astype(np.uint8)
        clut[:, 3] = np.where((raw16 >> 15) & 1, 255, 0).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported TIM2 clut_type=0x{clut_type:02x}")

    if is_8bpp and clut_colors == 256 and not csm2:
        clut = unswizzle_clut_csm1(clut)
    return clut


@dataclass(frozen=True)
class CharHeader:
    tile_w: int
    tile_h: int
    tilemap_off: int
    cols: int
    rows: int
    pix_off: int
    atlas_w: int
    atlas_h: int
    clut_off: int
    clut_colors: int


def parse_char_header(data: bytes | memoryview) -> CharHeader:
    tile_w = data[4]
    tile_h = data[5]
    tilemap_off, _unk8, cols, rows, pix_off, _unk10, atlas_w, atlas_h = struct.unpack_from("<HHHHHHHH", data, 6)
    clut_off, clut_colors = struct.unpack_from("<IH", data, 22)
    return CharHeader(
        tile_w=tile_w,
        tile_h=tile_h,
        tilemap_off=tilemap_off,
        cols=cols,
        rows=rows,
        pix_off=pix_off,
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        clut_off=clut_off,
        clut_colors=clut_colors,
    )


def decode_char_sprite(data: bytes | memoryview, unswizzle_clut: bool = True) -> np.ndarray:
    """Decode an AQCHAR.PFW tiled 8bpp character sprite into an (H, W, 4) uint8 RGBA array."""
    hdr = parse_char_header(data)
    canvas_w = hdr.cols * hdr.tile_w
    canvas_h = hdr.rows * hdr.tile_h
    tiles_per_row = hdr.atlas_w // hdr.tile_w

    tmap = np.frombuffer(data, dtype=np.uint16, count=hdr.cols * hdr.rows, offset=hdr.tilemap_off).reshape((hdr.rows, hdr.cols))
    atlas = np.frombuffer(data, dtype=np.uint8, count=hdr.atlas_w * hdr.atlas_h, offset=hdr.pix_off).reshape((hdr.atlas_h, hdr.atlas_w))

    clut = np.frombuffer(data, dtype=np.uint8, count=hdr.clut_colors * 4, offset=hdr.clut_off).reshape((hdr.clut_colors, 4)).copy()
    clut[:, 3] = ps2_alpha_to_pc(clut[:, 3])
    if unswizzle_clut and hdr.clut_colors == 256:
        clut = unswizzle_clut_csm1(clut)

    # Assemble 2D index canvas (0xFF is transparent background in AQCHAR)
    canvas_idx = np.full((canvas_h, canvas_w), 0xFF, dtype=np.uint8)
    tw, th = hdr.tile_w, hdr.tile_h
    ys, xs = np.nonzero(tmap)
    for r, c in zip(ys, xs):
        tid = int(tmap[r, c])
        ax = (tid % tiles_per_row) * tw
        ay = (tid // tiles_per_row) * th
        if ay + th <= hdr.atlas_h and ax + tw <= hdr.atlas_w:
            canvas_idx[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = atlas[ay : ay + th, ax : ax + tw]

    return clut[canvas_idx]


def decode_wipe_mask(data: bytes | memoryview, width: int = 640, height: int = 448) -> np.ndarray:
    """Decode an AQDATA.PFW 640x448 8-bit grayscale transition wipe mask."""
    return np.frombuffer(data, dtype=np.uint8, count=width * height).reshape((height, width)).copy()


def parse_aqdata_bundle(data: bytes | memoryview) -> List[bytes]:
    """Parse an offset-table sub-archive inside AQDATA.PFW."""
    if len(data) < 4:
        return []
    first_off = struct.unpack_from("<I", data, 0)[0]
    if first_off == 0 or first_off % 4 != 0 or first_off > len(data):
        return []
    count = first_off // 4
    offsets = list(struct.unpack_from(f"<{count}I", data, 0))
    # Filter trailing zero offsets if present
    valid: List[int] = [o for o in offsets if 0 < o < len(data)]
    out: List[bytes] = []
    for i, start in enumerate(valid):
        end = valid[i + 1] if i + 1 < len(valid) else len(data)
        if end >= start:
            out.append(bytes(data[start:end]))
    return out
