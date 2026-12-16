"""MPEG2-PS + PCM movie reader for AQMVP.PFW using PyAV."""

from __future__ import annotations

import io
from typing import Iterator, Optional, Tuple

import av
import numpy as np


class IsoSliceReader(io.RawIOBase):
    """Zero-copy file-like slice over a contiguous range inside the ISO."""

    def __init__(self, iso_path: str, start_offset: int, size: int):
        self._fp = open(iso_path, "rb")
        self._start = start_offset
        self._size = size
        self._pos = 0
        self._fp.seek(self._start)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        rem = self._size - self._pos
        if rem <= 0:
            return 0
        to_read = min(len(b), rem)
        chunk = self._fp.read(to_read)
        n = len(chunk)
        b[:n] = chunk
        self._pos += n
        return n

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(self._size, new_pos))
        self._fp.seek(self._start + self._pos)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()
        super().close()


def iter_mpeg2_frames(iso_path: str, byte_offset: int, byte_size: int) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (pts_seconds, rgb24_ndarray) deinterlaced frames from an AQMVP.PFW MPEG2-PS entry."""
    reader = IsoSliceReader(iso_path, byte_offset, byte_size)
    container = av.open(reader, format="mpeg")
    try:
        vstream = container.streams.video[0]
        tb = float(vstream.time_base) if vstream.time_base else (1.0 / 90000.0)
        graph = av.filter.Graph()
        src = graph.add_buffer(template=vstream)
        yadif = graph.add("yadif", "mode=0:parity=-1:deint=1")
        sink = graph.add("buffersink")
        src.link_to(yadif)
        yadif.link_to(sink)
        graph.configure()

        for frame in container.decode(vstream):
            src.push(frame)
            while True:
                try:
                    out = sink.pull()
                except Exception:
                    break
                pts = (out.pts * tb) if out.pts is not None else 0.0
                yield pts, out.to_ndarray(format="rgb24")
    finally:
        container.close()
        reader.close()
