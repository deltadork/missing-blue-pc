"""ISO9660 and PFW3 archive streaming reader for Missing Blue (SLPS_250.51)."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

SECTOR_SIZE = 2048


@dataclass(frozen=True)
class IsoEntry:
    name: str
    lba: int
    size: int
    is_dir: bool


@dataclass(frozen=True)
class PfwEntry:
    index: int
    size: int
    start_sector: int  # relative to archive start LBA


class PfwArchive:
    """Streaming reader for a PFW3 archive inside an ISO (or standalone file)."""

    def __init__(self, fp: BinaryIO, base_lba: int, total_size: int, name: str = "", lock: Optional[threading.RLock] = None):
        self._fp = fp
        self._base_lba = base_lba
        self.total_size = total_size
        self.name = name
        self._lock = lock or threading.RLock()

        self._fp.seek(self._base_lba * SECTOR_SIZE)
        hdr = self._fp.read(16)
        if len(hdr) < 16 or hdr[:4] != b"PFW3":
            raise ValueError(f"Not a PFW3 archive: {name!r} (magic={hdr[:4]!r})")

        self.flags, self.count, _reserved, self.total_sectors = struct.unpack("<HHII", hdr[4:16])
        table_bytes = self._fp.read(self.count * 8)
        self.entries: List[PfwEntry] = []
        for idx in range(self.count):
            esize, esec = struct.unpack_from("<II", table_bytes, idx * 8)
            self.entries.append(PfwEntry(index=idx, size=esize, start_sector=esec))

    @property
    def is_compressed(self) -> bool:
        return bool(self.flags & 0x0001)

    def __len__(self) -> int:
        return self.count

    def entry_byte_offset(self, index: int) -> int:
        entry = self.entries[index]
        return (self._base_lba + entry.start_sector) * SECTOR_SIZE

    def read_raw(self, index: int) -> bytes:
        entry = self.entries[index]
        with self._lock:
            self._fp.seek(self.entry_byte_offset(index))
            return self._fp.read(entry.size)


class MissingBlueIso:
    """Direct ISO9660 reader for Missing Blue (Japan).iso."""

    def __init__(self, iso_path: str | os.PathLike[str]):
        self.path = Path(iso_path)
        self._fp: BinaryIO = self.path.open("rb")
        self._lock = threading.RLock()
        self.files: Dict[str, IsoEntry] = {}
        self._archives: Dict[str, PfwArchive] = {}
        self._parse_root()

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "MissingBlueIso":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _parse_root(self) -> None:
        self._fp.seek(16 * SECTOR_SIZE)
        pvd = self._fp.read(SECTOR_SIZE)
        if pvd[1:6] != b"CD001":
            raise ValueError(f"Invalid ISO9660 PVD in {self.path}")
        self.system_id = pvd[8:40].decode("ascii", "ignore").strip()
        self.volume_id = pvd[40:72].decode("ascii", "ignore").strip()

        root_rec = pvd[156 : 156 + 34]
        root_lba = struct.unpack_from("<I", root_rec, 2)[0]
        root_size = struct.unpack_from("<I", root_rec, 10)[0]
        self._read_dir(root_lba, root_size, prefix="")

    def _read_dir(self, lba: int, size: int, prefix: str) -> None:
        self._fp.seek(lba * SECTOR_SIZE)
        data = self._fp.read(size)
        pos = 0
        while pos < len(data):
            length = data[pos]
            if length == 0:
                pos = ((pos // SECTOR_SIZE) + 1) * SECTOR_SIZE
                continue
            rec = data[pos : pos + length]
            elba = struct.unpack_from("<I", rec, 2)[0]
            esize = struct.unpack_from("<I", rec, 10)[0]
            flags = rec[25]
            nlen = rec[32]
            raw_name = rec[33 : 33 + nlen]
            pos += length
            if raw_name in (b"\x00", b"\x01"):
                continue
            name = raw_name.decode("ascii", "ignore").split(";")[0]
            full_name = f"{prefix}{name}"
            is_dir = bool(flags & 2)
            self.files[full_name] = IsoEntry(name=full_name, lba=elba, size=esize, is_dir=is_dir)
            if is_dir:
                self._read_dir(elba, esize, prefix=f"{full_name}/")

    def read_file(self, name: str) -> bytes:
        entry = self.files[name]
        with self._lock:
            self._fp.seek(entry.lba * SECTOR_SIZE)
            return self._fp.read(entry.size)

    def open_archive(self, name: str) -> PfwArchive:
        if name not in self._archives:
            entry = self.files[name]
            with self._lock:
                self._archives[name] = PfwArchive(self._fp, entry.lba, entry.size, name=name, lock=self._lock)
        return self._archives[name]


def _is_valid_missing_blue_iso(p: Path) -> bool:
    if not p.is_file():
        return False
    try:
        with MissingBlueIso(p) as iso:
            return "SLPS_250.51" in iso.files and "AQEXE.PFW" in iso.files
    except Exception:
        return False


def _prompt_iso_file_dialog() -> Optional[Path]:
    """Open a native Windows file picker for the Missing Blue PS2 ISO (zero tkinter dependency)."""
    if sys.platform != "win32":
        return None
    try:
        class OPENFILENAMEW(ctypes.Structure):
            _fields_ = [
                ("lStructSize", ctypes.c_uint32),
                ("hwndOwner", ctypes.c_void_p),
                ("hInstance", ctypes.c_void_p),
                ("lpstrFilter", ctypes.c_wchar_p),
                ("lpstrCustomFilter", ctypes.c_wchar_p),
                ("nMaxCustFilter", ctypes.c_uint32),
                ("nFilterIndex", ctypes.c_uint32),
                ("lpstrFile", ctypes.c_wchar_p),
                ("nMaxFile", ctypes.c_uint32),
                ("lpstrFileTitle", ctypes.c_wchar_p),
                ("nMaxFileTitle", ctypes.c_uint32),
                ("lpstrInitialDir", ctypes.c_wchar_p),
                ("lpstrTitle", ctypes.c_wchar_p),
                ("Flags", ctypes.c_uint32),
                ("nFileOffset", ctypes.c_uint16),
                ("nFileExtension", ctypes.c_uint16),
                ("lpstrDefExt", ctypes.c_wchar_p),
                ("lCustData", ctypes.c_ssize_t),
                ("lpfnHook", ctypes.c_void_p),
                ("lpTemplateName", ctypes.c_wchar_p),
                ("pvReserved", ctypes.c_void_p),
                ("dwReserved", ctypes.c_uint32),
                ("FlagsEx", ctypes.c_uint32),
            ]

        buf = ctypes.create_unicode_buffer(4096)
        ofn = OPENFILENAMEW()
        ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
        ofn.lpstrFilter = "PS2 ISO Images (*.iso)\0*.iso\0All Files (*.*)\0*.*\0\0"
        ofn.lpstrFile = ctypes.cast(buf, ctypes.c_wchar_p)
        ofn.nMaxFile = len(buf)
        ofn.lpstrTitle = "Select Missing Blue (PS2, SLPS_250.51) ISO"
        ofn.Flags = 0x00001000 | 0x00000800 | 0x00000008  # FILEMUSTEXIST | PATHMUSTEXIST | NOCHANGEDIR
        if ctypes.windll.comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
            return Path(buf.value)
    except Exception:
        pass
    return None


def _settings_file() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "MissingBluePort" / "settings.json"


def _load_saved_iso_path() -> Optional[Path]:
    sf = _settings_file()
    if not sf.is_file():
        return None
    try:
        raw = json.loads(sf.read_text("utf-8-sig"))
        val = raw.get("iso_path", "")
        if val:
            return Path(val)
    except Exception:
        pass
    return None


def _save_iso_path(p: Path) -> None:
    sf = _settings_file()
    try:
        sf.parent.mkdir(parents=True, exist_ok=True)
        raw = json.loads(sf.read_text("utf-8-sig")) if sf.is_file() else {}
        raw["iso_path"] = str(p)
        sf.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    except Exception:
        pass


def find_iso(search_dir: Optional[str | os.PathLike[str]] = None) -> Path:
    """Locate Missing Blue (SLPS_250.51) ISO from CLI arg, saved path, exe/cwd folders, or file picker."""
    candidates: List[Path] = []
    if search_dir:
        p = Path(search_dir)
        if p.is_file():
            if _is_valid_missing_blue_iso(p):
                _save_iso_path(p)
                return p
            raise FileNotFoundError(f"Selected file is not a valid Missing Blue (SLPS_250.51) ISO:\n{p}")
        if p.is_dir():
            candidates.extend(sorted(p.glob("*.iso")))
            candidates.extend(sorted(p.rglob("*.iso")))

    saved = _load_saved_iso_path()
    if saved and _is_valid_missing_blue_iso(saved):
        return saved

    base_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
    search_dirs = [
        base_dir,
        base_dir / "iso",
        base_dir / "data" / "iso",
        base_dir.parent,
        Path.cwd(),
    ]
    seen: set[Path] = set()
    for d in search_dirs:
        if d.is_dir():
            for iso_file in sorted(d.glob("*.iso")):
                rp = iso_file.resolve()
                if rp not in seen:
                    seen.add(rp)
                    candidates.append(rp)

    for c in candidates:
        if _is_valid_missing_blue_iso(c):
            _save_iso_path(c)
            return c

    picked = _prompt_iso_file_dialog()
    if picked is not None:
        if _is_valid_missing_blue_iso(picked):
            _save_iso_path(picked)
            return picked
        raise FileNotFoundError(f"Selected file is not a valid Missing Blue (SLPS_250.51) ISO:\n{picked}")

    raise FileNotFoundError(
        "Could not find Missing Blue (SLPS_250.51) ISO.\n\n"
        "Place your legally dumped Missing Blue (Japan).iso next to missing_blue.exe\n"
        "or select it when prompted."
    )
