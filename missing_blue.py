"""Launcher for Missing Blue (PS2) PC Port."""

from __future__ import annotations

import ctypes
import sys

from mb_engine.app import MissingBlueApp


def _show_error(title: str, msg: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(None, msg, title, 0x10)  # MB_ICONERROR
            return
        except Exception:
            pass
    print(f"{title}: {msg}", file=sys.stderr)


def main() -> None:
    iso_arg = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        app = MissingBlueApp(iso_arg)
        app.run()
    except FileNotFoundError as exc:
        _show_error("Missing Blue — ISO Not Found", str(exc))
        sys.exit(1)
    except Exception as exc:
        _show_error("Missing Blue — Startup Error", str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
