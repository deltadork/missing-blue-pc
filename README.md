# Missing Blue PC Port

A clean-room Windows PC engine for **Missing Blue** (*Tonkinhouse / PS2, `SLPS_250.51`*) that reads directly from your own PlayStation 2 ISO at runtime. No emulator required and zero copyrighted game assets bundled.

## Features
- **Direct ISO9660 / PFW3 streaming**: Reads scripts, TIM2 backgrounds/sprites, PS2 bitmap font, MPEG-2 movies, BGM sequences, voices, and SFX straight from `Missing Blue (Japan).iso`.
- **Native PC controls & UI**: Full mouse + keyboard support across gameplay, Pause Menu, 101-slot Save/Load, Config, 3D Flowchart, Backlog, and Bonus menus.
- **Full IPS (Image Projective System)**: Cyan crystal flash + clickable `[I] IPS` prompt and keyboard trigger (`I`).
- **3D Flowchart (`3D MAP`)**: Interactive 98-block 3D cube/pipe flowchart with scene jump, Route Rate, Block Rate, and Play Time tracking.
- **System Data persistence**: Carries seen scenes, visited blocks, cleared endings (`0..50`), and CG flags across playthroughs for hidden route unlocks.
- **Built-in QoL**: QuickSave (`F5`) / QuickLoad (`F9`), Auto mode (`A`), Auto-Skip (`E` / `Tab`, read-only by default) and Force-Skip (`Ctrl`), Backlog (`Mouse Wheel Up` / `PageUp`) with voice replay, Step-back (`Backspace`), Clipboard Texthooker toggle, and Fullscreen (`F11` / `Alt+Enter`).
- **Bonus Hub**: Tabbed `CG.Gallery`, `3DMap`, `SE.Test`, `BGM.Test` (with 98 CP Bonus Tracks), per-character `Voice.Test`, and `Movie.Theater` (Opening + all 13 Ending Credit packs).

---

## How to Play (Easy Setup)

> **Requirement:** You must supply your own legally dumped Japanese PlayStation 2 ISO of **Missing Blue** (`SLPS_250.51`).

### Option A: Prebuilt `missing_blue.exe` (Recommended)
1. Download and extract the latest `missing_blue` release zip.
2. Do **either** of the following:
   - Place your `Missing Blue (Japan).iso` in the same folder as `missing_blue.exe` (or in an `iso/` subfolder), **or**
   - Double-click `missing_blue.exe` and select your `.iso` file when the file picker pops up (your choice is saved automatically).
   - *(You can also drag-and-drop your `.iso` directly onto `missing_blue.exe`.)*

### Option B: Run from Source (Python 3.11+)
```powershell
pip install -r requirements.txt
python missing_blue.py "path\to\Missing Blue (Japan).iso"
```

---

## PC Controls

| Action | Keyboard | Mouse |
| --- | --- | --- |
| Advance text / Confirm | `Enter` / `Space` / `Z` | Left Click / Wheel Down |
| Trigger **IPS** (when glowing) | `I` | Click `[I] IPS` badge |
| Pause Menu / Cancel / Back | `Esc` / `X` | Right Click |
| Backlog (with voice replay) | `PageUp` / `↑` | Wheel Up |
| Step back one line | `Backspace` | - |
| QuickSave / QuickLoad | `F5` / `F9` | - |
| Toggle Auto Mode | `A` | - |
| Auto-Skip (Read-Only / All) | `E` / `Tab` | - |
| Force-Skip (Hold) | `Ctrl` | - |
| Hide / Show Textbox | `H` | - |
| Toggle Fullscreen | `F11` / `Alt+Enter` | - |
| 3D Flowchart Camera | `W`/`A`/`S`/`D` / `Q`/`E` / `H` (Reset) | Drag / Wheel Zoom |

---

## Saves & Settings Location
All saves, settings, read-line history, and BGM caches are stored outside the game folder in:
```
%APPDATA%\MissingBluePort\
```

## Building `missing_blue.exe` Yourself
Run `packaging\build.bat` on Windows. It creates a virtual environment, installs dependencies + PyInstaller, and outputs `dist\missing_blue\missing_blue.exe`.

## Legal
This repository contains **only** clean-room engine code and contains no game scripts, artwork, audio, video, or copyrighted assets from Tonkinhouse / Missing Blue. You must own and provide your own PS2 disc image (`SLPS_250.51`).
