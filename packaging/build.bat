@echo off
setlocal
cd /d "%~dp0.."

if not exist build\venv (
    python -m venv build\venv
)
call build\venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller

pyinstaller --noconfirm --clean --windowed --name missing_blue ^
    --hidden-import av ^
    --hidden-import pygame ^
    --hidden-import numpy ^
    --hidden-import PIL ^
    missing_blue.py

echo.
echo Built dist\missing_blue\missing_blue.exe (reads Missing Blue ISO at runtime; no game data bundled).
pause
