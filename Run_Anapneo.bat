@echo off
REM ---------------------------------------------------------------------------
REM Anapneo - one-click local launcher.
REM Runs the dashboard on THIS PC only (http://127.0.0.1:5000).
REM No Wi-Fi, hotspot, LAN cable or internet connection is required.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

REM Prefer the project virtual environment if it exists.
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo Starting the Anapneo dashboard on this PC ...
echo (The address is printed below. Close this window to stop it.)
echo.

REM Any extra arguments are passed through (e.g. --port 5001, --offline for a
REM sealed run with on-device chat, --host 0.0.0.0 for phone/tablet access on a
REM local network).
"%PY%" run_dashboard.py --open %*

echo.
echo Dashboard stopped. Press any key to close this window.
pause >nul
endlocal
