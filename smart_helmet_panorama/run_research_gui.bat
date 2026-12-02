@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\gui.py
) else (
  python scripts\gui.py
)
if errorlevel 1 (
  echo.
  echo GUI launch failed. See CLIENT_START_HERE.txt for setup instructions.
  pause
  exit /b 1
)
exit /b 0
