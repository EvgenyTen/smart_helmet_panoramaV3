@echo off
setlocal
cd /d "%~dp0"
python scripts\run_demo.py
if errorlevel 1 pause
endlocal
