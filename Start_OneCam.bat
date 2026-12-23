@echo off
rem Double-click to run OneCam. It opens in the browser and shuts down by itself when its last tab is closed.
title OneCam
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo OneCam is not installed yet: .venv is missing. See docs\DEPLOYMENT.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m app.launch
if errorlevel 1 (
  pause
  exit /b 1
)
