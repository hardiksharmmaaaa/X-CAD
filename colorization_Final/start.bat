@echo off
cd /d "%~dp0"
if /i "%~1"=="docker" (
  docker compose up --build -d
  exit /b
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-local.ps1" %*
