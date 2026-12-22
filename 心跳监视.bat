@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\heartbeat_toggle.ps1" %*
if errorlevel 1 pause
endlocal
