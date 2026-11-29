@echo off
chcp 65001 >nul
powershell -ExecutionPolicy Bypass -File "%~dp0start_4060.ps1"
pause
