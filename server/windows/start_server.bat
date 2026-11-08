@echo off
rem Double-click to start the segstudy training server (MLflow + job worker inside WSL2).
rem The execution-policy bypass applies to this one PowerShell process only.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_server.ps1"
