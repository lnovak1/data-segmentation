@echo off
rem Stop the segstudy training server: the running job checkpoints first, then MLflow stops.
wsl.exe -d Ubuntu-24.04 -- bash -lc "~/segstudy/repo/server/wsl/stop.sh"
