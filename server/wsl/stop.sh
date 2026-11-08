#!/usr/bin/env bash
# Stop the segstudy training server started by start.sh (spec §9.2). The worker goes first: it forwards
# SIGTERM to the running job, which checkpoints at its current step and ends KILLED (the worker re-runs
# it on the next start). Then MLflow stops.
set -euo pipefail

SEGSTUDY_HOME="${SEGSTUDY_HOME:-$HOME/segstudy}"
RUN="$SEGSTUDY_HOME/run"
mkdir -p "$RUN"
touch "$RUN/stopping"

stop_pid() {
  # SIGTERM the process in $RUN/$1.pid and wait up to $2 seconds before SIGKILL.
  local file="$RUN/$1.pid" timeout=$2 pid
  [[ -f "$file" ]] || return 0
  pid=$(<"$file")
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid"
    for ((i = 0; i < timeout; i++)); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "$1 did not stop in ${timeout} s; killing it" >&2
      kill -KILL "$pid"
    fi
  fi
  rm -f "$file"
}

stop_pid worker 900 # up to 15 min: a training job finishes its step and writes its checkpoint
stop_pid mlflow 30
for supervisor in supervise-worker supervise-mlflow; do
  if [[ -f "$RUN/$supervisor.pid" ]]; then
    kill "$(<"$RUN/$supervisor.pid")" 2>/dev/null || true
    rm -f "$RUN/$supervisor.pid"
  fi
done
echo "segstudy server stopped"
