#!/usr/bin/env bash
# Start the segstudy training server inside WSL2: the MLflow tracking server and the job worker
# (spec §9.2). Each runs in a restart loop; logs go to $SEGSTUDY_HOME/logs/, process ids to
# $SEGSTUDY_HOME/run/. Stop it with stop.sh (or stop_server.bat on Windows).
#
#   SEGSTUDY_HOME         default ~/segstudy (repo/, mlflow/, data/, runs/, logs/)
#   SEGSTUDY_BACKUP_DIR   default /mnt/d/segstudy-backup (D:\segstudy-backup)
#   SEGSTUDY_ALLOWED_HOSTS  extra Host headers MLflow accepts (comma-separated)
#   SEGSTUDY_DRY_RUN=1    print the two commands and exit
set -euo pipefail

SEGSTUDY_HOME="${SEGSTUDY_HOME:-$HOME/segstudy}"
SEGSTUDY_BACKUP_DIR="${SEGSTUDY_BACKUP_DIR:-/mnt/d/segstudy-backup}"
export SEGSTUDY_HOME SEGSTUDY_BACKUP_DIR
export SEGSTUDY_TRACKING_URI="http://127.0.0.1:5000"
REPO="$SEGSTUDY_HOME/repo"
RUN="$SEGSTUDY_HOME/run"
LOGS="$SEGSTUDY_HOME/logs"

# MLflow refuses unknown Host headers (DNS-rebinding protection). Allow this machine and the tailnet
# (100.x addresses and *.ts.net names) only; the server is never reachable from the LAN (WSL2 NAT).
NAME="$(hostname)"
ALLOWED="localhost,localhost:*,127.0.0.1,127.0.0.1:*,${NAME},${NAME}:*,100.*,*.ts.net,*.ts.net:*"
if [[ -n "${SEGSTUDY_ALLOWED_HOSTS:-}" ]]; then
  ALLOWED="${ALLOWED},${SEGSTUDY_ALLOWED_HOSTS}"
fi

MLFLOW_CMD=(uv run --no-sync --project "$REPO" mlflow server
  --backend-store-uri "sqlite:///$SEGSTUDY_HOME/mlflow/mlflow.db"
  --artifacts-destination "$SEGSTUDY_HOME/mlflow/artifacts" --serve-artifacts
  --host 0.0.0.0 --port 5000 --allowed-hosts "$ALLOWED")
WORKER_CMD=(uv run --no-sync --project "$REPO" segstudy worker)

# One server per machine: a second one would start a second worker that re-runs the live job beside it.
mkdir -p "$RUN"
exec 9>"$RUN/server.lock"
if command -v flock >/dev/null && ! flock -n 9; then
  echo "the segstudy server is already running ($RUN/server.lock is held)" >&2
  exit 1
fi

if [[ "${SEGSTUDY_DRY_RUN:-}" == "1" ]]; then
  printf '%s\n' "${MLFLOW_CMD[*]}" "${WORKER_CMD[*]}"
  exit 0
fi

mkdir -p "$SEGSTUDY_HOME/mlflow/artifacts" "$RUN" "$LOGS"
rm -f "$RUN/stopping"
git -C "$REPO" pull --ff-only -q || echo "warning: could not update $REPO; using the current checkout" >&2
(cd "$REPO" && uv sync --locked --extra cuda -q)

supervise() {
  # Run "$@" as $1, restarting it 5 s after it exits, until stop.sh creates $RUN/stopping.
  local name=$1
  shift
  while true; do
    "$@" >>"$LOGS/$name.log" 2>&1 &
    echo $! >"$RUN/$name.pid"
    wait "$!" || true
    [[ -f "$RUN/stopping" ]] && break
    echo "$(date -u +%FT%TZ) $name exited; restarting in 5 s" >>"$LOGS/$name.log"
    sleep 5
  done
}

supervise mlflow "${MLFLOW_CMD[@]}" &
echo $! >"$RUN/supervise-mlflow.pid"
supervise worker "${WORKER_CMD[@]}" &  # the worker waits until MLflow answers
echo $! >"$RUN/supervise-worker.pid"
echo "segstudy server started: MLflow on port 5000, logs in $LOGS"
wait
