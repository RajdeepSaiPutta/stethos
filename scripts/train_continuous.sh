#!/usr/bin/env bash
# Launch a long-running Stethos training job.
#
#   bash scripts/train_continuous.sh <model> [extra args...]
#
# The script is safe to re-run: the trainer resumes from the newest checkpoint
# in the run directory, so a crashed run can be restarted with the same
# command. Pre-flight checks refuse to start when the machine is not ready.
set -euo pipefail

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
  echo "usage: $0 <model> [extra args...]" >&2
  echo "example: $0 ct_ild" >&2
  exit 2
fi
shift || true

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-logs}"
RUN_DIR="${RUN_DIR:-runs}"
DATA_DIR="${DATA_DIR:-data}"
CONFIG="${CONFIG:-python/plugins/${MODEL}/config.yaml}"
[[ "$CONFIG" != /* ]] && CONFIG="$REPO_ROOT/$CONFIG"

mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------------------
# pre-flight checks
# ---------------------------------------------------------------------------

fail() { echo "ERROR: $*" >&2; exit 1; }

command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "python not found ($PYTHON_BIN)"

if [[ ! -f "$CONFIG" ]]; then
  fail "config not found: $CONFIG"
fi

GPU_NAME="$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader | head -1 || true)"
if [[ -z "$GPU_NAME" ]]; then
  echo "WARN: no NVIDIA GPU detected - running on CPU (much slower)" >&2
else
  echo "GPU: $GPU_NAME"
fi

AVAIL_RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)"
if [[ "${AVAIL_RAM_GB:-0}" -gt 0 && "${AVAIL_RAM_GB}" -lt 24 ]]; then
  fail "only ${AVAIL_RAM_GB} GB RAM available - need at least 24 GB"
fi
echo "RAM: ${AVAIL_RAM_GB:-unknown} GB"

AVAIL_DISK_GB="$(df -BG --output=avail "$REPO_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)"
if [[ "${AVAIL_DISK_GB:-0}" -gt 0 && "${AVAIL_DISK_GB}" -lt 50 ]]; then
  fail "only ${AVAIL_DISK_GB} GB free disk - need at least 50 GB"
fi
echo "Disk: ${AVAIL_DISK_GB:-unknown} GB free"

# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/${MODEL}_${STAMP}.log"
PIDFILE="${LOG_DIR}/${MODEL}.pid"

echo "Starting ${MODEL} training"
echo "  config : ${CONFIG}"
echo "  log    : ${LOG}"
echo "  pidfile: ${PIDFILE}"

cd "$REPO_ROOT/python"

# ``setsid`` detaches the trainer from the controlling terminal's process
# group. A plain ``nohup ... &`` still receives the SIGHUP/SIGTERM that a
# closing shell (or a CI runner tearing down its job) sends to that group,
# which would kill a 48 h run in its sleep. ``setsid`` puts the trainer in
# its own session, so it survives.
if command -v setsid >/dev/null 2>&1; then
  setsid nohup "$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" "$@" \
    > "$REPO_ROOT/$LOG" 2>&1 < /dev/null &
else
  nohup "$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" "$@" \
    > "$REPO_ROOT/$LOG" 2>&1 < /dev/null &
fi
PID=$!
disown "$PID" 2>/dev/null || true

echo "$PID" > "$REPO_ROOT/$PIDFILE"
echo "  pid    : ${PID}"
echo ""
echo "Monitor with:"
echo "  tail -f ${LOG}"
echo "  watch -n 10 nvidia-smi"
echo ""
echo "Stop gracefully (saves latest.pt):"
echo "  kill -TERM ${PID}"
echo "Resume after any interruption:"
echo "  bash scripts/train_continuous.sh ${MODEL}"
