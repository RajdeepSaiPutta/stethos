#!/usr/bin/env bash
# Verify that a training run resumes correctly after an uncontrolled kill.
#
#   bash scripts/verify_resume.sh <model> [max_wait_seconds]
#
# The script:
#   1. launches the model training in the background,
#   2. waits until the first checkpoint appears,
#   3. sends SIGKILL (no cleanup, no graceful save) if the run is still alive,
#   4. restarts the same command,
#   5. asserts the new log reports a resume and that the epoch sequence is
#      contiguous across the interruption.
#
# Exits non-zero when the resume contract is violated.
set -euo pipefail

MODEL="${1:-}"
MAX_WAIT="${2:-180}"
if [[ -z "$MODEL" ]]; then
  echo "usage: $0 <model> [max_wait_seconds]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-logs}"
RUN_DIR="${RUN_DIR:-runs}"
CONFIG="${CONFIG:-python/plugins/${MODEL}/config.yaml}"
[[ "$CONFIG" != /* ]] && CONFIG="$REPO_ROOT/$CONFIG"

[[ -f "$CONFIG" ]] || { echo "ERROR: config not found: $CONFIG" >&2; exit 2; }
mkdir -p "$LOG_DIR"

MODEL_RUN_DIR="$REPO_ROOT/${RUN_DIR}/${MODEL}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_A="${LOG_DIR}/resume_${MODEL}_${STAMP}_a.log"
LOG_B="${LOG_DIR}/resume_${MODEL}_${STAMP}_b.log"

echo "== 1/4 first launch =="
cd "$REPO_ROOT/python"
"$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" > "$REPO_ROOT/$LOG_A" 2>&1 &
PID=$!

echo "waiting for the first checkpoint (max ${MAX_WAIT}s)..."
DEADLINE=$(( $(date +%s) + MAX_WAIT ))
FOUND=0
while [[ $(date +%s) -lt $DEADLINE ]]; do
  if compgen -G "$MODEL_RUN_DIR/*/latest.pt" > /dev/null; then
    FOUND=1
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "  the run exited before a checkpoint could be observed"
    break
  fi
  sleep 0.5
done

if [[ "$FOUND" -eq 0 ]]; then
  echo "ERROR: no checkpoint appeared under ${MODEL_RUN_DIR}" >&2
  tail -n 30 "$REPO_ROOT/$LOG_A" >&2 || true
  exit 1
fi
echo "checkpoint found: $(ls -1 "$MODEL_RUN_DIR"/*/latest.pt | head -1)"

echo "== 2/4 SIGKILL (simulates a crash / power loss) =="
if kill -0 "$PID" 2>/dev/null; then
  kill -9 "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  echo "  process killed with SIGKILL"
else
  wait "$PID" 2>/dev/null || true
  echo "  the run had already finished - resuming from its last checkpoint"
fi
sleep 1

echo "== 3/4 restart =="
"$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" > "$REPO_ROOT/$LOG_B" 2>&1 &
PID2=$!
sleep 30
kill -TERM "$PID2" 2>/dev/null || true
wait "$PID2" 2>/dev/null || true

echo "== 4/4 assertions =="
if ! grep -q "Resumed from epoch" "$REPO_ROOT/$LOG_B"; then
  echo "FAIL: the restarted run did not report a resume" >&2
  grep -E "Resumed|Epoch" "$REPO_ROOT/$LOG_B" | tail -n 20 >&2 || true
  exit 1
fi
echo "OK: $(grep -m1 'Resumed from epoch' "$REPO_ROOT/$LOG_B")"

# The epoch sequence across both logs must be contiguous.
python3 - "$REPO_ROOT/$LOG_A" "$REPO_ROOT/$LOG_B" <<'PY'
import re
import sys

pattern = re.compile(r"Epoch\s+(\d+)/", re.I)
epochs = []
for path in sys.argv[1:]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    epochs.extend(int(m.group(1)) for m in pattern.finditer(text))

if not epochs:
    print("FAIL: no epoch lines found in the logs")
    raise SystemExit(1)

uniq = sorted(set(epochs))
gaps = [(a, b) for a, b in zip(uniq, uniq[1:]) if b != a + 1]
print(f"epochs observed: {uniq[0]}..{uniq[-1]} ({len(uniq)} unique)")
if gaps:
    print(f"FAIL: non-contiguous epoch sequence: {gaps}")
    raise SystemExit(1)
if len(uniq) < 2:
    print("FAIL: the run never produced a second epoch")
    raise SystemExit(1)
print("OK: epoch sequence is contiguous across the interruption")
PY

echo ""
echo "PASS - resume contract verified"
echo "logs: $LOG_A"
echo "      $LOG_B"
