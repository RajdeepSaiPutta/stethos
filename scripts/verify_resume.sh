#!/usr/bin/env bash
# Verify that a training run resumes correctly after an uncontrolled kill.
#
#   bash scripts/verify_resume.sh <model> [seconds_before_kill]
#
# The script:
#   1. launches the model training in the background,
#   2. waits until at least one checkpoint exists,
#   3. sends SIGKILL (no cleanup, no graceful save),
#   4. restarts the same command,
#   5. asserts the new log reports a resume and that the epoch sequence is
#      contiguous.
#
# Exits non-zero when the resume contract is violated.
set -euo pipefail

MODEL="${1:-}"
WAIT_SECONDS="${2:-20}"
if [[ -z "$MODEL" ]]; then
  echo "usage: $0 <model> [seconds_before_kill]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-logs}"
RUN_DIR="${RUN_DIR:-runs}"
CONFIG="${CONFIG:-python/plugins/${MODEL}/config.yaml}"

[[ -f "$CONFIG" ]] || { echo "ERROR: config not found: $CONFIG" >&2; exit 2; }
mkdir -p "$LOG_DIR"

MODEL_RUN_DIR="${RUN_DIR}/${MODEL}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_A="${LOG_DIR}/resume_${MODEL}_${STAMP}_a.log"
LOG_B="${LOG_DIR}/resume_${MODEL}_${STAMP}_b.log"

echo "== 1/4 first launch =="
cd "$REPO_ROOT/python"
"$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" > "$REPO_ROOT/$LOG_A" 2>&1 &
PID=$!

echo "waiting ${WAIT_SECONDS}s for the first checkpoint..."
sleep "$WAIT_SECONDS"

if ! kill -0 "$PID" 2>/dev/null; then
  echo "ERROR: training process exited before the kill - check $LOG_A" >&2
  tail -40 "$REPO_ROOT/$LOG_A" >&2 || true
  exit 1
fi

echo "== 2/4 SIGKILL (simulates a crash / power loss) =="
kill -9 "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true
sleep 2

CHECKPOINT_FOUND=0
if compgen -G "$REPO_ROOT/${MODEL_RUN_DIR}/*/latest.pt" > /dev/null; then
  CHECKPOINT_FOUND=1
fi
if [[ "$CHECKPOINT_FOUND" -eq 0 ]]; then
  echo "ERROR: no checkpoint found under ${MODEL_RUN_DIR} - the run cannot resume" >&2
  exit 1
fi
echo "checkpoint found: $(ls -1 "$REPO_ROOT/${MODEL_RUN_DIR}"/*/latest.pt | head -1)"

echo "== 3/4 restart =="
"$PYTHON_BIN" -m "plugins.${MODEL}.train" --config "$CONFIG" > "$REPO_ROOT/$LOG_B" 2>&1 &
PID2=$!
sleep 30
kill -TERM "$PID2" 2>/dev/null || true
wait "$PID2" 2>/dev/null || true

echo "== 4/4 assertions =="
if ! grep -q "Resumed from epoch" "$REPO_ROOT/$LOG_B"; then
  echo "FAIL: the restarted run did not report a resume" >&2
  grep -E "Resumed|epoch" "$REPO_ROOT/$LOG_B" | tail -20 >&2 || true
  exit 1
fi
echo "OK: $(grep -m1 'Resumed from epoch' "$REPO_ROOT/$LOG_B")"

# The epoch sequence across both logs must be contiguous.
python3 - "$REPO_ROOT/$LOG_A" "$REPO_ROOT/$LOG_B" <<'PY'
import re
import sys

pattern = re.compile(r"^Epoch (\d+)/", re.M)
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
