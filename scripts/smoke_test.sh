#!/usr/bin/env bash
#
# Smoke test an installed Stethos.
#
#   scripts/smoke_test.sh                     # check the installation
#   scripts/smoke_test.sh --sidecar           # also start the sidecar and
#                                             #   run one inference
#   scripts/smoke_test.sh --installer <file>  # install it first, then check
#
# What it checks
# --------------
#
# The point of a smoke test is to answer one question: **does this build
# work on this machine?** So it checks the things that break first, in
# the order they break:
#
#   1. the sidecar binary exists and starts,
#   2. it answers `/health` and reports the execution provider,
#   3. the models it needs are present and loadable,
#   4. one inference runs and the answer has the shape the app expects,
#   5. the app binary is where the installer put it.
#
# Every check prints **PASS** or **FAIL** with the reason, and the exit
# code is the number of failures — so a CI job can use it directly.
#
# This script is **portable**: it runs on Ubuntu, on Windows (through
# Git Bash or WSL) and on macOS. The platform-specific parts are the
# paths and the name of the binary.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR="${INSTALL_DIR:-}"
INSTALLER=""
RUN_SIDECAR=0
PORT="${STETHOS_PORT:-8765}"
FAILURES=0
CHECKS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --sidecar) RUN_SIDECAR=1 ;;
    --installer) INSTALLER="$2"; shift ;;
    --install-dir) INSTALL_DIR="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    -h|--help) sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

pass() { CHECKS=$((CHECKS + 1)); printf '  \033[32mPASS\033[0m %s\n' "$*"; }
fail() { CHECKS=$((CHECKS + 1)); FAILURES=$((FAILURES + 1)); printf '  \033[31mFAIL\033[0m %s\n' "$*"; }
note() { printf '       %s\n' "$*"; }

is_windows() { case "$(uname -s)" in MINGW*|CYGWIN*|MSYS*) return 0 ;; *) return 1 ;; esac; }
is_macos()   { [ "$(uname -s)" = "Darwin" ]; }

# --------------------------------------------------------------------------
# 0. install, when asked
# --------------------------------------------------------------------------

if [ -n "$INSTALLER" ]; then
  echo "==> installing ${INSTALLER}"
  if is_windows; then
    case "$INSTALLER" in
      *.msi)  msiexec //i "$(cygpath -w "$INSTALLER")" //quiet //norestart ;;
      *.exe)  "$(cygpath -w "$INSTALLER")" /S ;;
      *) echo "unknown installer kind: $INSTALLER" >&2; exit 2 ;;
    esac
  elif is_macos; then
    hdiutil attach "$(cd "$(dirname "$INSTALLER")" && pwd)/$(basename "$INSTALLER")" -nobrowse -quiet
    volume="$(hdiutil info | grep -m1 '/Volumes/' | sed 's/.*\(\/Volumes\/.*\)/\1/')"
    if [ -d "${volume}/Stethos.app" ]; then
      cp -R "${volume}/Stethos.app" /Applications/ 2>/dev/null || cp -R "${volume}/Stethos.app" "$HOME/Applications/"
      INSTALL_DIR="$HOME/Applications/Stethos.app"
    fi
    hdiutil detach "$volume" -quiet
  else
    case "$INSTALLER" in
      *.deb) sudo apt-get install -y "$INSTALLER" ;;
      *.rpm) sudo dnf install -y "$INSTALLER" || sudo yum install -y "$INSTALLER" ;;
      *.AppImage) chmod +x "$INSTALLER" && INSTALL_DIR="$(dirname "$INSTALLER")" ;;
      *) echo "unknown installer kind: $INSTALLER" >&2; exit 2 ;;
    esac
  fi
fi

# --------------------------------------------------------------------------
# 1. find the sidecar
# --------------------------------------------------------------------------

echo "==> locating the installation"

SIDECAR=""
if [ -n "$INSTALL_DIR" ]; then
  if is_windows; then
    SIDECAR="$(find "$INSTALL_DIR" -iname 'stethos-sidecar*.exe' -print -quit 2>/dev/null || true)"
  else
    SIDECAR="$(find "$INSTALL_DIR" -name 'stethos-sidecar*' -type f -perm -u+x -print -quit 2>/dev/null || true)"
  fi
fi

if [ -z "$SIDECAR" ]; then
  for candidate in \
    "${STETHOS_SIDECAR:-}" \
    "$ROOT/src-tauri/binaries/stethos-sidecar" \
    "$ROOT/src-tauri/binaries/stethos-sidecar-x86_64-unknown-linux-gnu" \
    "$ROOT/src-tauri/binaries/stethos-sidecar-x86_64-pc-windows-msvc.exe" \
    "$ROOT/src-tauri/binaries/stethos-sidecar-aarch64-apple-darwin"
  do
    [ -n "$candidate" ] && [ -x "$candidate" ] && { SIDECAR="$candidate"; break; }
  done
fi

if [ -z "$SIDECAR" ]; then
  fail "the sidecar binary was not found"
  note "pass --install-dir, or set STETHOS_SIDECAR, or build it first"
  note "(node scripts/build-installers.mjs)"
  echo
  echo "${FAILURES} of ${CHECKS} checks failed"
  exit 1
fi
pass "the sidecar is at ${SIDECAR}"

# --------------------------------------------------------------------------
# 2. start it
# --------------------------------------------------------------------------

echo "==> starting the sidecar"

LOG="$(mktemp)"
# The smoke test runs on the machine of a user, and it must not touch
# the record of that user: a test that writes into the store of a
# clinician is a test that can damage the record of a clinician.  The
# sidecar is pointed at a store of its own, in a directory that is
# removed when the test is over.
WORK="$(mktemp -d)"
export STETHOS_DB_PATH="$WORK/stethos.db"
export STETHOS_OPERATOR_FILE="$WORK/operators.json"

# The sidecar refuses a request that does not carry the token of the
# session: the token is the secret that binds the loopback port to the
# process that owns it.  This script starts the sidecar itself, so it
# gives it a token of its own and carries it on every request.  A token
# that is already in the environment is used as it is, because that is
# the token the sidecar of an installed app runs with.  The token is
# never written to the file of the app: the sidecar takes the token of
# the environment and leaves the file of the user alone.
TOKEN="${STETHOS_SESSION_TOKEN:-}"
if [ -z "$TOKEN" ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))' 2>/dev/null || echo 'stethos-smoke-test-token')"
fi
export STETHOS_SESSION_TOKEN="$TOKEN"

# The sidecar reads its port from --port or from STETHOS_PORT; the
# environment variable is used because a binary built before the
# argument existed ignores an argument it does not know, while every
# build reads the environment.
STETHOS_PORT="$PORT" "$SIDECAR" >"$LOG" 2>&1 &
SIDECAR_PID=$!
cleanup() {
  if kill -0 "$SIDECAR_PID" 2>/dev/null; then
    kill "$SIDECAR_PID" 2>/dev/null || true
    wait "$SIDECAR_PID" 2>/dev/null || true
  fi
  rm -f "$LOG"
  rm -rf "$WORK"
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 2 -H "x-stethos-session: $TOKEN" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SIDECAR_PID" 2>/dev/null; then
    break
  fi
  sleep 0.5
done

if [ "$READY" -eq 0 ]; then
  fail "the sidecar did not answer /health within 30 seconds"
  note "the log said:"
  sed 's/^/       /' "$LOG" | tail -20
  echo
  echo "${FAILURES} of ${CHECKS} checks failed"
  exit 1
fi
pass "the sidecar answers /health"

HEALTH="$(curl -fsS --max-time 5 -H "x-stethos-session: $TOKEN" "http://127.0.0.1:${PORT}/health")"
note "health: $(printf '%s' "$HEALTH" | head -c 400)"

# --------------------------------------------------------------------------
# 3. the models
# --------------------------------------------------------------------------

echo "==> checking the models"

MODELS="$(curl -fsS --max-time 10 -H "x-stethos-session: $TOKEN" "http://127.0.0.1:${PORT}/models" || echo '{}')"
MODEL_COUNT="$(printf '%s' "$MODELS" | python3 -c 'import json,sys; print(len(json.load(sys.stdin).get("plugins", [])))' 2>/dev/null || echo 0)"

if [ "$MODEL_COUNT" -gt 0 ]; then
  pass "${MODEL_COUNT} plugins are installed"
  printf '%s' "$MODELS" | python3 -c '
import json, sys
data = json.load(sys.stdin)
for plugin in data.get("plugins", []):
    print("       -", plugin.get("name"), plugin.get("version", ""))
' 2>/dev/null || true
else
  fail "no plugin is installed"
  note "the installer must ship python/models/*.onnx"
fi

# --------------------------------------------------------------------------
# 4. one inference
# --------------------------------------------------------------------------

if [ "$RUN_SIDECAR" -eq 1 ]; then
  echo "==> running one inference"

  RESPONSE="$(curl -fsS --max-time 120 -X POST "http://127.0.0.1:${PORT}/inference" \
    -H "x-stethos-session: $TOKEN" \
    -H 'Content-Type: application/json' \
    -d '{"modality":"spirometry","data":{"parameters":{"fvc_l":6.64,"fev1_l":4.51}}}' 2>&1)"

  if printf '%s' "$RESPONSE" | python3 -c '
import json, sys
body = json.load(sys.stdin)
assert body.get("success") is True, body
results = body.get("results") or {}
assert results, "the answer carries no results"
# Every modality answers under its own key; what they share is that the
# envelope is there and the results are not empty.
assert "clinical_note" in results or "pattern" in results or "probabilities" in results, results
' 2>/dev/null; then
    pass "the sidecar answered an inference"
    note "$(printf '%s' "$RESPONSE" | head -c 300)"
  else
    fail "the inference did not answer with the expected envelope"
    note "$(printf '%s' "$RESPONSE" | head -c 400)"
  fi
fi

# --------------------------------------------------------------------------
# 5. the app
# --------------------------------------------------------------------------

echo "==> checking the application"

APP_FOUND=0
for candidate in \
  "$ROOT/src-tauri/target/release/stethos" \
  "$ROOT/src-tauri/target/release/stethos.exe" \
  "$ROOT/src-tauri/target/release/bundle/macos/Stethos.app" \
  "/usr/bin/stethos" \
  "/usr/local/bin/stethos" \
  "$HOME/Applications/Stethos.app" \
  "/Applications/Stethos.app"
do
  if [ -e "$candidate" ]; then
    APP_FOUND=1
    pass "the application is at ${candidate}"
    break
  fi
done

if [ "$APP_FOUND" -eq 0 ]; then
  fail "the application was not found"
  note "the smoke test checks the sidecar and the app separately; on a headless"
  note "machine the app may not be installed, and that is worth knowing"
fi

# --------------------------------------------------------------------------

echo
if [ "$FAILURES" -eq 0 ]; then
  printf '\033[32mall %d checks passed\033[0m\n' "$CHECKS"
  exit 0
fi
printf '\033[31m%d of %d checks failed\033[0m\n' "$FAILURES" "$CHECKS"
exit "$FAILURES"
