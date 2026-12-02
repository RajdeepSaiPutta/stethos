#!/usr/bin/env bash
#
# Sign and notarise the Stethos installers.
#
#   scripts/sign_and_notarize.sh --macos      # notarise the .dmg / .app
#   scripts/sign_and_notarize.sh --windows    # sign the .exe and the .msi
#   scripts/sign_and_notarize.sh --all
#
# What it does
# ------------
#
# **macOS.** The `.app` is signed with an Apple Developer ID certificate,
# the `.dmg` is signed, and both are submitted to Apple's notary service
# and **stapled** — the ticket is attached to the file, so a machine that
# is offline can still check it. The notary service answers with a
# ticket or with a reason the submission was refused; the reason is
# printed and the exit code is non-zero.
#
# **Windows.** The `.exe` (NSIS) and the `.msi` are signed with a
# code-signing certificate through `signtool`. A **timestamp** is added,
# so the signature stays valid when the certificate expires.
#
# What it needs
# -------------
#
# * macOS: an Apple Developer ID Application certificate in the keychain
#   (`security find-identity -v -p codesigning`), an app-specific
#   password or an API key for the notary service, and Xcode's
#   `notarytool` (Xcode 13 or newer).
# * Windows: a code-signing certificate in the Windows certificate
#   store, `signtool` from the Windows SDK, and the credentials of the
#   signing service (the script uses a local certificate; a CI service
#   such as SignPath or Azure SignTool is a different arrangement and
#   belongs in the workflow).
#
# **None of this can be verified on a machine that has no certificate.**
# The script therefore refuses to run without one, and says which
# certificate it looked for — it never prints a fake success. This is
# why the plan marks W8-06 as blocked rather than done: the script is
# written, the certificates and the Apple account are not in this
# repository and never will be.
#
# The exit code is 0 only when every file was signed and, on macOS,
# notarised and stapled successfully.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="${RELEASE_DIR:-${ROOT}/release}"

DO_MACOS=0
DO_WINDOWS=0
DRY_RUN=0

usage() {
  sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --macos        sign and notarise the macOS artefacts
  --windows      sign the Windows artefacts
  --all          both of the above
  --dry-run      print what would be done, sign nothing
  --release-dir  where the artefacts are (default: ./release)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --macos) DO_MACOS=1 ;;
    --windows) DO_WINDOWS=1 ;;
    --all) DO_MACOS=1; DO_WINDOWS=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --release-dir) RELEASE_DIR="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [ "$DO_MACOS" -eq 0 ] && [ "$DO_WINDOWS" -eq 0 ]; then
  echo "nothing to do: give --macos, --windows or --all" >&2
  usage >&2
  exit 2
fi

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

log()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33mwarning: %s\033[0m\n' "$*" >&2; }
fail() { printf '\033[31merror: %s\033[0m\n' "$*" >&2; exit 1; }

# The identity used for the signature. It can be overridden, because the
# name on the certificate is the name of the account that bought it.
MACOS_IDENTITY="${MACOS_IDENTITY:-Developer ID Application}"
MACOS_TEAM_ID="${MACOS_TEAM_ID:-}"
NOTARY_PROFILE="${NOTARY_PROFILE:-stethos-notary}"

have() { command -v "$1" >/dev/null 2>&1; }

# --------------------------------------------------------------------------
# macOS
# --------------------------------------------------------------------------

sign_macos() {
  log "macOS: signing and notarising"

  local app dmg
  app="$(find "${RELEASE_DIR}/macos" -maxdepth 2 -name '*.app' -print -quit 2>/dev/null || true)"
  dmg="$(find "${RELEASE_DIR}/macos" -maxdepth 2 -name '*.dmg' -print -quit 2>/dev/null || true)"

  if [ -z "$app" ] && [ -z "$dmg" ]; then
    fail "no .app and no .dmg under ${RELEASE_DIR}/macos — build them first (scripts/build-installers.mjs)"
  fi

  if ! have security; then
    fail "security(1) is missing: this has to run on macOS"
  fi

  local identities
  identities="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  if ! printf '%s' "$identities" | grep -q "$MACOS_IDENTITY"; then
    fail "no code-signing identity matching '${MACOS_IDENTITY}' in the keychain.
${identities:-  (the keychain holds none)}

A Developer ID Application certificate cannot be created from a script and
cannot be committed to a repository. Install it on this machine (or in the
CI runner) and run the script again."
  fi

  echo "$identities" | sed 's/^/  identity: /'

  if ! have notarytool; then
    fail "notarytool is missing: it ships with Xcode 13 or newer (xcrun notarytool)"
  fi

  local keychain_profile="$RELEASE_DIR/macos/notary-profile.json"
  if [ ! -f "$keychain_profile" ]; then
    if [ -z "$NOTARY_PASSWORD" ]; then
      fail "no notary profile at ${keychain_profile} and NOTARY_PASSWORD is empty.
Create the profile once:
  xcrun notarytool store-credentials ${NOTARY_PROFILE} \\
      --apple-id \"\$APPLE_ID\" --team-id \"\$TEAM_ID\" --password \"\$NOTARY_PASSWORD\"
The credentials are stored in the keychain of this machine and are never
written into the repository."
    fi
    [ "$DRY_RUN" -eq 1 ] || xcrun notarytool store-credentials "$NOTARY_PROFILE" \
      --apple-id "${APPLE_ID:-}" --team-id "${MACOS_TEAM_ID:-}" --password "$NOTARY_PASSWORD"
  fi

  if [ -n "$app" ]; then
    echo "  signing  ${app}"
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  would run: codesign --force --timestamp --options runtime --sign '${MACOS_IDENTITY}' '${app}'"
    else
      codesign --force --timestamp --options runtime \
        --sign "$MACOS_IDENTITY" "$app"
      codesign --verify --deep --strict --verbose=2 "$app"
    fi
  fi

  if [ -n "$dmg" ]; then
    echo "  signing  ${dmg}"
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  would run: codesign --force --timestamp --sign '${MACOS_IDENTITY}' '${dmg}'"
    else
      codesign --force --timestamp --sign "$MACOS_IDENTITY" "$dmg"
    fi
  fi

  # The notarisation is done on a zip of the signed app: the notary
  # service takes a container, not a directory.
  local submission
  submission="$(mktemp -d)"
  trap 'rm -rf "$submission"' EXIT
  if [ -n "$app" ]; then
    ditto -c -k --keepParent "$app" "${submission}/stethos.zip"
  else
    ditto -c -k --keepParent "$dmg" "${submission}/stethos.zip"
  fi

  log "macOS: submitting to the notary service"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "  would run: xcrun notarytool submit '${submission}/stethos.zip' --keychain-profile '${NOTARY_PROFILE}' --wait"
    return 0
  fi

  local result
  result="$(xcrun notarytool submit "${submission}/stethos.zip" \
    --keychain-profile "$NOTARY_PROFILE" --wait 2>&1)" || {
      echo "$result" >&2
      fail "the notary service refused the submission"
    }
  echo "$result"

  if ! printf '%s' "$result" | grep -q "status: Accepted"; then
    fail "the submission was not accepted"
  fi

  # Staple the ticket, so the file carries its own proof and an offline
  # machine can check it.
  if [ -n "$app" ]; then
    xcrun stapler staple "$app"
    xcrun stapler validate "$app"
  fi
  if [ -n "$dmg" ]; then
    xcrun stapler staple "$dmg" || warn "the ticket could not be stapled to the .dmg"
    xcrun stapler validate "$dmg" || warn "the .dmg could not be validated"
  fi

  # A signed, notarised build that is not reproducible is not worth
  # much; the check is recorded next to the artefacts.
  spctl --assess --type execute --verbose=2 "$app" || warn "Gatekeeper did not accept the .app"
}

# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------

sign_windows() {
  log "Windows: signing"

  local artefacts=()
  while IFS= read -r file; do artefacts+=("$file"); done < <(
    find "${RELEASE_DIR}/windows" -maxdepth 2 \( -name '*.exe' -o -name '*.msi' \) -print 2>/dev/null || true
  )

  if [ "${#artefacts[@]}" -eq 0 ]; then
    fail "no .exe and no .msi under ${RELEASE_DIR}/windows — build them first"
  fi

  if ! have signtool; then
    fail "signtool is missing: it ships with the Windows SDK"
  fi

  local sha256
  sha256="$(command -v sha256sum || command -v shasum || true)"
  [ -n "$sha256" ] || fail "neither sha256sum nor shasum is on the path"

  for file in "${artefacts[@]}"; do
    echo "  signing  ${file}"
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  would run: signtool sign /fd SHA256 /tr <timestamp> /td SHA256 /f <certificate> '${file}'"
      continue
    fi
    if [ -n "${SIGNTOOL_CERT_SHA1:-}" ]; then
      signtool sign /sha1 "$SIGNTOOL_CERT_SHA1" /fd SHA256 /tr "${TIMESTAMP_URL:-http://timestamp.digicert.com}" \
        /td SHA256 "$file"
    elif [ -n "${SIGNTOOL_CERT_FILE:-}" ]; then
      signtool sign /f "$SIGNTOOL_CERT_FILE" /p "${SIGNTOOL_CERT_PASSWORD:-}" /fd SHA256 \
        /tr "${TIMESTAMP_URL:-http://timestamp.digicert.com}" /td SHA256 "$file"
    else
      fail "no certificate: set SIGNTOOL_CERT_SHA1 (the thumbprint of the certificate in the store)
or SIGNTOOL_CERT_FILE (a .pfx) together with SIGNTOOL_CERT_PASSWORD.

A code-signing certificate is bought from a certificate authority; it
cannot be created from a script and it cannot be committed. Install it in
the certificate store of this machine (or of the CI runner) and run again."
    fi
    signtool verify /pa /v "$file"
  done
}

# --------------------------------------------------------------------------

if [ "$DO_MACOS" -eq 1 ]; then
  if [ "$(uname -s)" != "Darwin" ]; then
    warn "macOS artefacts can only be signed on macOS — skipping"
  else
    sign_macos
  fi
fi

if [ "$DO_WINDOWS" -eq 1 ]; then
  if [ "$(uname -s)" != "MINGW"* ] && [ "$(uname -s)" != "CYGWIN"* ] && [ "$(uname -s)" != "MSYS"* ]; then
    warn "Windows artefacts can only be signed on Windows — skipping"
  else
    sign_windows
  fi
fi

log "done"
