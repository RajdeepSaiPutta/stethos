#!/usr/bin/env bash
# Stethos — one-line install
#   curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
# or: wget -qO- https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash

set -euo pipefail

# The installers live on the GitHub Releases page — there is no model hub and
# no other download location. The release tag is resolved through the API so
# the script keeps working when the version changes.
REPO="RajdeepSaiPutta/stethos"
RELEASE_API="https://api.github.com/repos/$REPO/releases/latest"
INSTALL_DIR="$HOME/.local/bin"
DESKTOP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/64x64/apps"

echo "Installing Stethos..."

mkdir -p "$INSTALL_DIR" "$DESKTOP_DIR" "$ICON_DIR"

# Detect distro for package preference. The Linux installer carries the CPU
# runtime and the NVIDIA CUDA runtime in one executable, so the same file is
# right for a machine with an NVIDIA card and for a machine without one.
if command -v dpkg >/dev/null 2>&1; then
    PKG="deb"
    PKG_PATTERN="*_amd64.deb"
elif command -v rpm >/dev/null 2>&1; then
    PKG="rpm"
    PKG_PATTERN="*.x86_64.rpm"
elif command -v pacman >/dev/null 2>&1; then
    PKG="arch"
    PKG_PATTERN="*.pkg.tar.zst"
else
    PKG="appimage"
    PKG_PATTERN="*_amd64.AppImage"
fi

echo "Looking up the latest release..."
RELEASE_JSON="$(curl -fsSL "$RELEASE_API")"

# The assets of this platform. The download URL of the installer comes out
# of the JSON here; jq is not guaranteed to be installed, so the JSON is
# parsed with python.
#
# GitHub rejects a release asset of 2 GiB or more, and the Linux installer
# carries the CUDA runtime, so it is attached as numbered parts. The parts
# are listed in order and joined after the download.
ASSET_URLS="$(printf '%s' "$RELEASE_JSON" | python3 -c '
import json, re, sys

pattern = sys.argv[1]
release = json.load(sys.stdin)
assets = [a for a in release.get("assets", []) if "rocm" not in a.get("name", "")]

def matches(name):
    return re.match(pattern.replace("*", ".*") + "$", name) is not None or name.endswith(pattern[1:])

for asset in assets:
    name = asset.get("name", "")
    if matches(name):
        print(asset["browser_download_url"])
        break
else:
    # The file is attached as numbered parts. The part that ends the
    # list is the one that starts with ".part00".
    for asset in assets:
        name = asset.get("name", "")
        if name.endswith(".part00") and matches(name[: -len(".part00")]):
            prefix = name[: -len(".part00")]
            parts = sorted(
                (a for a in assets if a.get("name", "").startswith(prefix + ".part")),
                key=lambda a: a.get("name", ""),
            )
            for part in parts:
                print(part["browser_download_url"])
            break
' "$PKG_PATTERN")"

if [ -z "$ASSET_URLS" ]; then
    echo "No installer for this platform in the latest release." >&2
    echo "Download it manually: https://github.com/$REPO/releases" >&2
    exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
cd "$WORK_DIR"

PKG_NAME=""
for url in $ASSET_URLS; do
    name="$(basename "$url")"
    if command -v wget >/dev/null 2>&1; then
        wget -q "$url" -O "$name"
    else
        curl -fsSL "$url" -o "$name"
    fi
    [ -n "$PKG_NAME" ] || PKG_NAME="$name"
done

# The parts are joined into the file they were split from. The glob sorts
# them in order, and the parts are numbered with two digits.
if ls ./*.part* >/dev/null 2>&1; then
    JOINED="${PKG_NAME%.part*}"
    cat ./*.part* > "$JOINED"
    rm -f ./*.part*
    PKG_NAME="$JOINED"
fi

# The download is checked against the checksum the release publishes. The
# checksum describes the whole file, not the parts.
SUMS_URL="$(printf '%s' "$RELEASE_JSON" | python3 -c '
import json, sys
release = json.load(sys.stdin)
for asset in release.get("assets", []):
    name = asset.get("name", "")
    if name == "SHA256SUMS-linux.txt" or name == "SHA256SUMS-windows.txt" or name == "SHA256SUMS-macos.txt":
        print(asset["browser_download_url"])
        break
')"
if [ -n "$SUMS_URL" ]; then
    curl -fsSL "$SUMS_URL" -o SHA256SUMS.txt || true
    if [ -f SHA256SUMS.txt ]; then
        EXPECTED="$(awk -v f="$PKG_NAME" '$2 == f {print $1}' SHA256SUMS.txt)"
        if [ -n "$EXPECTED" ]; then
            ACTUAL="$(sha256sum "$PKG_NAME" | awk '{print $1}')"
            if [ "$EXPECTED" != "$ACTUAL" ]; then
                echo "The download does not match the published checksum." >&2
                echo "Expected $EXPECTED, got $ACTUAL" >&2
                exit 1
            fi
            echo "Checksum verified."
        fi
    fi
fi

echo "Installing $PKG_NAME..."
case $PKG in
    deb)   sudo dpkg -i "$PKG_NAME" || sudo apt-get install -f -y ;;
    rpm)   sudo rpm -i "$PKG_NAME" ;;
    arch)  sudo pacman -U --noconfirm "$PKG_NAME" ;;
    appimage)
        cp "$PKG_NAME" "$INSTALL_DIR/stethos"
        chmod +x "$INSTALL_DIR/stethos"
        # Extract icon & desktop file from AppImage
        (cd "$(dirname "$INSTALL_DIR/stethos")" && "$INSTALL_DIR/stethos" --appimage-extract >/dev/null 2>&1)
        cp squashfs-root/stethos.png "$ICON_DIR/stethos.png" 2>/dev/null || true
        cat > "$DESKTOP_DIR/stethos.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Stethos
Comment=Local respiratory diagnostics workstation
Exec=$INSTALL_DIR/stethos
Icon=stethos
Terminal=false
Categories=MedicalSoftware;Science;Utility;
StartupNotify=true
StartupWMClass=Stethos
DESK
        update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
        rm -rf squashfs-root
        ;;
esac

echo "Done! Launch from app menu or run: stethos"
