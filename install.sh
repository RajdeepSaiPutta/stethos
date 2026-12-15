#!/usr/bin/env bash
# Stethos — one-line install
#   curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
# or: wget -qO- https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash

set -euo pipefail

REPO="RajdeepSaiPutta/stethos"
RELEASE_API="https://api.github.com/repos/$REPO/releases/latest"
INSTALL_DIR="$HOME/.local/bin"
DESKTOP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/64x64/apps"

echo "Installing Stethos..."

mkdir -p "$INSTALL_DIR" "$DESKTOP_DIR" "$ICON_DIR"

# Detect platform
case "$(uname -s)" in
    Linux)
        PLATFORM="linux"
        # Detect GPU type
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
            GPU_TYPE="nvidia"
        elif command -v rocm-smi >/dev/null 2>&1 && rocm-smi >/dev/null 2>&1; then
            GPU_TYPE="amd"
        else
            GPU_TYPE="none"
        fi
        echo "Detected platform: Linux, GPU: $GPU_TYPE"
        ;;
    Darwin)
        PLATFORM="macos"
        echo "Detected platform: macOS"
        ;;
    CYGWIN*|MINGW*|MSYS*)
        PLATFORM="windows"
        echo "Detected platform: Windows"
        ;;
    *)
        echo "Unsupported platform: $(uname -s)" >&2
        exit 1
        ;;
esac

# Detect package format for Linux
if [ "$PLATFORM" = "linux" ]; then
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
    # For the combined GPU build, the asset name doesn't have -rocm or -cuda suffix
    # It's the main Linux build with both GPU runtimes
    ASSET_SUFFIX=""
else
    # Windows/macOS - just use the platform-specific installer
    echo "Windows and macOS installs are not yet supported via this script."
    echo "Please download the installer manually from: https://github.com/$REPO/releases"
    exit 1
fi

echo "Looking up the latest release..."
RELEASE_JSON="$(curl -fsSL "$RELEASE_API")"

# Find the asset URL for the combined GPU build (no suffix)
ASSET_URLS="$(printf '%s' "$RELEASE_JSON" | python3 -c '
import json, re, sys

pattern = sys.argv[1]
release = json.load(sys.stdin)
assets = release.get("assets", [])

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
    if name == "SHA256SUMS-linux.txt":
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
