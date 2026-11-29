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

# Detect distro for package preference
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

# The download URL of the asset whose name matches the pattern. jq is not
# guaranteed to be installed, so the JSON is parsed with python.
PKG_URL="$(printf '%s' "$RELEASE_JSON" | python3 -c '
import json, re, sys
pattern = sys.argv[1]
release = json.load(sys.stdin)
assets = release.get("assets", [])
for asset in assets:
    name = asset.get("name", "")
    # the CUDA and ROCm variants carry the same package names as the CPU
    # build, so they are skipped here: the one-line installer ships the CPU
    # build, which runs everywhere.
    if "cuda" in name or "rocm" in name:
        continue
    if re.match(pattern.replace("*", ".*") + "$", name) or name.endswith(pattern[1:]):
        print(asset["browser_download_url"])
        break
' "$PKG_PATTERN")"

if [ -z "$PKG_URL" ]; then
    echo "No installer for this platform in the latest release." >&2
    echo "Download it manually: https://github.com/$REPO/releases" >&2
    exit 1
fi

PKG_NAME="$(basename "$PKG_URL")"
echo "Downloading $PKG_NAME..."
cd "$(mktemp -d)"
if command -v wget >/dev/null 2>&1; then
    wget -q "$PKG_URL" -O "$PKG_NAME"
else
    curl -fsSL "$PKG_URL" -o "$PKG_NAME"
fi

echo "Installing..."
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
