#!/usr/bin/env bash
# Stethos — one-command install for Linux and macOS.
#
#   curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
#   # or: wget -qO- https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
#
# Windows: use install.ps1 instead (PowerShell):
#   irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex
#
# The script detects the OS, CPU architecture, GPU and (on Linux) the
# package manager, downloads the matching asset from the latest GitHub
# release, verifies it against the published SHA-256, installs it, and
# then downloads the Stethos test data into ~/Downloads/stethos-test-data/
# (override with STETHOS_TEST_DATA_DIR).
#
# Optional environment variables:
#   STETHOS_VERSION=v0.4.0        install that release instead of the latest
#   STETHOS_SKIP_TEST_DATA=1      do not download the test data
#   STETHOS_TEST_DATA_ONLY=1      only (re)download the test data
#   STETHOS_TEST_DATA_DIR=/path   where the test data goes
#   STETHOS_DRY_RUN=1             print what would be installed, then stop
set -euo pipefail
export LC_ALL=C

REPO="RajdeepSaiPutta/stethos"
RELEASES_URL="https://github.com/$REPO/releases"
RAW_BASE="https://raw.githubusercontent.com/$REPO/main"

TEST_DATA_DIR="${STETHOS_TEST_DATA_DIR:-$HOME/Downloads/stethos-test-data}"
TEST_DATA_ZIP="stethos-test-data.zip"
TEST_DATA_SUMS="SHA256SUMS-test-data.txt"

err() { printf '%s\n' "$*" >&2; }
have() { command -v "$1" >/dev/null 2>&1; }
flag_on() { case "${1:-}" in 1|true|TRUE|yes|YES) return 0 ;; *) return 1 ;; esac; }

# ---------------------------------------------------------------- downloads

download_file() { # url destination
    if have curl; then
        curl -fsSL --retry 3 -o "$2" "$1"
    elif have wget; then
        wget -q -O "$2" "$1"
    else
        err "Neither curl nor wget was found. Install curl and re-run:"
        err "  $RAW_BASE/install.sh"
        return 1
    fi
}

# Print "name<TAB>url" for every asset of a release JSON file. The parsing
# itself differs per machine (macOS ships perl but its python3 may be a
# stub, Linux desktops usually have python3), the selection below does not.
extract_assets() { # release.json
    local json="$1" out="$2" parser=""
    if [ "$(uname -s)" = "Darwin" ]; then
        for c in perl jq python3; do have "$c" && { parser="$c"; break; }; done
    else
        for c in python3 jq perl; do have "$c" && { parser="$c"; break; }; done
    fi
    case "$parser" in
        python3)
            python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
for a in d.get("assets", []):
    print(a["name"] + "\t" + a["browser_download_url"])' "$json" </dev/null >"$out" 2>/dev/null || true ;;
        jq)
            jq -r '.assets[]? | [.name, .browser_download_url] | @tsv' "$json" >"$out" 2>/dev/null || true ;;
        perl)
            perl -MJSON::PP -e '
local $/;
open my $fh, "<", $ARGV[0] or exit 1;
my $d = decode_json(<$fh>);
for my $a (@{ $d->{assets} // [] }) { print $a->{name}, "\t", $a->{browser_download_url}, "\n"; }' "$json" >"$out" 2>/dev/null || true ;;
        *)
            err "No JSON parser found (looked for python3, jq, perl). Install one and re-run."
            return 1 ;;
    esac
    if [ ! -s "$out" ]; then
        err "Could not read the asset list of the release."
        return 1
    fi
}

asset_url() { # exact asset name -> url (empty when the release has none)
    awk -F '\t' -v n="$1" '$1 == n {print $2; exit}' "$ASSETS_TSV"
}

# Print the download URL(s) for the assets matching $1 (extended regex on
# the asset name), skipping names containing $2. A plain asset wins; when
# the file only exists as .partNN pieces (GitHub's 2 GiB asset limit),
# every part is printed, in name order.
select_asset_urls() { # regex exclude-substring
    local pattern="$1" exclude="${2:-}" first=""
    # Match against the name field only: the line continues with a tab and
    # the URL, whose ending would otherwise satisfy a trailing $ anchor.
    # The pattern travels in the environment, not with awk -v, whose
    # escape processing would turn "\." into a plain ".".
    STETHOS_ASSET_RE="$pattern" awk -F '\t' '$1 ~ ENVIRON["STETHOS_ASSET_RE"] {print}' "$ASSETS_TSV" >"$WORK_DIR/candidates.tsv" || true
    if [ -n "$exclude" ] && [ -s "$WORK_DIR/candidates.tsv" ]; then
        grep -v -F -e "$exclude" "$WORK_DIR/candidates.tsv" >"$WORK_DIR/candidates2.tsv" || true
        mv "$WORK_DIR/candidates2.tsv" "$WORK_DIR/candidates.tsv"
    fi
    if [ ! -s "$WORK_DIR/candidates.tsv" ]; then
        return 1
    fi
    first="$(grep -v '\.part[0-9]' "$WORK_DIR/candidates.tsv" | head -n 1 || true)"
    if [ -n "$first" ]; then
        printf '%s\n' "$first" | cut -f2
        return 0
    fi
    sort "$WORK_DIR/candidates.tsv" | cut -f2
}

sha256_of() { # file
    if have sha256sum; then sha256sum "$1" | awk '{print $1}'
    elif have shasum; then shasum -a 256 "$1" | awk '{print $1}'
    else return 1; fi
}

verify_download() { # sums-asset-name file-name path
    local sums_url expected actual
    sums_url="$(asset_url "$1")" || true
    if [ -z "$sums_url" ]; then
        err "No $1 in this release — skipping the checksum check."
        return 0
    fi
    download_file "$sums_url" "$WORK_DIR/$1" || return 1
    expected="$(awk -v f="$2" '{ fn=$2; sub(/^\*/, "", fn); if (fn == f) print $1 }' "$WORK_DIR/$1" | head -n 1)"
    if [ -z "$expected" ]; then
        err "No checksum line for $2 in $1 — skipping the checksum check."
        return 0
    fi
    actual="$(sha256_of "$3")" || { err "No sha256sum/shasum found — skipping the checksum check."; return 0; }
    if [ "$expected" != "$actual" ]; then
        err "Checksum mismatch for $2."
        err "  expected $expected"
        err "  got      $actual"
        return 1
    fi
    log "Checksum verified for $2."
}

# ---------------------------------------------------------------- test data

copy_test_data() { # source-folder
    local src="$1" count
    mkdir -p "$TEST_DATA_DIR" || return 1
    cp -R "$src"/. "$TEST_DATA_DIR"/ || return 1
    count="$(find "$TEST_DATA_DIR" -type f | wc -l | tr -d ' ')"
    log "Test data installed: $TEST_DATA_DIR ($count files)"
    log "  Start with: $TEST_DATA_DIR/README.md"
}

fetch_test_data() {
    local extract="$WORK_DIR/testdata" src="" zip_url=""
    mkdir -p "$extract" || return 1
    zip_url="$(asset_url "$TEST_DATA_ZIP")" || true

    if [ -n "$zip_url" ]; then
        log "Downloading the Stethos test data ($TEST_DATA_ZIP)..."
        download_file "$zip_url" "$extract/$TEST_DATA_ZIP" || return 1
        verify_download "$TEST_DATA_SUMS" "$TEST_DATA_ZIP" "$extract/$TEST_DATA_ZIP" || return 1
        if have unzip; then
            unzip -q -o "$extract/$TEST_DATA_ZIP" -d "$extract/out" || return 1
        elif have python3; then
            python3 -m zipfile -e "$extract/$TEST_DATA_ZIP" "$extract/out" </dev/null || return 1
        else
            err "Neither unzip nor python3 was found to unpack the test data."
            return 1
        fi
    else
        # Releases before stethos-test-data.zip existed: take the test-data
        # folder out of the source archive of the same tag instead.
        local archive_url
        if [ -n "${TAG:-}" ]; then
            archive_url="https://github.com/$REPO/archive/refs/tags/$TAG.tar.gz"
        else
            archive_url="https://github.com/$REPO/archive/refs/heads/main.tar.gz"
        fi
        log "Downloading the Stethos test data (source archive)..."
        download_file "$archive_url" "$extract/repo.tar.gz" || return 1
        tar -xzf "$extract/repo.tar.gz" -C "$extract" || return 1
    fi

    if [ -d "$extract/out/test-data" ]; then
        src="$extract/out/test-data"
    else
        src="$(find "$extract" -maxdepth 3 -type d -name test-data | head -n 1)"
    fi
    if [ -z "$src" ] || [ ! -d "$src" ]; then
        err "The downloaded archive does not contain a test-data folder."
        return 1
    fi
    copy_test_data "$src"
}

# ------------------------------------------------------------------ install

install_linux_package() { # deb|rpm path
    local kind="$1" file="$2"
    if [ "$kind" = deb ]; then
        if have apt-get; then $SUDO apt-get install -y "$file"
        else $SUDO dpkg -i "$file"; fi
    else
        if have dnf; then $SUDO dnf install -y "$file"
        elif have yum; then $SUDO yum install -y "$file"
        elif have zypper; then $SUDO zypper --non-interactive install "$file"
        else $SUDO rpm -i "$file"; fi
    fi
}

install_appimage() { # path
    local target="$HOME/.local/bin/stethos"
    local desktop_dir="$HOME/.local/share/applications"
    local icon_dir="$HOME/.local/share/icons/hicolor/64x64/apps"
    mkdir -p "$(dirname "$target")" "$desktop_dir" "$icon_dir"
    cp "$1" "$target" && chmod +x "$target" || return 1
    (cd "$WORK_DIR" && "$target" --appimage-extract </dev/null >/dev/null 2>&1) || true
    if [ -f "$WORK_DIR/squashfs-root/stethos.png" ]; then
        cp "$WORK_DIR/squashfs-root/stethos.png" "$icon_dir/stethos.png" 2>/dev/null || true
        rm -rf "$WORK_DIR/squashfs-root"
    fi
    cat >"$desktop_dir/stethos.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Stethos
Comment=Local respiratory diagnostics workstation
Exec=$target
Icon=stethos
Terminal=false
Categories=MedicalSoftware;Science;Utility;
StartupNotify=true
StartupWMClass=Stethos
DESK
    have update-desktop-database && update-desktop-database "$desktop_dir" >/dev/null 2>&1 || true
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *) err "Note: ~/.local/bin is not on your PATH, so run $target directly." ;;
    esac
}

install_macos_dmg() { # path
    local dmg="$1" mnt="$WORK_DIR/mnt" app="" dest="/Applications" base=""
    mkdir -p "$mnt"
    hdiutil attach -nobrowse -readonly -mountpoint "$mnt" "$dmg" >/dev/null || return 1
    app="$(find "$mnt" -maxdepth 1 -name '*.app' | head -n 1)"
    if [ -z "$app" ]; then
        err "No .app bundle found inside the downloaded .dmg."
        hdiutil detach "$mnt" >/dev/null 2>&1 || true
        return 1
    fi
    base="$(basename "$app")"
    if [ ! -w "/Applications" ]; then
        dest="$HOME/Applications"
        mkdir -p "$dest"
    fi
    rm -rf "$dest/$base"
    ditto "$app" "$dest/$base" || { hdiutil detach "$mnt" >/dev/null 2>&1 || true; return 1; }
    hdiutil detach "$mnt" >/dev/null 2>&1 || true
    # The release build is ad-hoc signed; dropping the quarantine flag keeps
    # Gatekeeper from blocking the first launch.
    xattr -dr com.apple.quarantine "$dest/$base" >/dev/null 2>&1 || true
    log "Installed $dest/$base"
}

# --------------------------------------------------------------------- main

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
ASSETS_TSV="$WORK_DIR/assets.tsv"
SUDO=""
TAG=""

log() { printf '%s\n' "$*"; }

main() {
    local os arch gpu="" pattern="" exclude="" sums_name="" fmt=""
    os="$(uname -s)"
    arch="$(uname -m)"

    # ---- look up the release -------------------------------------------------
    local api_url
    if [ -n "${STETHOS_VERSION:-}" ]; then
        case "$STETHOS_VERSION" in
            v*) TAG="$STETHOS_VERSION" ;;
            *) TAG="v$STETHOS_VERSION" ;;
        esac
        api_url="https://api.github.com/repos/$REPO/releases/tags/$TAG"
    else
        api_url="https://api.github.com/repos/$REPO/releases/latest"
    fi
    log "Looking up the Stethos release${TAG:+ $TAG}..."
    download_file "$api_url" "$WORK_DIR/release.json" || {
        err "Could not reach the GitHub Releases API."
        err "Retry, or download manually: $RELEASES_URL"
        exit 1
    }
    if [ -z "$TAG" ]; then
        TAG="$(grep -o '"tag_name"[[:space:]]*:[[:space:]]*"[^"]*"' "$WORK_DIR/release.json" | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/')"
    fi
    extract_assets "$WORK_DIR/release.json" "$ASSETS_TSV" || exit 1

    # ---- test-data-only mode --------------------------------------------------
    if flag_on "${STETHOS_TEST_DATA_ONLY:-}"; then
        if ! fetch_test_data; then
            err "Downloading the test data failed. Get it manually:"
            err "  $RELEASES_URL  (asset: $TEST_DATA_ZIP)"
            err "  or unpack test-data/ from $REPO/archive/refs/tags/${TAG:-latest}.tar.gz into $TEST_DATA_DIR"
            exit 1
        fi
        exit 0
    fi

    # ---- detect the best build for this machine -------------------------------
    case "$os" in
        Linux)
            if [ "$arch" != "x86_64" ]; then
                err "No Linux build is shipped for architecture '$arch' (the Linux packages are x86-64)."
                err "Manual download: $RELEASES_URL"
                exit 1
            fi
            # The Linux package is one combined build (CPU + CUDA 12 + ROCm
            # 6.1); the GPU only decides what the sidecar reports, so it is
            # detected for information, not to pick a different file.
            if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
                gpu="NVIDIA ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1))"
            elif have rocm-smi && rocm-smi >/dev/null 2>&1; then
                gpu="AMD ROCm"
            elif have lspci && lspci 2>/dev/null | grep -qi 'vga\|3d controller'; then
                gpu="GPU present (see the app status bar for the device)"
            else
                gpu="none detected — CPU runtime will be used"
            fi
            if [ "$(id -u)" != "0" ] && have sudo; then SUDO="sudo"; fi
            if { have dpkg || have apt-get; } && { [ -n "$SUDO" ] || [ "$(id -u)" = "0" ]; }; then
                fmt="deb"
                pattern='^Stethos_[^_]*_amd64\.deb(\.part[0-9][0-9]*)?$'
                exclude="-rocm"
            elif have dnf || have yum || have zypper || have rpm; then
                if [ -n "$SUDO" ] || [ "$(id -u)" = "0" ]; then
                    fmt="rpm"
                    pattern='^Stethos-.*\.x86_64\.rpm(\.part[0-9][0-9]*)?$'
                    exclude="-rocm"
                fi
            fi
            if [ -z "$fmt" ]; then
                # Arch and every other distro (or a machine without sudo):
                # the AppImage needs no package manager and no root.
                fmt="appimage"
                pattern='^Stethos_.*_amd64\.AppImage(\.part[0-9][0-9]*)?$'
                exclude="-rocm"
            fi
            sums_name="SHA256SUMS-linux.txt"
            log "Detected: Linux x86_64, GPU: $gpu, package: $fmt"
            ;;
        Darwin)
            if [ "$arch" != "arm64" ] && [ "$arch" != "aarch64" ]; then
                err "No macOS build is shipped for '$arch' (releases are Apple Silicon/arm64 only)."
                err "Manual download: $RELEASES_URL"
                exit 1
            fi
            fmt="dmg"
            pattern='^Stethos_.*_(aarch64|arm64)\.dmg$'
            sums_name="SHA256SUMS-macos.txt"
            log "Detected: macOS $arch (Apple Silicon), package: dmg"
            ;;
        CYGWIN*|MINGW*|MSYS*)
            err "This looks like a Windows shell. On Windows run the PowerShell installer:"
            err "  irm $RAW_BASE/install.ps1 | iex"
            exit 1
            ;;
        *)
            err "Unsupported operating system: $os"
            err "Manual download: $RELEASES_URL"
            exit 1
            ;;
    esac

    local asset_urls
    asset_urls="$(select_asset_urls "$pattern" "$exclude")" || {
        err "No $fmt installer for this machine in release ${TAG:-latest}."
        err "Manual download: $RELEASES_URL"
        exit 1
    }

    if flag_on "${STETHOS_DRY_RUN:-}"; then
        log "Dry run — nothing will be downloaded or installed."
        log "Release: ${TAG:-latest}"
        printf '%s\n' "$asset_urls" | while IFS= read -r u; do log "Asset: $(basename "$u")"; done
        log "Checksum file: $sums_name"
        if flag_on "${STETHOS_SKIP_TEST_DATA:-}"; then
            log "Test data: skipped (STETHOS_SKIP_TEST_DATA)"
        elif [ -n "$(asset_url "$TEST_DATA_ZIP")" ]; then
            log "Test data: $TEST_DATA_ZIP from the release -> $TEST_DATA_DIR"
        else
            log "Test data: test-data/ from the source archive -> $TEST_DATA_DIR"
        fi
        exit 0
    fi

    # ---- download (joining split parts when the release split the file) -------
    log "Downloading Stethos ${TAG:-latest}..."
    local pkg_name="" url name downloaded=0
    while IFS= read -r url; do
        [ -n "$url" ] || continue
        name="$(basename "$url")"
        log "  $name"
        download_file "$url" "$WORK_DIR/$name" || { err "Downloading $name failed."; exit 1; }
        if [ -z "$pkg_name" ]; then pkg_name="$name"; fi
        downloaded=$((downloaded + 1))
    done <<<"$asset_urls"
    if [ "$downloaded" -eq 0 ] || [ -z "$pkg_name" ]; then
        err "The download did not produce an installer file."
        exit 1
    fi
    if cd "$WORK_DIR" && ls ./*.part[0-9]* >/dev/null 2>&1; then
        local joined="${pkg_name%.part*}"
        cat "$WORK_DIR"/*.part* >"$WORK_DIR/$joined" || { err "Joining the split installer failed."; exit 1; }
        rm -f "$WORK_DIR"/*.part*
        pkg_name="$joined"
        log "Joined the split installer into $pkg_name"
    fi

    verify_download "$sums_name" "$pkg_name" "$WORK_DIR/$pkg_name" || exit 1

    # ---- install ---------------------------------------------------------------
    log "Installing $pkg_name..."
    case "$os-$fmt" in
        Linux-deb|Linux-rpm) install_linux_package "$fmt" "$WORK_DIR/$pkg_name" ;;
        Linux-appimage) install_appimage "$WORK_DIR/$pkg_name" ;;
        Darwin-dmg) install_macos_dmg "$WORK_DIR/$pkg_name" ;;
        *) err "No installer path for $os/$fmt."; exit 1 ;;
    esac
    log "Stethos installed."

    # ---- test data ---------------------------------------------------------------
    if flag_on "${STETHOS_SKIP_TEST_DATA:-}"; then
        log "Skipping the test data (STETHOS_SKIP_TEST_DATA is set)."
        log "Get it later from $RELEASES_URL (asset: $TEST_DATA_ZIP)."
    elif ! fetch_test_data; then
        err "Stethos is installed, but downloading the test data failed."
        err "Get it manually: $RELEASES_URL (asset: $TEST_DATA_ZIP)"
        err "or unpack test-data/ from https://github.com/$REPO/archive/refs/tags/${TAG:-v0.4.0}.tar.gz into $TEST_DATA_DIR"
        exit 1
    fi

    case "$os" in
        Darwin) log "Launch it:  open -a Stethos" ;;
        *) log "Launch it:  stethos   (or from your application menu)" ;;
    esac
    log "Done."
}

main "$@"
