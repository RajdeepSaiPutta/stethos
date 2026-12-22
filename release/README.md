# stethos installers

ready-to-run installers for **linux**, **windows** and **macos**. each one is a normal desktop install: double-click it, follow the wizard, and stethos appears in the app drawer / start menu / applications folder. no terminal, no python, no separate model download — the inference engine and model weights are inside the package.

## one-command install (recommended)

open a terminal and paste **one command** for your operating system — nothing to download, clone or unzip first. it detects your OS, cpu architecture, gpu and (on linux) package manager, downloads the matching installer from the latest github release above — joining the numbered parts first when a file was split over github's 2 gib asset limit — verifies its sha-256 checksum, and installs it. it then also downloads the stethos test data (the `test-data/` folder of the repository, attached to every release as `stethos-test-data.zip`) into your downloads folder: `~/Downloads/stethos-test-data/` on linux/macos, `%USERPROFILE%\Downloads\stethos-test-data\` on windows. the `README.md` inside that folder says what each file is for.

**linux & macos:**

```bash
curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
```

**windows** (paste into `cmd.exe` or powershell):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex"
```

(already in powershell? the shorter `irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex` does the same.)

| your machine | what the one command installs |
| --- | --- |
| linux x64, debian/ubuntu family | `.deb` (appimage instead when there is no `sudo`) |
| linux x64, fedora/rhel/opensuse | `.rpm` |
| linux x64, any other distro (arch, …) | `.AppImage`, per-user under `~/.local/bin` |
| macos, apple silicon (arm64) | `.dmg`, app copied to `/Applications` |
| windows x64 with an nvidia card, driver 527.41+ | the `-cuda` nsis installer |
| any other windows x64 | the cpu nsis installer (msi if a release carries no `.exe`) |

there is no build for linux arm, intel macs or windows arm64; the scripts say so instead of downloading the wrong file. to pin a release add `STETHOS_VERSION=v0.4.0` (`curl … | STETHOS_VERSION=v0.4.0 bash`; `$env:STETHOS_VERSION='v0.4.0'; irm … | iex` on windows), to skip the test data set `STETHOS_SKIP_TEST_DATA=1`, and to re-fetch only the test data set `STETHOS_TEST_DATA_ONLY=1`.

## download

- **github releases (all platforms and both GPU variants):**
  <https://github.com/RajdeepSaiPutta/stethos/releases>

the binaries are also in the folders below on a machine that built them.

```
release/
├── linux/            cpu + cuda + rocm  .deb  .rpm  .AppImage  (+ install-linux.sh, README)
├── cuda/windows/     cpu + cuda  .exe (nsis)  .msi  (README)
├── windows/          cpu  .exe (nsis)  .msi
└── macos/            cpu  .dmg
```

every platform folder gets a checksum file next to the installers. the file
is named after the platform and the variant — `SHA256SUMS-linux.txt`,
`SHA256SUMS-windows.txt`,
`SHA256SUMS-windows-cuda.txt`, `SHA256SUMS-macos.txt`. the test data
(`stethos-test-data.zip`, unpacked to `stethos-test-data/` in the downloads
folder by the one-command installers) has its own `SHA256SUMS-test-data.txt`.
verify with:

```bash
sha256sum -c SHA256SUMS-linux.txt        # linux
shasum -a 256 -c SHA256SUMS-macos.txt    # macos
certutil -hashfile <file> SHA256         # windows, against SHA256SUMS-windows.txt
certutil -hashfile <file> SHA256         # windows cuda, against SHA256SUMS-windows-cuda.txt
```

## which build?

| build | platforms | size | notes |
| --- | --- | --- | --- |
| **cpu + cuda + rocm** | linux x64 | ~2.5 GiB | one executable with the cpu runtime, the nvidia cuda 12 runtime, and the amd rocm 6.1 runtime in it. runs the models on an nvidia gpu when the machine has one (requires driver 575.51.03+), on an amd gpu when the machine has one (requires ROCm 6.1 + amdgpu), and on the cpu otherwise. |
| **cpu + cuda** | windows x64 | ~2.0 GiB | one executable with the cpu runtime and the nvidia cuda runtime in it. runs the models on an nvidia gpu when the machine has a driver that supports cuda 12 (527.41 or newer), and on the cpu when it does not. |
| **cpu** | windows, macos arm64 | ~190–340 MiB | runs everywhere. the sidecar reports the provider it selected on `/health`. |

every linux package installs the same program: `/usr/bin/stethos` and
`/usr/bin/stethos-sidecar`. the gpu is used when the machine has one, and
the cpu runs the models when it does not, so a single install covers both
cases.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more. the linux
installers carry a gpu runtime and are larger than that, so each one is
attached as numbered parts (`Stethos_0.4.0_amd64.deb.part00`,
`.part01`, …). download every part of the file, join them in order, and
verify the result against the checksum of the whole file:

```bash
cat Stethos_0.4.0_amd64.deb.part* > Stethos_0.4.0_amd64.deb
sha256sum -c SHA256SUMS-linux.txt
```

the same instructions are attached to the release as `REASSEMBLE.md`. the
one-command installers above join the parts themselves and verify the result.

## install

### linux

| distro family | file | command |
| --- | --- | --- |
| debian / ubuntu / mint | `Stethos_<version>_amd64.deb` | double-click, or `sudo apt install ./Stethos_*.deb` |
| fedora / opensuse | `Stethos-<version>-1.x86_64.rpm` | double-click, or `sudo dnf install ./Stethos-*.rpm` |
| any distro, no root | `Stethos_<version>_amd64.AppImage` | `./release/linux/install-linux.sh Stethos_*.AppImage` |

all three register a desktop entry (`MedicalSoftware;Science;`) so the app shows up in the application menu and can be pinned to the dock. the appimage helper installs it per-user under `~/.local` — no administrator password needed.

for the amd packages, use the same commands on the file whose name carries
the `-rocm` suffix.

### windows

run `Stethos_<version>_x64-setup.exe` (recommended) or `Stethos_<version>_x64_en-US.msi`. the installer creates a start-menu shortcut and an optional desktop shortcut.

if the machine has an nvidia card, use the `-cuda` installer instead (`Stethos_<version>_x64-setup-cuda.exe` or `Stethos_<version>_x64_en-US-cuda.msi`). it carries the cuda 12 runtime and runs the models on the gpu when the driver supports it, and on the cpu when it does not. install **one or the other**, not both.

### macos

open `Stethos_<version>_aarch64.dmg` (apple silicon), drag stethos into **applications**, then launch it from launchpad. the build is ad-hoc signed; on first launch use **system settings → privacy & security → open anyway** if gatekeeper asks. no intel build is shipped.

## gpu acceleration

stethos uses the gpu when the machine can provide it and falls back to the
cpu otherwise. the installer bundles the inference engine that matches its
build:

- **cpu + cuda + rocm build** (linux x64): ships the cuda 12 runtime,
  cublas, cudnn libraries, and ROCm runtime libraries (hip, miopen,
  rocm-smi, roctracer) next to the cpu provider. `/health` reports
  `"device": "cuda"` when an nvidia gpu and a driver that supports cuda 12.9
  are there, `"device": "rocm"` when an amd gpu supported by ROCm 6.1 is
  there, and `"device": "cpu"` otherwise. the linux packages are ~2.5 GiB.
- **cpu + cuda build** (windows x64): ships the cuda 12 runtime, cublas and
  the cudnn libraries next to the cpu provider, so `/health` reports
  `"device": "cuda"` when an nvidia gpu and a driver that supports it are
  there. the windows package is ~2.0 GiB.
- **cpu build** (windows, macos arm64): ~190–340 MiB. it runs on the cpu
  and reports the providers it selected.

the gpu path of the windows cuda build has not been run on windows hardware
in this release. the build carries every library the provider links (the
release gate reads the frozen sidecar and refuses a cuda build that lost
one), and the cpu fallback is the path that every windows machine takes
today. `/health` reports `"device"` so a machine says which one it is on.

the sidecar asks the driver whether a gpu is really there before it asks
onnx runtime for a gpu provider, so the device it reports is the device
that runs the models. a machine with no gpu gets `"device": "cpu"`, not a
claim about a gpu it does not have.

to check what an installed build picked, open the app and look at the status bar (bottom right: `gpu name · memory` or `cpu`), or run:

```bash
curl -s http://127.0.0.1:8765/health
```

## rebuilding

from a clean checkout:

```bash
npm ci
node scripts/build-installers.mjs                  # cpu build, host platform
node scripts/build-installers.mjs --no-sidecar     # shell-only, fast
node scripts/build-installers.mjs --gpu            # cpu + cuda + rocm build (linux only, local only)
PYTHON=/path/to/cuda/python node scripts/build-installers.mjs --cuda   # cpu + cuda build (local only)
PYTHON=/path/to/rocm/python node scripts/build-installers.mjs --rocm   # cpu + rocm build (local only)
```

the script builds the web bundle, runs pyinstaller for the sidecar (unless it is already in `python/dist/`), runs `tauri build` for the host platform, and copies every artifact plus `SHA256SUMS.txt` into `release/<platform>/`.

### why the binaries are not committed to git

github rejects tracked files over 100 mb and the gpu installers are ~2 gb, so installer binaries are excluded from the repository (see `.gitignore`). the full set is produced by `.github/workflows/build-installers.yml` and attached to the github **releases** page. github rejects a release asset of 2 GiB or more; larger files are split into parts by the publish job, with `REASSEMBLE.md` next to them. the local `release/` folders on a build machine still contain the real files.

## platform notes

- **linux runtime**: `libwebkit2gtk-4.1`, `libgtk-3-0` (declared as deb dependencies; the rpm packages use the equivalent names).
- **macos**: apple silicon (arm64) only. no intel build is shipped.
- **windows**: windows 10/11 x64. the nsis installer installs per-user, so it does not need an administrator account.
- **gpu builds**: the combined CUDA+ROCm build is linux x64 only. the windows cuda build is windows x64 only. macos builds run on the cpu only.
