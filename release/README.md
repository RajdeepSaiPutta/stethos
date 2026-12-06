# stethos installers

ready-to-run installers for **linux**, **windows** and **macos**. each one is a normal desktop install: double-click it, follow the wizard, and stethos appears in the app drawer / start menu / applications folder. no terminal, no python, no separate model download — the inference engine and model weights are inside the package.

## download

- **github releases (all platforms and both GPU variants):**
  <https://github.com/RajdeepSaiPutta/stethos/releases>

the binaries are also in the folders below on a machine that built them.

```
release/
├── linux/            cpu + cuda  .deb  .rpm  .AppImage  (+ install-linux.sh, README)
├── cuda/rocm/        cpu + rocm  .deb  .rpm  .AppImage  (README)
├── cuda/windows/     cpu + cuda  .exe (nsis)  .msi  (README)
├── windows/          cpu  .exe (nsis)  .msi
└── macos/            cpu  .dmg
```

every platform folder gets a checksum file next to the installers. the file
is named after the platform and the variant — `SHA256SUMS-linux.txt`,
`SHA256SUMS-linux-rocm.txt`, `SHA256SUMS-windows.txt`,
`SHA256SUMS-windows-cuda.txt`, `SHA256SUMS-macos.txt`. verify with:

```bash
sha256sum -c SHA256SUMS-linux.txt        # linux
shasum -a 256 -c SHA256SUMS-macos.txt    # macos
certutil -hashfile <file> SHA256         # windows, against SHA256SUMS-windows.txt
certutil -hashfile <file> SHA256         # windows cuda, against SHA256SUMS-windows-cuda.txt
```

## which build?

| build | platforms | size | notes |
| --- | --- | --- | --- |
| **cpu + cuda** | linux x64 | ~2.1 GiB | one executable with the cpu runtime and the nvidia cuda runtime in it. runs the models on an nvidia gpu when the machine has one and on the cpu when it does not. requires a driver that supports **cuda 12.9** (575.51.03 or newer) for the gpu path. |
| **cpu + rocm** | linux x64 | ~2.0 GiB | one executable with the cpu runtime and the amd rocm runtime in it. runs the models on an amd gpu when the machine has one and on the cpu when it does not. requires an amd gpu supported by **ROCm 6.1** and the amdgpu kernel driver for the gpu path. |
| **cpu + cuda** | windows x64 | ~1.5 GiB | one executable with the cpu runtime and the nvidia cuda runtime in it. runs the models on an nvidia gpu when the machine has a driver that supports cuda 12 (527.41 or newer), and on the cpu when it does not. |
| **cpu** | windows, macos arm64 | ~190–340 MiB | runs everywhere. the sidecar reports the provider it selected on `/health`. |

every linux package installs the same program: `/usr/bin/stethos` and
`/usr/bin/stethos-sidecar`. the gpu is used when the machine has one, and
the cpu runs the models when it does not, so a single install covers both
cases.

the linux packages of the two builds have different names — the nvidia one
is `Stethos_0.4.0_amd64.deb` and the amd one
`Stethos_0.4.0_amd64-rocm.deb` — so they can sit in the same download
folder without overwriting each other. install **one or the other**, not
both.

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
one-line installer joins the parts itself and verifies the result.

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

- **cpu + cuda build** (linux x64 and windows x64): ships the cuda 12 runtime,
  cublas and the cudnn libraries next to the cpu provider, so `/health`
  reports `"device": "cuda"` when an nvidia gpu and a driver that supports it
  are there. the linux packages are ~2.1 GiB; the windows one is ~1.5 GiB.
- **cpu + rocm build** (linux x64): ships the ROCm runtime libraries (hip,
  miopen, rocm-smi, roctracer) next to the cpu provider, so onnx runtime
  can register its `ROCMExecutionProvider`. these packages are ~2.0 GiB.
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
- **gpu builds are linux only**: cuda and ROCm are shipped for linux x64. the windows and macos builds run on the cpu, and no claim is made about a gpu there.
