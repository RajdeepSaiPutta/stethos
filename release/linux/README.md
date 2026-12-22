# linux installers — cpu + nvidia cuda + amd rocm

these packages carry the **cpu runtime, the nvidia cuda 12 runtime, and the amd rocm 6.1 runtime in one executable**. the same installer runs the models on an nvidia gpu when the machine has one, on an amd gpu when the machine has one, and on the cpu when it has neither. the sidecar asks the driver whether a gpu is really there before it asks onnx runtime for the matching provider, so the status bar never names a device the machine does not have.

## one-command install

copy-paste this one command: it detects your distro (deb, rpm, or the appimage for everything else, arch included), downloads the matching package from the latest release — joining the numbered parts and verifying the sha-256 — installs it, and puts the stethos test data (`test-data/` of the repository) in `~/Downloads/stethos-test-data/`:

```bash
curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
```

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64.AppImage` | any distro, no root |

the packages are about **2.5 GiB** each, because the cuda 12 runtime, cudnn libraries, and rocm runtime libraries (hip, miopen, rocm-smi, roctracer) are inside them. that is the price of the gpu being there on a machine that has one, regardless of vendor.

## requirements

nothing, for the cpu. the packages run on any x86-64 linux.

for the nvidia gpu path: an nvidia gpu supported by cuda 12.9 (geforce rtx 20-series or newer works) and a driver that supports cuda 12.9 — **575.51.03 or newer**. check with `nvidia-smi`. when the driver or the gpu is missing, the app runs on the cpu and says so.

for the amd gpu path: an amd gpu supported by rocm 6.1 and the `amdgpu` kernel driver. when the gpu or the provider is missing, the app runs on the cpu and says so.

## what gets installed

every package installs `/usr/bin/stethos` and `/usr/bin/stethos-sidecar`, the icon set under `/usr/share/icons/hicolor/`, and `/usr/share/applications/Stethos.desktop`, so stethos appears in the desktop application menu with its logo.

## appimage (no root)

```bash
chmod +x install-linux.sh
./install-linux.sh Stethos_*.AppImage
```

this copies the appimage to `~/.local/bin/stethos.AppImage`, writes a desktop entry to `~/.local/share/applications/Stethos.desktop`, installs the hicolor icons from the appimage's bundled resources, and refreshes the desktop database. remove it again with `./install-linux.sh --uninstall`.

## verifying

```bash
sha256sum -c SHA256SUMS-linux.txt
```

on the build machine the file is called `SHA256SUMS.txt`; the release renames it so the linux variants do not collide.

check the device the installed build picked:

```bash
curl -s http://127.0.0.1:8765/health
```

`"device": "cuda"` and a non-null `gpu_name` mean the nvidia gpu path is active.
`"device": "rocm"` and a non-null `gpu_name` mean the amd gpu path is active.
`"device": "cpu"` means the machine has no gpu the driver can use.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more, and these installers are larger than that, so they are attached as numbered parts. if the file you downloaded ends in `.part00`, `.part01`, …, join the parts in order and check the whole file against `SHA256SUMS-linux.txt`:

```bash
cat Stethos_0.4.0_amd64.deb.part* > Stethos_0.4.0_amd64.deb
sha256sum -c SHA256SUMS-linux.txt
```

the release also carries `REASSEMBLE.md` with the same instructions. the one-command installer joins the parts itself and verifies the result.

## uninstall

```bash
sudo apt remove stethos        # deb
sudo dnf remove stethos        # rpm
```

for the appimage, run `./install-linux.sh --uninstall`.
