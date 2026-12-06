# linux installers — cpu + nvidia cuda

these packages carry the **cpu runtime and the nvidia cuda runtime in one
executable**. the same installer runs the models on an nvidia gpu when the
machine has one, and on the cpu when it does not. the sidecar asks the
driver whether a gpu is really there before it asks onnx runtime for the
cuda provider, so the status bar never names a device the machine does not
have.

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64.AppImage` | any distro, no root |

the packages are about **2.1 GiB** each, because the cuda 12.9 runtime and
the cudnn libraries are inside them. that is the price of the gpu being
there on a machine that has one.

the amd packages for rocm gpus (~2.0 GiB) live in
[`../cuda/rocm/`](../cuda/rocm/). they carry the cpu runtime and the rocm
runtime in one executable the same way, and they use the same filenames
with a `-rocm` suffix. install one set or the other, not both.

## requirements

nothing, for the cpu. the packages run on any x86-64 linux.

for the gpu path: an nvidia gpu supported by cuda 12.9 (geforce rtx
20-series or newer works) and a driver that supports cuda 12.9 —
**575.51.03 or newer**. check with `nvidia-smi`. when the driver or the
gpu is missing, the app runs on the cpu and says so.

## what gets installed

every package installs `/usr/bin/stethos` and `/usr/bin/stethos-sidecar`,
the icon set under `/usr/share/icons/hicolor/`, and
`/usr/share/applications/Stethos.desktop`, so stethos appears in the
desktop application menu with its logo.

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

on the build machine the file is called `SHA256SUMS.txt`; the release
renames it so the linux variants do not collide.

check the device the installed build picked:

```bash
curl -s http://127.0.0.1:8765/health
```

`"device": "cuda"` and a non-null `gpu_name` mean the gpu path is active.
`"device": "cpu"` means the machine has no gpu the driver can use.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more, and these
installers are larger than that, so they are attached as numbered parts.
if the file you downloaded ends in `.part00`, `.part01`, …, join the parts
in order and check the whole file against `SHA256SUMS-linux.txt`:

```bash
cat Stethos_0.4.0_amd64.deb.part* > Stethos_0.4.0_amd64.deb
sha256sum -c SHA256SUMS-linux.txt
```

the release also carries `REASSEMBLE.md` with the same instructions. the
one-line installer joins the parts itself and verifies the result.
