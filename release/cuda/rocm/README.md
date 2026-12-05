# linux installers — cpu + amd rocm

these packages carry the **cpu runtime and the amd rocm runtime in one
executable**. the same installer runs the models on an amd gpu when the
machine has one, and on the cpu when it does not. the sidecar asks the
kernel driver whether a gpu is really there before it asks onnx runtime
for the rocm provider, so the status bar never names a device the machine
does not have.

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64-rocm.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64-rocm.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64-rocm.AppImage` | any distro, no root |

the packages are about **2.0 GiB** each, because the ROCm 6.1 runtime
libraries (hip, miopen, rocm-smi, roctracer) are inside them.

the nvidia packages live in [`../linux/`](../linux/). they carry the cpu
runtime and the cuda 12.9 runtime in one executable the same way, and they
use the plain filenames without a suffix. install one set or the other,
not both.

## requirements

nothing, for the cpu. the packages run on any x86-64 linux.

for the gpu path: an amd gpu supported by ROCm 6.1 and the `amdgpu` kernel
driver. when the gpu or the provider is missing, the app runs on the cpu
and says so.

## what gets installed

every package installs `/usr/bin/stethos` and `/usr/bin/stethos-sidecar`,
the icon set under `/usr/share/icons/hicolor/`, and
`/usr/share/applications/Stethos.desktop`, so stethos appears in the
desktop application menu with its logo.

## verifying

```bash
sha256sum -c SHA256SUMS-linux-rocm.txt
```

check the device the installed build picked:

```bash
curl -s http://127.0.0.1:8765/health
```

`"device": "rocm"` and a non-null `gpu_name` mean the gpu path is active.
`"device": "cpu"` means the machine has no gpu the driver can use.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more. if the file you
downloaded ends in `.part00`, `.part01`, …, join the parts in order and
check the whole file:

```bash
cat Stethos_0.3.0_amd64-rocm.deb.part* > Stethos_0.3.0_amd64-rocm.deb
sha256sum -c SHA256SUMS-linux-rocm.txt
```

the release also carries `REASSEMBLE.md` with the same instructions.

## uninstall

```bash
sudo apt remove stethos        # deb
sudo dnf remove stethos        # rpm
```

for the appimage, run `./install-linux.sh --uninstall`.
