# linux installers — rocm build

these packages bundle the **ROCm 6.1** inference engine, so the app runs
the models on an amd gpu through the ROCm execution provider of onnx
runtime (`"device": "rocm"` on `/health`). they are about 2.0 GiB each,
because the ROCm runtime libraries are inside the package.

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64-rocm.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64-rocm.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64-rocm.AppImage` | any distro, no root |

the filenames match the cpu build in `release/linux/` with a `-rocm`
suffix. install **one or the other**, not both. if in doubt, the cpu build
is ~260–340 MiB and runs on any machine; use the rocm build only when you
have a supported amd gpu.

## requirements

- an amd gpu supported by ROCm 6.1.
- the amdgpu kernel driver. the app falls back to cpu when the gpu or the
  provider is missing, so it still launches.

## what gets installed

every package installs `/usr/bin/stethos`, the ROCm inference engine next to it, the icon set under `/usr/share/icons/hicolor/`, and `/usr/share/applications/Stethos.desktop`, so stethos appears in the desktop application menu with its logo.

## verify

```bash
sha256sum -c SHA256SUMS-linux-rocm.txt
```

check the device the installed build picked:

```bash
curl -s http://127.0.0.1:8765/health
```

`"device": "rocm"` and a non-null `gpu_name` mean the gpu path is active.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more. if the file you
downloaded ends in `.part00`, `.part01`, …, join the parts in order and
check the whole file:

```bash
cat Stethos_0.2.0_amd64-rocm.deb.part* > Stethos_0.2.0_amd64-rocm.deb
sha256sum -c SHA256SUMS-linux-rocm.txt
```

the release also carries `REASSEMBLE.md` with the same instructions.

## uninstall

```bash
sudo apt remove stethos        # deb
sudo dnf remove stethos        # rpm
```

for the appimage, run `./install-linux.sh --uninstall`.
