# linux installers — cuda build

these packages bundle the **cuda 12.9** inference engine, so the app runs
the models on an nvidia gpu (`"device": "cuda"` on `/health`). they are
about 2.1 GiB each, because the cuda runtime and cudnn libraries are
inside the package.

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64-cuda.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64-cuda.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64-cuda.AppImage` | any distro, no root |

the filenames match the cpu build in `release/linux/` with a `-cuda`
suffix. install **one or the other**, not both. if in doubt, the cpu build
is ~260–340 MiB and runs on any machine; use the cuda build only when you
have a supported nvidia gpu.

## requirements

- an nvidia gpu supported by cuda 12.9 (geforce rtx 20-series or newer works).
- a driver that supports cuda 12.9 — **575.51.03 or newer**. check with
  `nvidia-smi`; the app falls back to cpu when the driver or gpu is
  missing, so it still launches.

## what gets installed

every package installs `/usr/bin/stethos`, the cuda inference engine next to it, the icon set under `/usr/share/icons/hicolor/`, and `/usr/share/applications/Stethos.desktop`, so stethos appears in the desktop application menu with its logo.

## verify

```bash
sha256sum -c SHA256SUMS-linux-cuda.txt
```

check the device the installed build picked:

```bash
curl -s http://127.0.0.1:8765/health
```

`"device": "cuda"` and a non-null `gpu_name` mean the gpu path is active.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more. each cuda
installer is attached as numbered parts. download every part, join them in
order, then verify the whole file:

```bash
cat Stethos_0.2.0_amd64-cuda.deb.part* > Stethos_0.2.0_amd64-cuda.deb
sha256sum -c SHA256SUMS-linux-cuda.txt
```

the release also carries `REASSEMBLE.md` with the same instructions.

## uninstall

```bash
sudo apt remove stethos        # deb
sudo dnf remove stethos        # rpm
```

for the appimage, run `./install-linux.sh --uninstall`.
