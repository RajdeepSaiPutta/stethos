# linux installers — cpu

| file | best for |
| --- | --- |
| `Stethos_<version>_amd64.deb` | debian, ubuntu, mint, pop!_os, zorin |
| `Stethos-<version>-1.x86_64.rpm` | fedora, rhel, opensuse |
| `Stethos_<version>_amd64.AppImage` | any distro, no root |

these are the **cpu** packages (~260–340 MiB). the cuda packages for nvidia gpus (~2.1 GiB) live in [`../cuda/linux/`](../cuda/linux/) and the rocm packages for amd gpus (~2.0 GiB) live in [`../cuda/rocm/`](../cuda/rocm/); they use the same filenames with a `-cuda` or `-rocm` suffix, so install one set or the other. check the recorded device in the app's status bar, or run `curl -s http://127.0.0.1:8765/health`.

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
renames it so the five variants do not collide.

## assets larger than 2 GiB

github does not accept a release asset of 2 GiB or more. the cuda
installers are larger, so they are attached as numbered parts. if the file
you downloaded ends in `.part00`, `.part01`, …, join the parts in order and
check the whole file against `SHA256SUMS-linux-cuda.txt`:

```bash
cat Stethos_0.2.0_amd64-cuda.deb.part* > Stethos_0.2.0_amd64-cuda.deb
sha256sum -c SHA256SUMS-linux-cuda.txt
```

the release also carries `REASSEMBLE.md` with the same instructions.
