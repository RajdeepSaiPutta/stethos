# windows installers — cpu

## one-command install

copy-paste this one command in powershell: it detects the gpu, downloads the matching installer from the latest release (the `-cuda` build on a machine with a supported nvidia card, this cpu build otherwise), verifies the sha-256, installs silently, and puts the stethos test data in `%USERPROFILE%\Downloads\stethos-test-data\`:

```powershell
irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex
```

| file | notes |
| --- | --- |
| `Stethos_<version>_x64-setup.exe` | nsis installer, per-user, recommended |
| `Stethos_<version>_x64_en-US.msi` | msi for managed / group-policy installs |

double-click the installer and follow the wizard. it creates a start-menu entry (with the stethos logo) and an optional desktop shortcut, so the app is always launchable without a terminal.

this is the cpu build: the inference runs on the processor. if this machine has an nvidia card, the **cpu + nvidia cuda** build (`-cuda` in the file name) runs the same models on the gpu.

the installer bundles the python inference engine and the model weights.

verify the download before installing:

```powershell
Get-FileHash .\Stethos_<version>_x64-setup.exe -Algorithm SHA256
```

compare the hash with the line for the file in `SHA256SUMS-windows.txt`.
