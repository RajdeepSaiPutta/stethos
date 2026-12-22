# windows installers — cpu + nvidia cuda

## one-command install

copy-paste this one command in powershell: it detects the nvidia card and driver, downloads this `-cuda` build from the latest release (the cpu build when no supported card is found), verifies the sha-256, installs silently, and puts the stethos test data in `%USERPROFILE%\Downloads\stethos-test-data\`:

```powershell
irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex
```

| file | notes |
| --- | --- |
| `Stethos_<version>_x64-setup-cuda.exe` | nsis installer, per-user, recommended |
| `Stethos_<version>_x64_en-US-cuda.msi` | msi for managed / group-policy installs |

this is the build that carries the nvidia cuda runtime in the sidecar. the sidecar asks the driver (`nvcuda.dll`) whether a card is there, and asks onnx runtime for the cuda execution provider only when it is. on a machine with an nvidia card that a driver supporting cuda 12 (527.41 or newer) can drive, the models run on the gpu and `http://127.0.0.1:8765/health` reports `"device": "cuda"`. on a machine without a card, and on a machine whose driver is older than cuda 12, the same installer runs the models on the cpu and the health answer says so.

what this build carries: onnx runtime 1.23 with the cuda 12 execution provider, the cuda 12 runtime, cufft, curand, nvrtc, cublas and cudnn 9, from the `nvidia-*-cu12` wheels. the driver stays the one of the machine: this build does not install a display driver, and a machine without an nvidia driver runs on the cpu.

the gpu path of this build has not been run on windows hardware in this release. the build carries the libraries the provider links (the release gate reads the frozen sidecar and refuses a cuda build that lost one of them), and the cpu fallback is the path that every windows machine takes today. report what `"device"` says on your machine if it is not `"cuda"`.

verify the download before installing:

```powershell
Get-FileHash .\Stethos_<version>_x64-setup-cuda.exe -Algorithm SHA256
```

compare the hash with the line for the file in `SHA256SUMS-windows-cuda.txt`.
