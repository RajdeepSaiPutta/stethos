# macos installers — cpu

## one-command install

copy-paste this one command: it checks for apple silicon, downloads the `.dmg` from the latest release, verifies the sha-256, copies stethos into `/Applications` (clearing the quarantine flag the ad-hoc signature would otherwise trip), and puts the stethos test data in `~/Downloads/stethos-test-data/`:

```bash
curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
```

| file | notes |
| --- | --- |
| `Stethos_<version>_aarch64.dmg` | apple silicon (m1/m2/m3/m4) |

open the `.dmg`, drag **stethos** into **applications**, and launch it from launchpad or spotlight. the bundle registers itself with launch services, so it shows up in applications immediately.

the dmg is ad-hoc signed. if gatekeeper blocks the first launch, open **system settings → privacy & security** and choose **open anyway** once.

this is the **cpu** build. it runs the inference engine on the cpu; no metal, mps or other gpu build is shipped, and there is no intel build. the app reports the provider it selected in the status bar and on `http://127.0.0.1:8765/health`.

verify the download before installing:

```bash
shasum -a 256 -c SHA256SUMS-macos.txt
```
