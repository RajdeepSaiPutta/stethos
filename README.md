# Stethos

A local, offline pulmonology workstation. Tauri desktop app (Rust) with a
bundled Python sidecar for inference. Every model runs on the machine it is
installed on — no account, no API key, no network call at inference time.

> **Not a medical device.** Stethos is a research and teaching tool. The
> models that carry a clinical validation state their measured performance in
> [`MODEL_CARDS.md`](MODEL_CARDS.md); the ones that do not say so plainly.

## What is inside

### The five clinical workstations (trained in-house on public data)

| workstation | what it does | data | validated |
|---|---|---|---|
| **CT quantification** | lung volume, LAV %, ground-glass %, mean HU from a whole CT | TotalSegmentator v2.0.1 (1228 CTs) | yes — volume-level validation against the expert masks |
| **CT emphysema** | emphysema pattern (normal / centrilobular / panlobular / paraseptal) and severity | Computed Tomography Emphysema Database, Copenhagen | yes — val macro-F1 0.764 |
| **Sleep staging** | AASM five-stage staging from a PSG epoch or a whole night | Sleep-EDF Expanded (Sleep Cassette), PhysioNet | yes — val macro-F1 0.792, κ 0.842 |
| **Inhaler adherence** | doses detected vs doses taken, inhalation technique, peak flow | DPI-Watch (Zenodo 15221786) + Taylor et al. (Zenodo 5016951) | yes — test-subject macro-F1 1.00 |
| **Survival prognosis** | risk score and 1/2/5-year survival for non-small-cell lung cancer | TCIA NSCLC-Radiomics (Lung1), 422 patients | yes — cross-validated C-index 0.592 ± 0.042 |

### The three original modalities (shipped, synthetic training data)

| modality | what it does | validated |
|---|---|---|
| **Breath sounds** | 12-class lung-sound classifier | **no** — trained on synthetic sounds |
| **Chest X-ray** | 14-pathology DenseNet121 + MobileNetV3 U-Net segmenter (lungs, heart, trachea) | **no** — trained on synthetic radiographs |
| **Spirometry** | obstruction pattern and GOLD stage | **no** — trained on synthetic flow-volume curves |
| **Fusion** | cross-attention fusion of breath + X-ray + spirometry into one risk level | **no** — trained on synthetic combinations |

The five clinical workstations are the models with a real cohort behind them.
The four legacy models exercise the pipeline; their cards say so.

### Conducting a spirometry test in the app

The spirometry workstation does not only read a report somebody typed in —
it **conducts the test**:

- a spirometer that is plugged into the machine is read over the serial
  port (the protocol is in [`docs/SPIROMETRY_DEVICES.md`](docs/SPIROMETRY_DEVICES.md));
- a flow file that was recorded earlier can be played back, and there is a
  synthetic test signal — **three** forced expirations, so the repeatability
  rule of the standard can actually be tried out — so the whole workflow can
  be exercised without any hardware;
- every forced expiration is found and **graded the way the ATS/ERS 2019
  standard says** (A–F, with the back-extrapolated volume), the artefacts
  in the signal are reported, and the repeatability of the session is
  checked (three maneuvers of grade A or B, the two best FVCs and FEV₁
  within 150 mL, the two best ratios within 0.05);
- the technician accepts or rejects each effort, and the best accepted
  effort is the one that is reported.

While the effort runs, the patient watches a **balloon** fill with the air
they have expired, and the litres are printed next to it. It is filled from
the measured volume and from nothing else — nothing animates on its own —
because a balloon that filled when nobody was blowing would teach the
patient the wrong thing.

The panel shows the **measured** values ("measured at the spirometer") and
the estimate of the model ("the model's estimate (not measured)") in two
separate blocks, so the two can never be mistaken for one another. Every
value carries its unit (FVC in litres, the flows in litres per second) and
FEV₁/FVC is shown as the **percentage** the ATS/ERS standard reports it as.
The model's estimate is only shown for the parameters that were actually
measured — it estimates eleven of them, and the ones nobody measured are
not estimates of anything the patient has.

The **numbers are measured**; the obstruction pattern and the GOLD stage
come from a model that was trained on synthetic traces and is **not
clinically validated** — the app says so on the screen and in the
exported record. The exported report follows the same rule: the PDF, the
DICOM SR and the FHIR bundle carry the measured values, and the FHIR
Observations never carry the estimate of the model.

### Sleep staging, and what the panel does not show

A sleep study is read as a **hypnogram** — the stage of every 30 s epoch of
the night, drawn as blocks — and the sleep panel draws one, from the stages
the model predicted, with no smoothing and no gap filling: a smoothed
hypnogram is not the answer of the model any more. The summary (sleep time,
efficiency, the minutes in each stage) is computed from the same sequence,
so the picture and the numbers cannot disagree.

The panel does **not** show an apnoea–hypopnoea index. The model stages the
epochs of the recording, and the respiratory events are not part of the
input: an AHI has to come from annotated events, and the corpus this model
was trained on carries none. The panel says that in the place where the
number would stand, instead of printing a number nobody measured.

### The record of the patient

Patients, examinations, measurements and the reports live in a **SQLite**
database in the data directory of the platform, owned by the user alone
(`0600`, directory `0700`). Every write leaves a row in the audit trail, a
partial update never erases a field that was not sent, and deleting a
patient cascades to their studies and still leaves the audit row.

- The **Timeline** draws the measured FEV₁, FVC and FEV₁/FVC over time. Only
  what a device measured is on a line; an estimate of a model stays in the
  table, labelled. The line is the record of the patient, **not a forecast**.
- A **care plan** is text the clinician writes — the app does not propose
  one, because a model that proposed a treatment would be making a clinical
  decision. It is kept with the record and exported as a FHIR `CarePlan`
  exactly as it was written. A patient without a plan gets a bundle without
  a `CarePlan`, and a withdrawn plan stays in the record but does not go
  into the export.

### The 3D viewer

- **quad MPR**: axial / sagittal / coronal / 3D volume
- **volume rendering**: 72 additive slices, window/level presets (lung, mediastinum, bone, soft tissue)
- **lung meshes**: built from the segmentation mask (distance transform → bulge heightfield → alpha-mapped surface)
- **render modes**: surface, wireframe, points, volume, **lungs** (anatomical lobes)
- **measurements**: distance (mm), angle (°), ROI
- **colormaps**: radiograph, bone, thermal, hot-iron, mammography, inverted

## Install

### Linux

```bash
curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
```

or download the package for your distribution from
[GitHub Releases](https://github.com/RajdeepSaiPutta/stethos/releases).

### Windows and macOS

Download the installer from
[GitHub Releases](https://github.com/RajdeepSaiPutta/stethos/releases):

| platform | packages | GPU |
|---|---|---|
| Linux x64 | `.deb`, `.rpm`, `.AppImage` | CPU, CUDA and ROCm variants |
| Windows x64 | `.msi`, `-setup.exe` (NSIS) | CPU |
| macOS arm64 | `.app`, `.dmg` | CPU (Apple Silicon) |

Windows CUDA and Windows ROCm are **not** built: there is no CUDA toolkit on
the Windows runners, and AMD publishes no ROCm wheels for Windows. The
Windows build runs on the CPU, which is what the sidecar falls back to
anyway.

## Quickstart

1. **Install** the package and start Stethos.
2. **Create a patient** in the sidebar — the id, age and sex are used by the
   survival model and by the report.
3. **Drop a study** on the panel of its modality, or press *analyze* and
   pick a file. Accepted formats are listed on each panel.
4. **Read the result.** Every panel states what the number means and what it
   does not mean. The CT quantitative panel, for example, says that LAV % is
   the volume fraction of the lung below −950 HU.
5. **Export** the report as a clinical PDF, a **FHIR bundle**, a **DICOM
   Structured Report** or raw JSON from the *Report* view. The report
   contains every modality of the session, not only the first three.

Nothing is uploaded. The session lives in the local profile; the models are
files inside the installer.

## Command line — unattended runs

`stethos-batch` runs one modality over a folder of studies without the GUI:

```bash
python scripts/stethos_batch.py \
    --input-dir  /data/studies \
    --output-dir runs/batch/ct_quant \
    --modality   ct_quant \
    --format     both          # json | fhir | both
```

It writes one JSON per study, a `summary.csv` with the headline numbers, a
`summary.json` with the run summary, and — with `--format fhir` — a FHIR
bundle per study.

```bash
# the survival model needs the clinical information
python scripts/stethos_batch.py \
    --input-dir /data/ct --output-dir runs/batch/prognosis \
    --modality prognostication \
    --options '{"age": 68, "gender": "male", "stage": "III"}'

# the inhaler model needs the microphone gain of the device
python scripts/stethos_batch.py \
    --input-dir /data/inhaler --output-dir runs/batch/adherence \
    --modality adherence --options '{"calibration": 1.0}'
```

Useful flags: `--limit N`, `--pattern '*.nii.gz'`, `--device cpu|cuda`,
`--patient-id PAT-001`.

## Verifying the install

The claim of this project is that Stethos is local. The repository carries
the test that proves it:

```bash
# runs the whole flow with every outbound socket blocked
python scripts/e2e_offline_test.py
```

It starts the sidecar, creates a patient, runs every modality on a real
input, exports the FHIR bundle and the PDF / DICOM SR / JSON reports — and
fails if anything in the stack tries to open a connection to the outside
world. The result is printed, one line per check.

## Developing the interface

```bash
npm run dev           # the interface on http://localhost:1420
npm run test:frontend # the unit tests of the pure formatters
```

`http://localhost:1420/dev/gallery.html` renders every clinical panel with
a fixture result. It is a development page — it is not part of the shipped
bundle — and it is the fastest way to look at the layout, the empty states
and the accessibility tree of a panel without a sidecar or a patient.

The dev server talks to the sidecar over its **own local HTTP API**
(`http://127.0.0.1:8765`), so start it yourself and the browser preview
runs the real inferences:

```bash
cd python && python3 -m uvicorn api.main:app --host 127.0.0.1 --port 8765
```

Nothing leaves the machine: the address is always the loopback. In the
packaged app the sidecar is started by the shell itself and reached through
it — the front end asks which of the two it is in before every call.

## Build from source

```bash
git clone https://github.com/RajdeepSaiPutta/stethos
cd stethos

# prerequisites: rust, node 22, python 3.12

# the CPU sidecar
cd python && pip install -r requirements-sidecar-base.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
pyinstaller --clean -y sidecar.spec
cp dist/stethos-sidecar ../src-tauri/binaries/

# the app
npm ci && npm run build
cd src-tauri && cargo build --release
# or: cargo tauri build --bundles deb,appimage,rpm
```

The GPU sidecars use `requirements-sidecar-cuda.txt` and
`requirements-sidecar-rocm.txt` instead. ONNX Runtime loads the CUDA and
ROCm providers lazily, so the sidecar keeps the GPU below 10 GB even with
every model installed.

### Training a model in-house

```bash
# prepare the corpus (the scripts download the public data themselves)
python scripts/prepare_ct_quant.py --negative-patches-per-volume 3

# train — checkpoints every epoch, resumes from latest.pt after a kill -9
bash scripts/train_continuous.sh ct_quant

# export to ONNX and check the parity with PyTorch
cd python && python3 -m plugins.ct_quant.export
```

Every run writes an atomic checkpoint per epoch, a CSV and a JSONL log and a
TensorBoard trace. `scripts/verify_resume.sh <model>` proves that a
`kill -9` in the middle of a run loses nothing.

## Troubleshooting

See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) — it covers the
VRAM budget, CUDA and ROCm detection, a sidecar that will not start and the
"model not registered" cases.

## Project structure

```
├── src/                       # tauri frontend (react + typescript + three.js)
│   ├── components/
│   │   ├── ModalityPanel.tsx     # the drop zone and the result of one modality
│   │   ├── ClinicalResults.tsx   # the five clinical workstations
│   │   ├── ClinicalOptions.tsx   # the clinical input forms
│   │   └── Xray3DViewer.tsx      # 3d mpr + volume + lung meshes
├── src-tauri/                 # rust backend + tauri config
├── python/                    # fastapi sidecar
│   ├── api/main.py            # /health, /inference, /fusion, /models, /export
│   ├── plugins/               # one package per modality
│   │   ├── base/              # checkpointing, trainer, memmap dataset, ONNX export
│   │   ├── ct_quant/  ct_emphysema/  sleep_staging/
│   │   └── adherence/  prognostication/
│   └── models/                # the shipped weights + metadata sidecars
├── scripts/                   # data acquisition, corpus builders, training, batch CLI
├── test-data/                 # sample inputs
├── MODEL_CARDS.md             # generated from the shipped weights
├── IMPLEMENTATION_PLAN.md     # the plan and its progress
└── install.sh                 # universal one-line installer
```

## Citation

```
@software{stethos,
  author = {Rajdeep Sai Putta},
  title = {stethos: local multimodal respiratory ml workstation},
  year = {2026},
  url = {https://github.com/RajdeepSaiPutta/stethos}
}
```

The datasets and the papers behind every model are cited in its card in
[`MODEL_CARDS.md`](MODEL_CARDS.md).
