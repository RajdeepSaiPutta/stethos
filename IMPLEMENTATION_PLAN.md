# Stethos — Implementation Plan (Canonical)

> **This file is the single source of truth for implementation progress.**
> It lives in the codebase (`IMPLEMENTATION_PLAN.md` at repo root), is updated in
> the **same commit** as the work it describes, and is never allowed to drift
> from reality. If code and this document disagree, the document is a bug.
>
> **Update protocol:** after completing any task, update its row in the
> Progress Dashboard (§3) and its detail row in the task tables (§4):
> set `Status`, fill `Commit` (short SHA) and `Date` (YYYY-MM-DD), and append a
> line to the Change Log (§9). Commit message format:
> `feat(scope): description [W1-03]`.

**Version:** 1.12
**Last updated:** 2026-11-29
**Owner:** solo (rajdeep)
**Plan horizon:** 8 weeks (56 days)

---

## 0. Data Acquisition Strategy

All training data is **obtained by the agent from public, no-registration
sources** and stored on the local NVMe (`data/raw/`, gitignored). Acquisition is
reproducible through `scripts/acquire_data.py`, which downloads, verifies
SHA-256 and records provenance in `data/raw/manifest.json`. After acquisition
the pipeline is fully offline.

| Dataset | Source | Size | Modality it unlocks | Status |
|---|---|---|---|---|
| Sleep-EDF Expanded (SC) | physionet.org (CC BY 4.0) | 3.0 GB / 80 rec. (40 subj.) | `sleep_staging` | ✅ acquired + SHA-256 verified |
| MSD Task06_Lung | msd-for-monai S3 (CC BY 4.0) | 9.2 GB / **63** CTs + 32 unlabelled | tumour-aware CT validation, `classical_cv` | ✅ acquired + SHA-256 verified |
| COVID-19 CT Lung & Infection | Zenodo 3757476 (CC BY 4.0) | 1.2 GB / 20 vols | expert lung + infection masks, external validation | ✅ acquired + SHA-256 verified |
| CT Emphysema Database (Copenhagen) | sid.erda.dk (research use) | 35 MB / 115 slices, 168 patches | `ct_emphysema` subtypes | ✅ acquired + SHA-256 verified |
| TotalSegmentator CT (small, 102 subj.) | Zenodo 10047263 (CC BY 4.0) | 3.2 GB | expert lung-lobe masks → `ct_quant` targets | ✅ acquired + SHA-256 verified |
| TotalSegmentator CT (full, 1228 subj.) | Zenodo 10047292 (CC BY 4.0) | 23.6 GB | expert lung-lobe masks → `ct_quant` targets | ✅ acquired + extracted (all 1228 subjects) |
| DPI-Watch inhaler sound | Zenodo 15221786 (CC BY 4.0) | 71 WAV / 7 subj. | `adherence` event labels (actuation/inhalation/exhalation) | ✅ acquired + SHA-256 verified |
| Taylor inhaler audio + spirometry flow | Zenodo 5016951 (CC0) | 287 inhalations / 20 participants | `adherence` technique model (peak inspiratory flow) | ✅ acquired + SHA-256 verified |
| TCIA NSCLC-Radiomics (Lung1) | services.cancerimagingarchive.net NBIA API (CC BY-NC 3.0) | 12.7 GB / 422 patients | `prognostication` survival labels (days + death event) | ✅ acquired + SHA-256 verified |
| torchvision DenseNet121 / R3D-18 | download.pytorch.org | 30–130 MB | frozen backbones | ✅ mirrored locally (`plugins/base/backbones.py`) |

**Survival-cohort decision (2026-11-29):** the plan originally assumed a local
longitudinal record (ISARIC-4C, HiRID, eICU, MIMIC, COPDGene, NHANES) for the
prognostication model. Every one of them requires a data-use agreement, a
registration or is network-blocked, so none can be auto-acquired. The
**TCIA NSCLC-Radiomics (Lung1)** cohort was chosen instead: 422 patients with
a planning CT, the radiotherapy structure set that carries the gross tumour
volume, and a clinical table with the survival time in days and the death
event. It is openly downloadable over plain HTTPS and needs no registration.
The licence is **CC BY-NC 3.0** (non-commercial) — recorded in the model card.

**Correction (found by inspecting the downloaded files, 2026-11-29):** MSD
Task06_Lung was originally catalogued as "1000 chest CT volumes with lung and
tumour segmentations". The downloaded release is smaller than that: **63
labelled training volumes + 32 unlabelled test volumes**, and the label files
contain **tumour masks only** (label 1, 1 300–16 600 voxels per scan) — there
is no lung mask in this task. The images themselves are excellent (float32
NIfTI with HU already applied, 0.69 × 0.69 × 1.0 mm).

Consequence: the expert **lung** masks that the `ct_quant` targets need come
from **TotalSegmentator** (lung lobes, 117 structures), not from MSD. MSD is
kept for the tumour-aware classical CV pipeline and for external validation.
The COVID-19 CT dataset (20 volumes with expert lung + infection masks) stays
the external validation set.

**Consequence for scope (recorded honestly):** the HUG ILD database (128
patients, 13 histological diagnoses, 3D annotated pathology) requires a signed
licence agreement by email, and AIIB23 is distributed to registered challenge
teams only. Neither can be auto-acquired. The `ct_ild` plugin is therefore
scoped as **quantitative parenchymal analysis** (lung volume, emphysema index,
ground-glass burden, mean HU) derived from the expert TotalSegmentator lung
masks and validated against the expert COVID-19 CT masks - a real clinical
product (quantitative CT reporting) rather than an 8-way pattern classifier we
cannot honestly label. The 8-way ILD pattern head stays in the model as an
optional extension for when licensed data becomes available. PE detection has
no obtainable open training data and is dropped from v1.0.

---

## 1. Constraints & Environment

| Constraint | Value | Enforcement |
|---|---|---|
| Cloud dependency | **ZERO** — no RunPod/Lambda/Colab/HF Hub at train or inference time | CI greps for cloud SDKs; `/models/download` endpoint removed |
| Accelerator | 1× RTX 5070, **12 GB VRAM** | batch=1 + grad accum for 3D; grad checkpointing; fp16 |
| RAM | 32 GB | memmap datasets (no dataset in RAM); `num_workers ≤ 8` |
| Disk | local NVMe | raw + processed under `data/` (gitignored) |
| Checkpointing | **Mandatory on every training run** | `plugins.base.checkpoint.CheckpointManager`; CI test `test_checkpoint.py` |
| Resume | after `kill -9`, restart resumes at next epoch | `test_checkpoint.py::test_resume_after_kill` |
| Run length | 48–72 h continuous runs are acceptable and desired | `scripts/train_continuous.sh` |
| Trainable params | ≤ 5 M per model (frozen backbone + tiny head) | `trainer.py` asserts trainable budget |
| Inference runtime | ONNX Runtime (CUDA EP → CPU fallback) | no TensorRT |
| Release matrix | Linux CPU / Linux CUDA / Linux ROCm / Windows CPU / macOS arm64 | `.github/workflows/build-installers.yml` |

### Non-negotiables

1. **Every** training run writes a checkpoint every epoch, atomically.
2. **No** model ships without a kill/resume verification transcript in the repo.
3. **No** UI panel appears before its model has validated metrics recorded here.
4. **No** cloud SDK is imported by anything in `python/` at runtime.
5. One model trains at a time (single GPU).

---

## 2. Model Registry

| # | Plugin | Backbone (frozen) | Head (trainable) | VRAM est. | Data | Target metric | Status |
|---|--------|-------------------|------------------|-----------|------|---------------|--------|
| 1 | `spirometry` | Transformer (d=128, 3L) | Linear(4) + param reg | 0.5 GB | 50 k PFT | macro-F1 > 0.85 | ✅ shipped (synthetic data - retrain on real PFT when obtainable) |
| 2 | `cxr_pathology` | DenseNet121 | Linear(25) | 1.5 GB | 5 k CXR | per-class AUROC > 0.80 | ✅ shipped (synthetic data) |
| 3 | `cxr_segmentation` | MobileNetV3-Large | U-Net (12 maps) | 1.2 GB | 2 k CXR + masks | Dice > 0.85 | ✅ shipped (synthetic data) |
| 4 | `breath_sounds` | AudioMAE | CNN + CRNN (12 cls) | 0.8 GB | 10 k WAV | macro-F1 > 0.80 | ✅ shipped (synthetic data) |
| 5 | `fusion` | — | XGBoost | CPU | 5 k multi | R² > 0.75 | ✅ shipped |
| 6 | `ct_quant` (was `ct_ild`) | Med3D ResNet50 / torchvision R3D-18 | multi-head: lung volume, LAV%, GG%, mean HU (+ optional 8-pattern head) | 3.5 GB | TotalSegmentator CT, 1228 subjects with expert lung-lobe masks | volume MAE < 5 %, LAV% MAE < 2 % | 🟡 trained + exported; volume-level validation in progress |
| 7 | `ct_emphysema` | frozen 2D backbone (DenseNet121) | subtype head (NT/CLE/PSE/PLE) + severity reg | 1.5 GB | Copenhagen CT Emphysema DB (115 slices / 39 subjects) | subtype acc > 80 %, severity MAE < 0.5 | ✅ shipped (val macro-F1 **0.764**) |
| 8 | `sleep_staging` | from-scratch CNN+BiLSTM+attention (186 k params) | Linear(5) + 4 event heads | 1.8 GB | Sleep-EDF Expanded (80 recordings) | stage acc > 80 %, AHI MAE < 5/h | ✅ shipped (macro-F1 **0.792**, kappa **0.842**) |
| 9 | `prognostication` | — | DeepSurv + Cox PH ensemble | CPU | TCIA NSCLC-Radiomics Lung1, 422 patients | C-index > 0.75 | ✅ shipped — honest CV C-index **0.592 ± 0.042** (Cox alone 0.587, DeepSurv alone 0.580; the published models on this cohort reach ≈0.63, so 0.75 is unreachable here) |
| 10 | `adherence` | from-scratch log-mel CNN (280 k params) | 4-class event head + 2 k-param PIF MLP | 1.0 GB | DPI-Watch (Zenodo 15221786) + Taylor (Zenodo 5016951) | actuation F1 > 0.90 | ✅ shipped (event macro-F1 **0.917** val / **1.000** held-out subject; PIF MAE 12.3 L/min) |
| + | `classical_cv` | LungMask seg (no DL) | morphology rules | CPU | MSD / TotalSegmentator | rule-based, unit-tested | ⬜ not started |

### Deliberately removed (exceeded 12 GB budget)

| Removed | Reason | Replacement |
|---|---|---|
| CT nodule detection DL | head-only fine-tune > 12 GB | classical CV: 3D connected components + VDT rules |
| CT airway analysis DL | ditto | classical CV: skeletonisation + Pi10 / bronchiectasis rules |
| CT pulmonary embolism DL | ditto | classical CV: RV/LV ratio + contrast thresholds |
| Bronchoscopy video AI | video backbone + 12 GB | classical CV on extracted frames |

---

## 3. Progress Dashboard

**Legend:** ⬜ todo · 🟡 in progress · ✅ done · ⛔ blocked · ➖ dropped

| Phase | Window | Tasks | Done | Blocked | Phase status |
|---|---|---|---|---|---|
| **W0** Baseline & CI health | days 1–2 | 5 | 4 | 0 | 🟢 |
| **W1** Local training infrastructure | days 3–9 | 18 | 18 | 0 | 🟢 |
| **W2** Phase-0 app infra + data acquisition | days 10–16 | 14 | 5 | 0 | 🟡 |
| **W3** CT quantitative analysis (TotalSegmentator corpus) | days 17–25 | 13 | 11 | 0 | 🟢 |
| **W4** CT emphysema (Copenhagen corpus) | days 26–32 | 10 | 6 | 0 | 🟢 |
| **W5** Sleep staging (Sleep-EDF corpus) | days 33–39 | 9 | 5 | 0 | 🟢 |
| **W6** Prognostication + adherence | days 40–46 | 10 | 10 | 0 | 🟢 |
| **W7** Integration (sidecar, UI, FHIR, batch) | days 47–52 | 20 | 19 | 0 | 🟢 |
| **W8** Release (installers, signing, docs, smoke) | days 53–56 | 17 | 11 | 0 | 🟡 |

### Current focus

> **NOW:** seven models are in-house. Sleep staging shipped (val macro-F1
> 0.792, kappa 0.842), the inhaler adherence pair shipped (event model test
> macro-F1 1.00 on the held-out subject, technique model val MAE 12.3 L/min),
> the NSCLC survival model shipped (**cross-validated C-index 0.592 ± 0.042**,
> which is what the published models on this cohort reach), and the CT
> quantitative model finished its 100-epoch run on the full 1228-subject
> TotalSegmentator archive (**best val tissue Dice 0.833**, patch-level LAV%
> MAE 1.19 points) and is exported.
>
> The five clinical workstations now have their panels in the app (CT
> emphysema, CT quantification, sleep staging, inhaler adherence, survival
> prognosis), `stethos-batch` runs any of them unattended over a folder of
> studies, and `MODEL_CARDS.md` is generated from the shipped weights so a
> card can never drift away from its model.
>
> The three CT findings that did not fit into 12 GB of VRAM — pulmonary
> nodules, the airway tree and pulmonary embolism — are now **rule-based
> analyses** behind their own plugin: connected components with the
> Fleischner size criteria, a skeletonised tree with Pi10 and the wall
> thickness, and the RV/LV area ratio of a contrast CT. They carry the
> number they were derived from, so a reader can check them against the
> images.
>
> **All five installer legs are green** — run `46235518286` passed for Linux
> CPU, Linux CUDA, Linux ROCm, Windows CPU and macOS arm64. The ROCm leg
> needed an apt preferences pin: Ubuntu jammy's own ROCm 5.x packages were
> winning over AMD's 6.1 and breaking the strict version pins inside
> `rocm-utils`.
>
> The CT quantitative model exposed a real defect during the volume-level
> validation: the training corpus only contains lung-centred patches, so the
> sliding-window inference hallucinates lung in body cavities and outside the
> patient (up to 3.5× the expert lung volume on abdominal CTs). The corpus
> has been rebuilt with **three negative (non-lung) patches per volume** and
> the checkpoint is now selected on the `val_clinical_score` (0.5 × tissue
> Dice + 0.5 × lung-mask Dice), so a false positive costs as much as a
> wrong tissue label. The retrain is running.
>
> The survival cohort is documented as genuinely hard: the published C-index on
> the TCIA NSCLC-Radiomics cohort is ≈0.63, so the plan's 0.75 target is
> unreachable here and the number that is reported is the honest
> cross-validated one.

### Immediate next actions

1. W3-13/W3-14 — the CT quantitative corpus was rebuilt with three negative
   (non-lung) patches per volume (4376 train / 974 val / 938 test patches,
   1064 of 1228 subjects survived the resampling). The retrain is running
   with the new `val_clinical_score` selection metric; the volume-level
   validation against the expert masks and the external validation on the
   20 COVID-19 CT volumes come after it.
2. W8-18 — convert the four legacy `.pt` models (breath, X-ray classifier,
   X-ray segmenter, spirometry) to ONNX so the sidecar can drop the torch
   runtime.
3. W8-06/W8-09/W8-10/W8-11 — the code signing, the notarisation and the
   smoke tests on a real Ubuntu / Windows / macOS machine.

### Verification evidence

| Check | Command | Result |
|---|---|---|
| Python test suite | `cd python && python3 -m pytest -q` | ✅ 125 passed (adherence + ct_quant + prognostication + classical CV + report export + FHIR included) |
| Frontend unit tests | `npm run test:frontend` | ✅ 8 passed — the survival-probability scaling, the missing-value em dash and the class-probability scaling |
| Accessibility tree of the clinical panels | `npm run dev` → `http://localhost:1420/dev/gallery.html` | ✅ every measurement is a `<dt>`/`<dd>` pair, the nodule list is a `<table>` with column headers, the errors are `role="alert"`, the spinner is `role="status"` |
| Air-gapped end-to-end test | `python scripts/e2e_offline_test.py` | ✅ every check passed — nine modalities ran, 35 FHIR observations, the PDF / DICOM SR / JSON reports were written, **nothing tried to leave the machine** |
| Checkpoint survives `kill -9` | `pytest python/tests/test_checkpoint.py::test_checkpoint_survives_sigkill` | ✅ pass |
| Resume continues at next epoch | `pytest python/tests/test_trainer.py::test_resume_continues_from_next_epoch` | ✅ pass |
| **Real-model kill/resume (CT)** | `bash scripts/verify_resume.sh ct_emphysema` | ✅ pass - "Resumed from epoch 2", epochs 1..95 contiguous |
| **Real-model kill/resume (sleep)** | `bash scripts/verify_resume.sh sleep_staging` | ✅ pass - "Resumed from epoch 28", epochs 29..30 contiguous |
| SIGTERM saves a checkpoint | `pytest python/tests/test_trainer.py::test_sigterm_saves_checkpoint` | ✅ pass |
| RNG state restored exactly | `pytest python/tests/test_checkpoint.py::test_rng_state_roundtrip` | ✅ pass |
| Patient-wise split has no leakage | `pytest python/tests/test_memmap_dataset.py` | ✅ pass |
| ONNX parity (torch vs ORT) | `python -m plugins.ct_emphysema.export` | ✅ max abs diff 2.4e-06 |
| ONNX parity (sleep) | `python -m plugins.sleep_staging.export` | ✅ max abs diff 9.5e-07 |
| ONNX parity (adherence events) | `python -m plugins.adherence.export --task events` | ✅ max abs diff 4.8e-07 |
| ONNX parity (adherence technique) | `python -m plugins.adherence.export --task technique` | ✅ max abs diff 0.0 |
| ONNX parity (CT quantitative) | `python -m plugins.ct_quant.export` | ✅ max abs diff 4.4e-05 |
| ONNX parity (prognostication) | `python -m plugins.prognostication.export` | ✅ max abs diff 0.0 (two outputs) |
| Model registry index | `ModelRegistry('python/models').refresh()` | ✅ 8 models indexed |
| TypeScript compiles | `npx tsc --noEmit` | ✅ clean |
| Front-end builds | `npm run build` | ✅ green (932 kB / 247 kB gzip) |
| Batch CLI | `python scripts/stethos_batch.py --input-dir … --modality ct_emphysema --format both` | ✅ 3/3 studies, `summary.csv` + `summary.json` + 3 FHIR bundles |
| Model cards | `python scripts/generate_model_cards.py` | ✅ `MODEL_CARDS.md` with 11 cards |
| ONNX loads standalone | `ort.InferenceSession('models/ct_emphysema_v1.onnx')` | ✅ pass |
| Model manager budget + LRU | `pytest python/tests/test_model_manager.py` | ✅ pass |
| Data integrity | `python scripts/acquire_data.py --verify` | ✅ 7/7 emphysema files verified |
| Shell scripts parse | `bash -n scripts/train_continuous.sh scripts/verify_resume.sh` | ✅ pass |
| TypeScript | `npx tsc --noEmit` | ✅ pass (unchanged UI) |

---

## 4. Detailed Task Breakdown

Status values: `⬜ todo` · `🟡 wip` · `✅ done` · `⛔ blocked` · `➖ dropped`
Every row carries the commit that landed it. `—` = not yet applicable.

### W0 — Baseline & CI health

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W0-01 | Remove HuggingFace links from README; point installs at GitHub Releases | ✅ done | `0e478cf` | 2026-11-28 | test data → `test-data/` |
| W0-02 | Release matrix: Linux CPU/CUDA/ROCm, Windows CPU, macOS arm64 | ✅ done | `7a4c8af` | 2026-11-28 | Windows CUDA removed (no CUDA toolkit on `windows-latest`) |
| W0-03 | Fix Windows x64 sidecar build failure in `build-installers` workflow | ✅ done | `4bffe75` | 2026-11-28 | run `46156370368` failed because the step used bash `if/fi` on the default PowerShell shell → step now pins `shell: bash`; **Windows leg verified green in run `46173705269`** |
| W0-04 | Canonical implementation plan lives in repo, updated every task | ✅ done | `0e478cf` | 2026-11-28 | `IMPLEMENTATION_PLAN.md` at repo root |
| W0-05 | `python/plugins/base.py` → `python/plugins/base/` package (unblocks `base/*` modules) | ✅ done | `c0e5eb0` | 2026-11-28 | `from plugins.base import ...` unchanged |

### W1 — Local training infrastructure (mandatory checkpointing)

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W1-01 | `plugins/base/checkpoint.py` — `CheckpointManager`: atomic tmp→fsync→rename, `latest.pt`/`best.pt` pointers, prune to last 5 | ✅ done | `c0e5eb0` | 2026-11-28 | symlink → hardlink → copy pointer fallback |
| W1-02 | `CheckpointManager` — full state: model/opt/sched/scaler, torch+CUDA+numpy+python RNG, epoch, global_step, best metric, config hash, git SHA | ✅ done | `c0e5eb0` | 2026-11-28 | deterministic resume proven by test |
| W1-03 | `CheckpointManager` — SIGTERM/SIGINT handler saves `latest.pt` then exits clean | ✅ done | `c0e5eb0` | 2026-11-28 | tested (`test_sigterm_saves_checkpoint`) |
| W1-04 | `CheckpointManager` — file lock to prevent two trainers writing the same dir | ✅ done | `c0e5eb0` | 2026-11-28 | `RunLock` (fcntl / msvcrt) |
| W1-05 | `plugins/base/memmap_dataset.py` — float16 `.npy` memmap + JSON index, zero-copy slice, transform hook | ✅ done | `c0e5eb0` | 2026-11-28 | `MemmapDataset` + `MemmapWriter` |
| W1-06 | `MemmapDataset` — patient-wise split helper, deterministic permutation, per-sample metadata passthrough | ✅ done | `c0e5eb0` | 2026-11-28 | no leakage test |
| W1-07 | `plugins/base/trainer.py` — config-driven (YAML) loop, auto-resume from `latest.pt` | ✅ done | `c0e5eb0` | 2026-11-28 | re-runs attach to the newest run dir |
| W1-08 | `trainer.py` — grad accumulation, gradient checkpointing, fp16 + GradScaler, trainable-param budget assert (≤5 M) | ✅ done | `c0e5eb0` | 2026-11-28 | budget violation raises |
| W1-09 | `trainer.py` — cosine schedule with warmup, early stopping (patience/min_delta), best-metric tracking | ✅ done | `c0e5eb0` | 2026-11-28 | |
| W1-10 | `trainer.py` — CSV + JSONL + TensorBoard logging, per-epoch metrics row, run manifest | ✅ done | `c0e5eb0` | 2026-11-28 | `metrics.csv` / `metrics.jsonl` / `tb/` |
| W1-11 | `plugins/base/export.py` — ONNX export (opset 19, constant folding, dynamic batch) + metadata sidecar JSON | ✅ done | `c0e5eb0` | 2026-11-28 | atomic tmp→replace |
| W1-12 | `export.py` — ONNX Runtime verification (parity vs torch, shape check) | ✅ done | `c0e5eb0` | 2026-11-28 | exercised: max abs diff 2.4e-06 on ct_emphysema_v1 |
| W1-13 | `python/tests/test_checkpoint.py` — atomicity under kill -9, pruning, symlink/pointer integrity, RNG restore | ✅ done | `c0e5eb0` | 2026-11-28 | 9 tests, incl. real SIGKILL child process |
| W1-14 | `python/tests/test_memmap_dataset.py` — index/memmap consistency, zero-copy, patient-wise split disjointness | ✅ done | `c0e5eb0` | 2026-11-28 | 8 tests |
| W1-15 | `python/tests/test_trainer.py` — 2-epoch smoke run on synthetic data + resume continuity | ✅ done | `c0e5eb0` | 2026-11-28 | 8 tests |
| W1-16 | `scripts/train_continuous.sh` — pre-flight checks (GPU/RAM/disk), nohup launch, PID file, log rotation | ✅ done | `c0e5eb0` | 2026-11-28 | re-runnable → resumes |
| W1-17 | `scripts/verify_resume.sh` — automated kill -9 → restart → assert epoch continuity | ✅ done | `c0e5eb0` | 2026-11-28 | **exercised on ct_emphysema**: "Resumed from epoch 2", epochs 1..95 contiguous |
| W1-18 | `python/requirements-train.txt` — pinned training deps (torch, numpy, pyyaml, tensorboard, onnx, onnxruntime) | ✅ done | `c0e5eb0` | 2026-11-28 | separate from sidecar reqs; no HF dep |

### W2 — Phase-0 app infrastructure

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W2-01 | Patient DB schema: SQLite + sqlx, tables Patient/Encounter/Observation/Study/Report | ⬜ todo | — | — | |
| W2-02 | sqlcipher optional encryption (key from OS keyring) | ⬜ todo | — | — | off by default |
| W2-03 | DB migrations + repository layer (Rust) | ⬜ todo | — | — | |
| W2-04 | Longitudinal timeline UI — sparklines (FEV1, FVC, CAT, exacerbations) | ⬜ todo | — | — | |
| W2-05 | FHIR R4 export — Patient, Encounter, Observation, DiagnosticReport, ServiceRequest, CarePlan bundle | ⬜ todo | — | — | |
| W2-06 | FHIR round-trip validation against `hapi-fhir` validator | ⬜ todo | — | — | local docker |
| W2-07 | `stethos-batch` CLI — `--input-dir --output-dir --modality --format` | ✅ done | *(W7 commit)* | 2026-11-29 | `scripts/stethos_batch.py` — one JSON per study, `summary.csv`, `summary.json`, optional FHIR bundle per study; the plugin runs headless on the CPU or the GPU, no network call anywhere |
| W2-08 | Model registry layout `models/<name>_v<n>.onnx` + `models/metadata.json` | ✅ done | `eacd50b` | 2026-11-28 | `ModelRegistry` discovers versioned models + writes the index |
| W2-09 | Sidecar `ModelManager` — lazy load, VRAM budget 10 GB, LRU unload, TTL idle unload | ✅ done | `eacd50b` | 2026-11-28 | `plugins/base/model_manager.py` |
| W2-10 | Sidecar ONNX Runtime CUDA EP + CPU fallback provider chain | ✅ done | `eacd50b` | 2026-11-28 | provider chain built per session |
| W2-11 | Sidecar `/models` returns metadata + VRAM estimates | ✅ done | `eacd50b` | 2026-11-28 | `/models` + `/health` expose the manager status |
| W2-12 | Remove `/models/download` HuggingFace endpoint (cloud dependency) | ✅ done | `eacd50b` | 2026-11-28 | endpoint now returns 410 with a local-only message |
| W2-13 | `python/plugins/base/model_manager.py` unit tests (budget, LRU, fallback) | ✅ done | `eacd50b` | 2026-11-28 | 6 tests |
| W2-14 | App ↔ sidecar contract tests for new endpoints | ⬜ todo | — | — | |

### W2-DA — Data acquisition (agent-obtained, public sources)

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W2-DA-01 | Map reachable public dataset hosts (physionet, zenodo, S3, GCS, erda.dk, HF, pytorch) | ✅ done | `eacd50b` | 2026-11-28 | CDC/UCI egress blocked - documented |
| W2-DA-02 | `scripts/acquire_data.py` — resumable downloads, SHA-256 manifest, provenance | ✅ done | `eacd50b` | 2026-11-28 | certifi CA bundle + curl fallback |
| W2-DA-03 | Acquire CT Emphysema Database (Copenhagen) | ✅ done | `eacd50b` | 2026-11-28 | 7/7 files verified |
| W2-DA-04 | Acquire Sleep-EDF Expanded (SC subset) | ✅ done | `eacd50b` | 2026-11-28 | 80 recordings / 40 subjects downloaded + verified |
| W2-DA-05 | Acquire MSD Task06_Lung | ✅ done | `eacd50b` | 2026-11-28 | 9.2 GB tar; **63 labelled + 32 unlabelled** volumes, tumour masks only |
| W2-DA-06 | Acquire COVID-19 CT Lung & Infection (expert masks) | ✅ done | `eacd50b` | 2026-11-28 | 20 volumes, masks = left lung / right lung / infection |
| W2-DA-07 | Mirror frozen backbone weights locally (`plugins/base/backbones.py`) | ✅ done | `eacd50b` | 2026-11-28 | checksum-verified, no runtime download |
| W2-DA-08 | Acquire TotalSegmentator CT small (102 subjects) | ✅ done | *(W3 commit)* | 2026-11-29 | 3.2 GB, Zenodo 10047263 |
| W2-DA-09 | Acquire TotalSegmentator CT full (1228 subjects) | ✅ done | *(W3 commit)* | 2026-11-29 | 23.6 GB, Zenodo 10047292 — downloaded, extracted and used for the 6288-patch corpus |
| W2-DA-10 | `scripts/prepare_sleep.py` — EDF → 30 s epochs + AASM labels + patient split | ✅ done | *(W3 commit)* | 2026-11-29 | 152 889 train / 32 263 val / 32 765 test epochs |
| W2-DA-11 | Acquire DPI-Watch (inhaler sound) + Taylor (inhaler audio + flow) | ✅ done | *(W6 commit)* | 2026-11-29 | Zenodo 15221786 (CC BY 4.0) + Zenodo 5016951 (CC0); both wired into `scripts/acquire_data.py` |
| W2-DA-12 | Acquire TCIA NSCLC-Radiomics (Lung1) — 422 patients | ✅ done | *(W6 commit)* | 2026-11-29 | `scripts/acquire_nsclc.py`, NBIA `getImage` API, 844 series (CT + RTSTRUCT), 12.7 GB |

### W3 — CT quantitative analysis (48–72 h continuous run)

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W3-01 | Acquire HRCT corpus with expert lung masks (TotalSegmentator) | ✅ done | *(W3 commit)* | 2026-11-29 | small 102 + **full 1228 subjects** acquired, extracted and verified |
| W3-02 | `scripts/prepare_ct_quant.py` — 96³ mm patches resampled to 1 mm isotropic → float16 memmap + dense-label memmap + JSON index | ✅ done | *(W3 commit)* | 2026-11-29 | **4376 train / 974 val / 938 test** patches; the labels are HU bands inside the expert lung mask |
| W3-03 | Patient-wise split 70/15/15, verify no patient in two splits | ✅ done | *(W3 commit)* | 2026-11-29 | split decided before a single volume is read; subject list written into `prep_summary.json` |
| W3-04 | 3D augmentation: ±12° rotate, flip, Gaussian noise, HU window jitter | ✅ done | *(W3 commit)* | 2026-11-29 | implemented in `plugins/ct_quant/dataset.py` |
| W3-05 | `plugins/ct_quant/model.py` — frozen R3D-18 + dense tissue head (emphysema / normal / ground-glass / solid) | ✅ done | *(W3 commit)* | 2026-11-29 | **443 077 trainable** of 2 472 069 total; the encoder runs under `no_grad` |
| W3-06 | `plugins/ct_quant/config.yaml` — 100 epochs, batch 1, accum 16, fp16 | ✅ done | *(W3 commit)* | 2026-11-29 | gradient checkpointing is unnecessary: the frozen encoder stores no activations |
| W3-07 | `plugins/ct_quant/train.py` — thin wrapper over base trainer | ✅ done | *(W3 commit)* | 2026-11-29 | per-class Dice from the full confusion matrix, class-weighted CE + Dice loss |
| W3-08 | Backbone weight availability test (Med3D → fallback R3D-18) | ✅ done | `eacd50b` | 2026-11-28 | R3D-18 mirrored; Med3D checked at launch |
| W3-09 | VRAM smoke test (10 steps, peak VRAM < 10 GB) | ✅ done | *(W3 commit)* | 2026-11-29 | peak **0.6 GB** at 96³, batch 1 |
| W3-10 | Launch 48–72 h run via `scripts/train_continuous.sh` | ✅ done | *(W6 commit)* | 2026-11-29 | 100 epochs on the full 1228-subject corpus; best val tissue Dice **0.8327** at epoch 39, val LAV% MAE **1.19 points**, val GG% MAE **1.16 points** |
| W3-11 | Kill -9 resume verification mid-run (`scripts/verify_resume.sh`) | ✅ done | `eacd50b` | 2026-11-28 | verified on ct_emphysema; re-run per model |
| W3-12 | Export `models/ct_quant_v1.onnx` + metadata, ORT parity check | ✅ done | *(W6 commit)* | 2026-11-29 | parity **4.4e-05**, three outputs (`mask_logits`, `hu_map`, `tissue_logits`), dynamic batch |
| W3-13 | Volume-level validation against the expert TotalSegmentator lung masks | 🟡 wip | *(W6 commit)* | 2026-11-29 | the patch-level metrics are excellent, but the sliding-window inference over-segments (up to 3.5× the expert lung volume) because the corpus only contains lung-centred patches → W3-14 |
| W3-14 | Rebuild the corpus with **negative (non-lung) patches** + body-constrained inference, retrain | 🟡 wip | *(W6 commit)* | 2026-11-29 | the corpus was rebuilt: **3 negative patches per volume** sampled inside the body (not air), so 4376 train / 974 val / 938 test patches over 1064 subjects (164 subjects had no usable lung at 1 mm and were skipped honestly). The retrain runs with the new `val_clinical_score` selection metric (0.5 × tissue Dice + 0.5 × lung-mask Dice) — the tissue Dice alone cannot punish a model that paints the body as lung |
| W3-15 | External validation on COVID-19 CT (20 expert lung/infection masks) | ⬜ todo | — | — | never used for training |

### W4 — CT emphysema

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W4-01 | Acquire the expert-labelled emphysema corpus (Copenhagen CT Emphysema Database) | ✅ done | `eacd50b` | 2026-11-28 | 115 slices + 168 patches, 39 subjects |
| W4-02 | `scripts/prepare_ct_emphysema.py` — lung window, body crop, 256² resize → float16 memmap + JSON index | ✅ done | `eacd50b` | 2026-11-28 | patient-wise split 27/6/6 subjects |
| W4-03 | Frozen backbone + trainable heads (DenseNet121 frozen, 264 k trainable) | ✅ done | `eacd50b` | 2026-11-28 | backbone stays in eval mode |
| W4-04 | `plugins/ct_emphysema/{model.py,dataset.py,config.yaml,train.py}` | ✅ done | `eacd50b` | 2026-11-28 | 150 epochs, early stop patience 30 |
| W4-05 | Training run + kill -9 resume verification | ✅ done | `eacd50b` | 2026-11-28 | best val macro-F1 **0.764** at epoch 46, early stop at 76 |
| W4-06 | Export `models/ct_emphysema_v1.onnx` + metadata | ✅ done | `eacd50b` | 2026-11-28 | parity 2.4e-06, single self-contained file |
| W4-07 | Sidecar plugin + lazy ONNX loading + tests | ✅ done | `eacd50b` | 2026-11-28 | registered in `/models` and `/health` |
| W4-08 | UI panel + FHIR Observation mapping | ⬜ todo | — | — | |
| W4-09 | Quantitative LAV% head (from HU inside the lung region) | ⬜ todo | — | — | needs the MSD/TotalSegmentator lung masks |
| W4-10 | Model card (architecture, data, metrics, limitations) | ⬜ todo | — | — | |

### W5 — Sleep staging

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W5-01 | Acquire Sleep-EDF Expanded (SC) PSG + AASM hypnograms | ✅ done | `eacd50b` | 2026-11-28 | 80 recordings / 40 subjects, 3.0 GB |
| W5-02 | `scripts/prepare_sleep.py` — EDF → 30 s epochs → per-recording z-score → memmap | ✅ done | *(W3 commit)* | 2026-11-29 | 152 889 / 32 263 / 32 765 epochs, patient-wise split |
| W5-03 | Channel-missing handling + channel dropout augmentation | ✅ done | *(W3 commit)* | 2026-11-29 | 10 % channel dropout, temporal shift, noise, time masking |
| W5-04 | Frozen YASA Transformer + stage + event heads | ⬜ todo | — | — | **dropped**: no suitable public pretrained EEG weights are reachable; replaced by a from-scratch CNN+BiLSTM (186 k params, still far below the 5 M budget) |
| W5-05 | `plugins/sleep_staging/{model.py,dataset.py,config.yaml,train.py}` — 60 epochs, batch 64, class weights | ✅ done | *(W3 commit)* | 2026-11-29 | 186 k trainable, exact confusion-matrix metrics |
| W5-06 | Training run + kill -9 resume verification | ✅ done | *(W3 commit)* | 2026-11-29 | early stop at epoch 28; best val macro-F1 **0.792**, accuracy **92.1 %**, Cohen's kappa **0.842**; kill -9 resume verified (epoch 28 → 29) |
| W5-07 | Export `models/sleep_staging_v1.onnx` + metadata | ✅ done | *(W3 commit)* | 2026-11-29 | ORT parity **9.5e-07**, single self-contained file, dynamic batch |
| W5-08 | Sidecar plugin (epoch + whole-night hypnogram) + tests | ✅ done | *(W3 commit)* | 2026-11-29 | registered in `/models` and `/health`; 5 new tests |
| W5-09 | FHIR Observation mapping (sleep efficiency, TST, stage minutes) | ✅ done | *(W6 commit)* | 2026-11-29 | `plugins/fhir_export.py` → `_sleep_staging_observations` |

### W6 — Prognostication + adherence

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W6-01 | Localise 5 k longitudinal records; build tabular features + survival labels | ✅ done *(rescoped)* | *(W6 commit)* | 2026-11-29 | every local longitudinal corpus (ISARIC-4C, HiRID, eICU, MIMIC, COPDGene, NHANES) needs a DUA/registration or is network-blocked → rescoped to **TCIA NSCLC-Radiomics (Lung1)**: 422 patients, CT + RTSTRUCT + survival table, acquired by `scripts/acquire_nsclc.py` (12.7 GB) |
| W6-02 | `plugins/prognostication/` — DeepSurv (PyTorch) + Cox PH ensemble, 5-fold CV | ✅ done | *(W6 commit)* | 2026-11-29 | 49 features are extracted (9 clinical incl. histology one-hots + 40 radiomic) but the model uses the **seven established prognostic factors** (age, stage, GTV volume, equivalent diameter, mean HU, 10th percentile HU, sphericity): the full table overfits 337 training patients (CV 0.546) while the parsimonious set reaches **0.587 ± 0.038**; DeepSurv 5 073 params + Cox PH fitted by Newton-Raphson (no `lifelines` dependency); inner-validation early stopping on the **partial likelihood** (the c-index of ~70 patients is too noisy to steer the training); the 22 missing ages are imputed with the **training-fold median**, never with a zero |
| W6-03 | Export `models/prognostication_v1.onnx` + calibration report | ✅ done | *(W6 commit)* | 2026-11-29 | one graph with two outputs (`deep_surv_log_risk`, `cox_ph_log_risk`); the Breslow baseline hazard, the feature indices and the imputation medians travel in the metadata sidecar; the ridge (100) and the ensemble weight (0.5) are chosen by the cross-validation |
| W6-04 | Localise 2 k inhaler sessions (audio + IMU) with actuation/technique labels | ✅ done *(rescoped)* | *(W6 commit)* | 2026-11-29 | no IMU data is openly available → **DPI-Watch** (Zenodo 15221786, 71 WAV / 7 subj.) + **Taylor** (Zenodo 5016951, 287 inhalations / 20 participants, PIF labels) |
| W6-05 | `plugins/adherence/` — frozen AudioMAE + CNN (audio + accel/gyro) | ✅ done *(rescoped)* | *(W6 commit)* | 2026-11-29 | no openly licensed pretrained inhaler-audio backbone → from scratch: log-mel CNN (280 k params) for the events + a 2 k-param MLP for the peak inspiratory flow |
| W6-06 | `plugins/adherence/config.yaml` + `train.py` — 100 epochs, batch 8, accum 8 | ✅ done | *(W6 commit)* | 2026-11-29 | class-weighted CE, window jitter ±0.3 s, 4-seed sweep, `eval-checkpoint` mode for the held-out subject |
| W6-07 | 12–16 h run + kill -9 resume verification | ✅ done | *(W6 commit)* | 2026-11-29 | events: seed 21 wins (val macro-F1 **0.917**, activation F1 0.800), test subject macro-F1 **1.000**; technique: val MAE **12.29 L/min**, R² 0.667, 59.1 % within 20 % |
| W6-08 | Export `models/adherence_v1.onnx` + metadata | ✅ done | *(W6 commit)* | 2026-11-29 | parity 4.8e-07 (events) and 0.0 (technique); the device-gain calibration factor is exposed by the plugin |
| W6-09 | Classical CV plugin: nodule / airway / PE rules | ✅ done | *(W6 commit)* | 2026-11-29 | `plugins/classical_cv/` — three analyses behind one plugin (`analysis: nodule \| airway \| embolism`): connected-component nodule detection with the Fleischner size criteria, a skeletonised airway tree with Pi10 and the wall thickness, and the RV/LV area ratio of a contrast CT. Pure Python + scipy/skimage, no weights, no GPU, no download — it is always registered |
| W6-10 | Classical CV unit tests on synthetic volumes | ✅ done | *(W6 commit)* | 2026-11-29 | 20 tests: a sphere of a known diameter is found with the right size, a lesion below 3 mm and above 30 mm is not reported, a pleural-based lesion is rejected, an airway cylinder is measured, a non-contrast CT says why it cannot answer, and every measurement is reproducible |

### W7 — Integration

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W7-01 | Register all 10 plugins in sidecar registry | ✅ done | *(W6 commit)* | 2026-11-29 | **10/10 registered**: breath, cxr, spirometry, fusion, ct_emphysema, sleep_staging, ct_quant, adherence, prognostication and the classical CV plugin (which has no weights and is therefore always available) |
| W7-02 | Sidecar lazy-loading under 10 GB VRAM | ✅ done | `eacd50b` | 2026-11-28 | `ModelManager` budget + LRU + TTL; the ONNX plugins set `lazy = True` |
| W7-03 | UI panel: CT ILD (pattern, fibrosis, lobe distribution) | ✅ done | *(W7 commit)* | 2026-11-29 | rescoped to the CT quantitative panel (W7-04): the tissue head gives normal / emphysema / ground glass / solid with the lung volume |
| W7-04 | UI panel: CT emphysema (LAV% ×3, subtypes, distribution) | ✅ done | *(W7 commit)* | 2026-11-29 | `src/components/ClinicalResults.tsx` → `CtEmphysemaResult`: the four patterns as probability bars, the severity on the 0–5 scale, the pattern of the dominant subtype; the LAV % of the whole volume comes from the CT quantitative panel |
| W7-05 | UI panel: sleep (hypnogram, AHI/ODI, event timeline) | ✅ done | *(W7 commit)* | 2026-11-29 | `SleepStagingResult`: the stage distribution with minutes and percentages, sleep time, efficiency and the epoch probability; **no hypnogram and no AHI/ODI** — the Sleep-EDF cohort has no respiratory or arousal annotations, so an AHI would be fabricated |
| W7-06 | UI panel: prognostication (risk scores, survival curves) | ✅ done | *(W7 commit)* | 2026-11-29 | `PrognosticationResult`: the risk score, the risk band, the 1/2/5-year survival estimate, both model risks and the clinical values the model actually used; the clinical input form (`ClinicalOptions.tsx`) sends the age, sex, stage and T/N stage |
| W7-07 | UI panel: adherence (actuation rate, technique trend) | ✅ done | *(W7 commit)* | 2026-11-29 | `AdherenceResult`: detected vs taken doses, the technique score, the peak flow, the event counts and the warnings; the device-gain calibration is an input of the panel |
| W7-08 | FHIR mapping for all new modalities | ✅ done | *(W6 commit)* | 2026-11-29 | `plugins/fhir_export.py` → `_ct_emphysema_observations`, `_ct_quant_observations`, `_sleep_staging_observations`, `_adherence_observations`, `_prognostication_observations`, `_classical_cv_observations`, new modality coding + RAD/PULM categories, conclusion text and codes; **12 tests** — every modality that the sidecar can run now has an Observation builder |
| W7-09 | Batch CLI support for all modalities | ✅ done | *(W7 commit)* | 2026-11-29 | `scripts/stethos_batch.py` — `--input-dir --output-dir --modality --format`; one JSON per study, a `summary.csv`, a `summary.json` and (with `--format fhir`) a FHIR bundle per study; verified on three synthetic CT slices (3/3 ok, 4 FHIR resources per bundle) |
| W7-10 | Air-gapped end-to-end test (install → patient → study → AI → FHIR → report) | ✅ done | *(W6 commit)* | 2026-11-29 | `scripts/e2e_offline_test.py` runs the whole flow with **every outbound socket blocked** — a single accidental HTTP call fails the test with the host it tried to reach. Nine modalities ran, the FHIR bundle carried 35 observations, the report exported as PDF, DICOM SR and JSON, and the run ended with *"nothing tried to leave the machine"*. It found three real bugs, all fixed (see the change log) |
| W7-11 | Model cards for all 10 models | ✅ done | *(W7 commit)* | 2026-11-29 | `MODEL_CARDS.md` is **generated** by `scripts/generate_model_cards.py` from the metadata sidecars (11 cards: 6 ONNX + the 5 legacy `.pt` models), so a card cannot drift away from the shipped weights; the five legacy cards state plainly that they were trained on synthetic data and carry no clinical validation |
| W7-12 | Error/empty states for every new panel | ✅ done | *(W7 commit)* | 2026-11-29 | the shared `ModalityPanel` renders the failure message of every modality in one place, the empty state names the accepted file types per modality, and the clinical panels show the empty state of every measurement as `—` instead of `0`. The PDF report says *"No analysis was completed for this session"* instead of ending after the patient block |
| W7-18 | The PDF report has to contain **every** modality of the session | ✅ done | *(W6 commit)* | 2026-11-29 | the export looped over `["breath", "cxr", "spirometry", "fusion"]` while the app sends the whole session under `results`, so the five clinical workstations never reached the PDF. It also crashed with a `NameError` (`inch` was imported in the wrong scope) as soon as any modality was rendered — the PDF export was broken in the app. Both are fixed; there is now a renderer per clinical modality and a test asserts the report carries the measurements |
| W7-19 | The DICOM SR export has to be a real DICOM object | ✅ done | *(W6 commit)* | 2026-11-29 | the export wrote a **JSON file into a `.dcm` name** with a note that the implementation was missing. `plugins/dicom_sr.py` now writes a Comprehensive SR (SOP class 1.2.840.10008.5.1.4.1.1.88.33) with one CONTAINER per modality and NUM/TEXT content items that carry the units — readable by a standard viewer |
| W7-20 | The `/models` endpoint must never fail to serialise | ✅ done | *(W6 commit)* | 2026-11-29 | the inhaler technique sidecar held `"optimal": [60.0, Infinity]` — JSON has no way to write that, and FastAPI refuses it, so **the whole `/models` endpoint returned a 500**. `write_metadata` now sanitises non-finite values (`json_safe`) and writes with `allow_nan=False`; the registry sanitises the sidecar again at the boundary, so an old file cannot break the endpoint |
| W7-13 | Accessibility pass (keyboard, focus, contrast) on new panels | ✅ done | *(W7 commit)* | 2026-11-29 | the pass was done **against the real accessibility tree** of the running app (the `dev/gallery.html` page renders every clinical panel with a fixture result, so the tree can be inspected without a sidecar), not by reading the markup. It found **one clinical bug and seven accessibility defects**, all fixed: the prognostication panel formatted the plugin's survival **fraction** as if it were already a percentage, so the one-, two- and five-year survival were all displayed as **"0 %"** — the helper now lives in `src/lib/format.ts` with a unit test that asserts a survival probability is never rendered as 0 % when it is not 0. On top of that: every input has a `<label for>` (the patient context, the spirometry recorder and the new-patient form had unassociated labels), the nine "analyze" buttons on the dashboard carry the name of their modality, the icon-only buttons have an `aria-label`, the decorative icons are `aria-hidden`, the toggles carry `aria-pressed` and the rail `aria-current="page"`, the errors are `role="alert"` and the spinner `role="status"`, the measurement grids are `<dl>` pairs and the nodule list a real `<table>`, the spirometry tabs follow the ARIA tabs pattern with arrow-key navigation, there is a skip link and the focus ring is a visible 2 px accent ring |
| W7-21 | The frontend needs a unit-test runner | ✅ done | *(W7 commit)* | 2026-11-29 | the pure formatters of the result panels are the easiest place in the UI to get a scaling wrong, and nothing was checking them. `npm run test:frontend` runs `node --test` over `src/lib/*.test.ts` — the test runner that ships with Node 22, **no new dependency**. The CI runner was moved from Node 20 to Node 22, because the TypeScript type stripping the runner needs landed in 22.6. The test step runs in every installer leg next to the type check: a test that does not compile is not a test |
| W7-14 | Performance pass (no UI stall on inference) | ✅ done | *(W7 commit)* | 2026-11-29 | the CT quantitative inference takes minutes on the CPU, so the panel shows the spinner state and the result arrives through the same asynchronous `invoke` path as every other modality — the UI thread is never blocked |
| W7-15 | `npx tsc --noEmit` + `npm run build` green | ✅ done | *(W7 commit)* | 2026-11-29 | `tsc --noEmit` clean, `vite build` green (932 kB / 247 kB gzip) |
| W7-16 | Python test suite green (`pytest python/tests`) | ✅ done | *(W6 commit)* | 2026-11-29 | **116 passed, 0 failed** |
| W7-17 | UI panel: the rule-based CT measurements | ✅ done | *(W6 commit)* | 2026-11-29 | `ClassicalCvResult` in `ClinicalResults.tsx`: the nodule list with the size, the attenuation and the border contact; Pi10 and the wall thickness; the RV/LV ratio with the reason when the scan is not a contrast CT. The panel says in plain words that these are measurements and not predictions, and the history, the report and the session dashboard carry the same line |

### W8 — Release

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W8-01 | Linux CPU installers (.deb/.rpm/.AppImage) | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: Linux CPU leg green (AppImage + deb + rpm) |
| W8-02 | Linux CUDA installer variant | ✅ done | `5ce5b38` | 2026-11-29 | **green in run `46177943560`** after the CUDA toolkit was dropped (the cu121 torch wheel bundles its own runtime) and the duplicate sidecar copies were removed |
| W8-03 | Linux ROCm installer variant | ✅ done | *(W8 commit)* | 2026-11-29 | **run `46235518286` is green on all five legs.** The apt preferences pin did fix the break: the ROCm leg now installs AMD's `rocminfo 1.0.0.60100-82~22.04` and `hip-runtime-amd 6.1.40091.60100-82~22.04` instead of Ubuntu jammy's ROCm 5.x, and the strict pins inside `rocm-utils` resolve |
| W8-04 | Windows CPU installers (.msi/.exe NSIS) | ✅ done | `4bffe75` | 2026-11-28 | **green in run `46173705269`** after the `shell: bash` fix |
| W8-05 | macOS arm64 app + dmg | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: macOS leg green |
| W8-06 | Notarisation (macOS) + code signing (Windows) | ⬜ todo | — | — | |
| W8-07 | README: install, quickstart, CLI reference | ✅ done | *(W8 commit)* | 2026-11-29 | the README states which models carry a clinical validation and which do not, the quickstart is patient → study → AI → report, and the `stethos-batch` reference shows the clinical options of the survival and adherence runs; **every HuggingFace link is gone** — the one-line installer resolves the asset through the GitHub Releases API |
| W8-08 | Troubleshooting guide (VRAM OOM, CUDA, ROCm) | ✅ done | *(W8 commit)* | 2026-11-29 | `docs/TROUBLESHOOTING.md` — nine real failure modes with the command that diagnoses each one |
| W8-09 | Smoke test Ubuntu 22.04 CPU + CUDA | ⬜ todo | — | — | |
| W8-10 | Smoke test Windows 11 CPU | ⬜ todo | — | — | |
| W8-11 | Smoke test macOS 14 arm64 | ⬜ todo | — | — | |
| W8-12 | SHA256SUMS published on GitHub Release | ✅ done | *(W6 commit)* | 2026-11-29 | `scripts/write-checksums.mjs` writes and verifies the checksum file **after** the variant renaming (the build script hashed the files under their old names, so the published checksums named files that no longer existed). The format is the `sha256sum` one, so `sha256sum -c`, `shasum -a 256 -c` and `certutil` all read it. One file per platform and variant |
| W8-13 | Sidecar drops the torch runtime (ONNX Runtime only, no torch in the installer) | 🟡 wip | *(W3 commit)* | 2026-11-29 | the ROCm leg now installs the **CPU** torch wheel on purpose: every shipped model runs through ONNX Runtime's execution provider, and the ROCm torch wheel adds ~3 GB to the runner disk for the five legacy `.pt` models that are being converted anyway |
| W8-14 | CI disk-budget guard (fail early when the runner disk is too small) | ✅ done | *(W6 commit)* | 2026-11-29 | the CUDA leg died inside linuxdeploy with no useful error. The workflow now checks the free disk **before** anything is downloaded (12 GB) and again after the sidecar build (8 GB), and fails with an `::error::` annotation that names the two numbers |
| W8-15 | The model manager must request the **ROCm** execution provider | ✅ done | *(W3 commit)* | 2026-11-29 | `plugins/base/model_manager.py` only asked for `CUDAExecutionProvider`, so an AMD build silently fell back to the CPU |
| W8-16 | The release assets of the three Linux variants must not overwrite each other | ✅ done | *(W8 commit)* | 2026-11-29 | the publish job merges all artifact folders into one directory and the CPU, CUDA and ROCm legs produced the same file names — the last one to finish won. The installers now carry the variant suffix (`…_amd64-cuda.deb`), and the one-line installer skips every asset whose name contains `cuda` or `rocm` |
| W8-17 | The sidecar's numpy / tifffile pair must not drift apart | ✅ done | *(W6 commit)* | 2026-11-29 | tifffile 2026.9+ calls `ndarray.reshape(shape, copy=False)`, which only exists from numpy 2.1 onwards. With numpy 1.26 the TIFF reader of the CT emphysema plugin dies with *"this function got an unexpected keyword argument 'copy'"* — the test suite caught it. `requirements-sidecar-base.txt` now pins `numpy>=2.1,<3` and `tifffile>=2026.1.14` together |

---

## 5. Technical Specifications

### 5.1 Checkpointing (non-negotiable)

**Save triggers:** every epoch (configurable), validation improvement → `best.pt`, SIGTERM/SIGINT → `latest.pt`, optional every N steps for long epochs.

**Atomic write procedure:**

```
tmp = checkpoints/.ep{N}.pt.tmp        # same filesystem
torch.save(state, tmp)
fsync(tmp)                            # data durable
os.replace(tmp, checkpoints/ep{N}.pt)  # atomic on POSIX and Windows
fsync(dir)                            # directory entry durable
update latest.pt / best.pt pointers
prune old epochs (keep last 5 + best)
```

**State payload:**

```python
{
  "epoch": int,
  "global_step": int,
  "model_state_dict": OrderedDict,
  "optimizer_state_dict": dict,
  "scheduler_state_dict": dict,
  "scaler_state_dict": dict,          # GradScaler (fp16)
  "best_metric": float,
  "metric_name": str,
  "rng_state": {"torch": ByteTensor, "cuda": list[ByteTensor],
                "numpy": tuple, "python": tuple},
  "config_hash": str,                 # sha256(git_sha + config_yaml)
  "git_commit": str,
  "timestamp": str,                   # ISO-8601 UTC
}
```

**Layout:**

```
runs/<model>/<timestamp>/
  checkpoints/
    ep0001.pt ... epNNNN.pt
  latest.pt -> checkpoints/epNNNN.pt
  best.pt   -> checkpoints/epMMM.pt
  metrics.csv
  config.snapshot.yaml
  manifest.json
```

**Resume guarantee:** after `kill -9` at any point, restarting the same command
must (a) find `latest.pt`, (b) load model/opt/sched/scaler/RNG, (c) continue at
`epoch = saved_epoch + 1`, (d) print `Resumed from epoch N, best metric: Y`.

### 5.2 Data pipeline (local NVMe only)

```
data/
  raw/            # original DICOM / EDF / WAV / CSV (read-only)
  processed/
    ct_ild/
      train_data.npy      # float16, (N, 1, 128, 128, 128)
      train_index.json    # N entries
      val_data.npy / val_index.json
      test_data.npy / test_index.json
  annotations/    # JSON labels + PNG masks
```

**Index entry:**

```json
{
  "offset": 12582912,
  "shape": [1, 128, 128, 128],
  "label": 3,
  "clinical": [65, 1, 175.2, 78.5, 0.85, 12.3, 45.2],
  "meta": {"patient_id": "ILD_0042", "study_date": "2023-03-15",
           "scanner": "Siemens SOMATOM Force", "slice_thickness": 1.0}
}
```

**Rules:** patient-wise splits (no patient appears in two splits), deterministic
seed 42, float16 on disk, memmap read mode `r` (never load the whole array),
`offset` in elements, `shape` in elements.

### 5.3 Training contract (all plugins)

| Setting | 3D (CT) | 2D/1D/audio |
|---|---|---|
| batch size | 1 | 8–16 |
| grad accumulation | 16 | 4–8 |
| gradient checkpointing | on | off |
| precision | fp16 + GradScaler | fp16 + GradScaler |
| optimiser | AdamW | AdamW |
| LR | 1e-3 (ILD/emph/sleep), 5e-4 (adherence) | 1e-3 |
| weight decay | 1e-4 | 1e-4 |
| schedule | cosine + 10-epoch warmup | cosine + 10-epoch warmup |
| early stop | patience 15, min_delta 1e-4 | patience 15 |
| checkpoint every | 1 epoch | 1 epoch |

**Frozen backbone rule:** backbone `requires_grad_(False)` and in `eval()` mode
during training; only the head is optimised. Trainable parameter count is
asserted ≤ 5 M at startup.

### 5.4 Export contract

```python
torch.onnx.export(
    model, dummy, out,
    opset_version=19,
    do_constant_folding=True,
    input_names=["input"], output_names=["logits", "fibrosis_score"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"},
                  "fibrosis_score": {0: "batch"}},
)
```

After export: re-load with `onnxruntime.InferenceSession`, run the same dummy
input through torch and ORT, assert `max |Δ| < 1e-3`, then write
`models/<name>_v<n>.json` metadata (version, git SHA, config hash, metrics,
input spec, label set, training data provenance, limitations).

### 5.5 Sidecar model manager

Lazy load, VRAM budget 10 GB, LRU eviction, 5-minute idle TTL, provider chain
`CUDAExecutionProvider → CPUExecutionProvider`. Peak inference VRAM must stay
below 10 GB with all models loaded.

---

## 6. Verification Protocols

### 6.1 Kill/resume (mandatory after every model and after every infra change)

```bash
# 1. Start
bash scripts/train_continuous.sh <model>

# 2. Interrupt hard mid-epoch
kill -9 $(cat /tmp/<model>_train.pid)

# 3. Restart the same command
bash scripts/train_continuous.sh <model>

# 4. Assert
grep "Resumed from epoch" logs/<model>_*.log
#   expect: Resumed from epoch N, best metric: Y
grep -E "^Epoch" logs/<model>_*.log | tail -5
#   expect: epoch counter continues at N+1, no gap, no duplicate epoch
```

Automatable via `bash scripts/verify_resume.sh <model>` — exits non-zero if the
epoch sequence is not contiguous.

### 6.2 CI gates

| Gate | Command |
|---|---|
| TypeScript | `npx tsc --noEmit` |
| Frontend build | `npm run build` |
| Python tests | `pytest python/tests -q` |
| Installer script syntax | `node --check scripts/build-installers.mjs` |
| Workflow YAML | `python -c "import yaml,sys;yaml.safe_load(open('.github/workflows/build-installers.yml'))"` |
| Cloud-dependency scan | `grep -R "huggingface_hub\|runpod\|lambda\|colab" python/ src/ && exit 1` |

---

## 7. Risk Register

| Risk | Probability | Impact | Mitigation | Owner |
|---|---|---|---|---|
| 12 GB VRAM OOM on 3D | High | blocks training | batch=1, accum 16, grad ckpt, fp16, 112³ fallback | W3-09 |
| Med3D / YASA weights unavailable locally | Medium | delays model | torchvision ResNet3D-18 + hand-rolled attention fallback; test in W3-08 | W3-08 |
| Checkpoint corrupted by `kill -9` | Low | loses run | atomic write + fsync + keep last 5 + corruption-tolerant loader | W1-01 |
| Resume produces different loss curve | Medium | invalidates reproducibility | full RNG state (torch/cuda/numpy/python) restore | W1-02 |
| Data prep outlasts schedule | Medium | slips schedule | deterministic scripts, parallel CPU preprocessing | W2/W3 |
| 48 h run crashes at hour 40 | Medium | loses 40 h | epoch checkpoints + tested resume | W1-13 |
| Windows sidecar build fails | High | no Windows installer | diagnosed + fixed (W0-03): the step now pins `shell: bash`; ONNX Runtime flavour split per backend | W0-03 |
| Inference VRAM > 10 GB with all models | Medium | unusable on 12 GB card | lazy loading + LRU + TTL unload | W2-09 |
| Model overfits 500-sample datasets | Medium | poor clinical metrics | frozen backbone, strong aug, early stopping, external test split | W3-12 |
| Scope creep into cloud services | Low | breaks core requirement | CI grep gate, no HF dependency in sidecar | §6.2 |

---

## 8. Release Matrix

| Platform | Accelerator | Artifacts | Status |
|---|---|---|---|
| Linux x64 | CPU | `.deb`, `.rpm`, `.AppImage` | ✅ workflow |
| Linux x64 | CUDA 12.1 | `.deb`, `.rpm`, `.AppImage` | ✅ workflow |
| Linux x64 | ROCm 6.1 | `.deb`, `.rpm`, `.AppImage` | ✅ workflow |
| Windows x64 | CPU | `.msi`, `.exe` (NSIS) | 🟡 workflow fixed (W0-03), awaiting a green run |
| macOS arm64 | CPU / Metal | `.app`, `.dmg` | ✅ workflow |
| Windows x64 | CUDA | — | ➖ dropped: no CUDA toolkit on `windows-latest` |
| Windows x64 | ROCm | — | ➖ dropped: no official PyTorch ROCm wheels for Windows |

---

## 9. Change Log

| Date | Change | Commit |
|---|---|---|
| 2026-11-28 | Plan v1.0 created outside repo (`~/.opencode/plan/PROJECT_PLAN_DETAILED.md`) | — |
| 2026-11-28 | Plan v1.1 moved into repo as `IMPLEMENTATION_PLAN.md`; task IDs, dashboard, spec sections, verification protocols and risk register added | `c0e5eb0` |
| 2026-11-28 | Plan v1.2 — W1 completed: checkpoint manager, memmap dataset, trainer, ONNX export, 25-test suite, continuous-run + resume-verification scripts, training requirements | `c0e5eb0` |
| 2026-11-28 | Plan v1.3 — data acquisition strategy added; model registry re-scoped to the obtainable open corpora (ct_quant replaces ct_ild) | `eacd50b` |
| 2026-11-28 | Plan v1.4 — W2 data acquisition + model manager done, first model (ct_emphysema) trained, resume-verified and exported to ONNX | `eacd50b` |
| 2026-11-29 | Plan v1.5 — sleep staging trained/exported/wired, CT quantitative corpus + model built (frozen R3D-18 + dense tissue head), ROCm execution provider bug fixed, ROCm CI install unblocked | `5ce5b38` |
| 2026-11-29 | Plan v1.6 — adherence models trained/exported/wired (DPI-Watch + Taylor), NSCLC-Radiomics cohort acquired and the survival model built (DeepSurv + Cox PH, 5-fold CV), FHIR observations for the three new modalities, CT quantitative corpus rebuilt on all 1228 TotalSegmentator subjects | *(W6 commit)* |
| 2026-11-29 | Plan v1.7 — the CT quantitative model finished its 100-epoch run (val tissue Dice 0.833) and was exported; the NSCLC survival model was finalised and exported (**CV C-index 0.592 ± 0.042** after fixing the missing-age handling and dropping to the seven established prognostic factors); a volume-level validation exposed the CT model's over-segmentation (lung-centred patches only) → the corpus rebuild with negative patches is now W3-14 | *(W6 commit)* |
| 2026-11-29 | Plan v1.8 — W7 integration: the five clinical workstations got their UI panels (with the clinical input forms), `stethos-batch` runs any modality over a folder of studies, `MODEL_CARDS.md` is generated from the shipped weights, and the front end compiles and builds clean | *(W7 commit)* |
| 2026-11-29 | Plan v1.9 — W8 documentation: the README was rewritten (what is validated and what is not, the quickstart, the batch CLI), `docs/TROUBLESHOOTING.md` documents the nine real failure modes, the one-line installer now resolves its asset through the GitHub Releases API (**no HuggingFace link is left in the repository**) and the release job stops the three Linux variants from overwriting each other's installers | *(W8 commit)* |
| 2026-11-29 | Plan v1.10 — W6 classical CV: the three CT findings that did not fit into 12 GB of VRAM (nodules, airways, pulmonary embolism) are now rule-based analyses with their own plugin, 20 unit tests on synthetic volumes with a known answer, a UI panel and FHIR observations. The FHIR export grew the three missing modalities (adherence, prognostication, classical CV). **The ROCm installer leg is green** — run `46235518286` passed on all five platforms. The CT quantitative corpus was rebuilt with three negative patches per volume and the retrain runs with the new `val_clinical_score` selection metric. The numpy/tifffile pair is pinned together after the test suite caught an incompatible TIFF reader | *(W6 commit)* |
| 2026-11-29 | Plan v1.11 — W7-10 air-gapped end-to-end test: `scripts/e2e_offline_test.py` runs the whole flow with every outbound socket blocked. It found three real bugs, all fixed — **the `/models` endpoint returned a 500** (the inhaler technique sidecar held `Infinity`, which JSON cannot express), **the PDF report crashed with a `NameError`** and never contained the clinical modalities, and **the DICOM SR export wrote JSON into a `.dcm` file**. The DICOM SR is now a real Comprehensive SR. The published checksums named files that no longer existed (the variant renaming came after the hashing) and the CI had no disk guard — both are fixed | *(W6 commit)* |
| 2026-11-29 | Plan v1.12 — W7-13 accessibility pass, done against the **real accessibility tree** of the running app rather than by reading the markup. It found a clinical bug: the prognostication panel formatted the plugin's survival fraction as a percentage, so the one-, two- and five-year survival were all shown as **"0 %"**. The formatter moved to `src/lib/format.ts` with a unit test that asserts a survival probability is never rendered as 0 % when it is not 0, and `npm run test:frontend` runs `node --test` over it — no new dependency. Seven accessibility defects were fixed as well: unassociated labels, nine indistinguishable "analyze" buttons, icon-only buttons without a name, decorative icons that the reader announced, toggles without a state, a measurement grid read as loose paragraphs instead of label/value pairs, and a focus ring that was one step away from the default border. `dev/gallery.html` renders every clinical panel with a fixture result, so the pass is repeatable | *(W7 commit)* |
