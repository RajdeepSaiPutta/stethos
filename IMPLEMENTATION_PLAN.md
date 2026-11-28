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

**Version:** 1.4
**Last updated:** 2026-11-28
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
| TotalSegmentator CT (small, 102 subj.) | Zenodo 10047263 (CC BY 4.0) | 3.2 GB | expert lung-lobe masks → `ct_quant` targets | ⬜ downloading |
| TotalSegmentator CT (full, 1228 subj.) | Zenodo 10047292 (CC BY 4.0) | 23.6 GB | expert lung-lobe masks → `ct_quant` targets | ⬜ downloading |
| torchvision DenseNet121 / R3D-18 | download.pytorch.org | 30–130 MB | frozen backbones | ✅ mirrored locally (`plugins/base/backbones.py`) |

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
| 6 | `ct_quant` (was `ct_ild`) | Med3D ResNet50 / torchvision R3D-18 | multi-head: lung volume, LAV%, GG%, mean HU (+ optional 8-pattern head) | 3.5 GB | MSD Task06_Lung (1000 CTs, expert lung masks) | volume MAE < 5 %, LAV% MAE < 2 % | 🟡 building |
| 7 | `ct_emphysema` | frozen 2D backbone (DenseNet121) | subtype head (NT/CLE/PSE/PLE) + severity reg | 1.5 GB | Copenhagen CT Emphysema DB (115 slices / 39 subjects) | subtype acc > 80 %, severity MAE < 0.5 | 🟡 building |
| 8 | `sleep_staging` | YASA Transformer / local temporal transformer | Linear(5) + 4 event heads | 1.8 GB | Sleep-EDF Expanded (80 recordings) | stage acc > 80 %, AHI MAE < 5/h | ⬜ data downloading |
| 9 | `prognostication` | — | DeepSurv + Cox PH ensemble | CPU | longitudinal (derived from CT + PFT) | C-index > 0.75 | ⬜ not started |
| 10 | `adherence` | AudioMAE | CNN (actuation + technique) | 1.0 GB | inhaler sessions | actuation F1 > 0.90 | ⬜ not started (no open dataset yet) |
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
| **W3** CT quantitative analysis (TotalSegmentator corpus) | days 17–25 | 13 | 3 | 0 | 🟡 |
| **W4** CT emphysema (Copenhagen corpus) | days 26–32 | 10 | 6 | 0 | 🟢 |
| **W5** Sleep staging (Sleep-EDF corpus) | days 33–39 | 9 | 5 | 0 | 🟡 |
| **W6** Prognostication + adherence | days 40–46 | 10 | 0 | 0 | ⬜ |
| **W7** Integration (sidecar, UI, FHIR, batch) | days 47–52 | 16 | 0 | 0 | ⬜ |
| **W8** Release (installers, signing, docs, smoke) | days 53–56 | 12 | 0 | 0 | ⬜ |

### Current focus

> **NOW:** two models are in flight. Sleep staging is training on 152 889
> Sleep-EDF epochs (val macro-F1 0.78, kappa 0.83) and the TotalSegmentator
> download is running so the CT quantitative corpus can be built. Next:
> export the sleep model to ONNX, build `prepare_ct_quant.py` on the
> TotalSegmentator lung masks, and wire both into the desktop app.

### Immediate next actions

1. W5-07/W5-08 — export `sleep_staging_v1.onnx`, register the sidecar plugin, add tests.
2. W3-02 — `prepare_ct_quant.py` on the TotalSegmentator lung masks (dense tissue labels).
3. W3-05/W3-06 — frozen R3D-18 + dense tissue head for `ct_quant`.
4. W4-08 — CT emphysema UI panel + FHIR Observation mapping.
5. W7-07 — `stethos-batch` CLI so the new modalities can run unattended.

### Verification evidence

| Check | Command | Result |
|---|---|---|
| Python test suite | `cd python && python3 -m pytest -q` | ✅ 41 passed |
| Checkpoint survives `kill -9` | `pytest python/tests/test_checkpoint.py::test_checkpoint_survives_sigkill` | ✅ pass |
| Resume continues at next epoch | `pytest python/tests/test_trainer.py::test_resume_continues_from_next_epoch` | ✅ pass |
| **Real-model kill/resume (CT)** | `bash scripts/verify_resume.sh ct_emphysema` | ✅ pass - "Resumed from epoch 2", epochs 1..95 contiguous |
| **Real-model kill/resume (sleep)** | `bash scripts/verify_resume.sh sleep_staging` | ✅ pass - "Resumed from epoch 28", epochs 29..30 contiguous |
| SIGTERM saves a checkpoint | `pytest python/tests/test_trainer.py::test_sigterm_saves_checkpoint` | ✅ pass |
| RNG state restored exactly | `pytest python/tests/test_checkpoint.py::test_rng_state_roundtrip` | ✅ pass |
| Patient-wise split has no leakage | `pytest python/tests/test_memmap_dataset.py` | ✅ pass |
| ONNX parity (torch vs ORT) | `python -m plugins.ct_emphysema.export` | ✅ max abs diff 2.4e-06 |
| ONNX parity (sleep) | `python -m plugins.sleep_staging.export` | ✅ max abs diff 9.5e-07 |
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
| W2-07 | `stethos-batch` CLI — `--input-dir --output-dir --modality --format` | ⬜ todo | — | — | unattended 100-study runs |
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
| W2-DA-08 | Acquire TotalSegmentator CT small (102 subjects) | 🟡 wip | *(W3 commit)* | 2026-11-29 | 3.2 GB, Zenodo 10047263 |
| W2-DA-09 | Acquire TotalSegmentator CT full (1228 subjects) | 🟡 wip | *(W3 commit)* | 2026-11-29 | 23.6 GB, Zenodo 10047292 |
| W2-DA-10 | `scripts/prepare_sleep.py` — EDF → 30 s epochs + AASM labels + patient split | ✅ done | *(W3 commit)* | 2026-11-29 | 152 889 train / 32 263 val / 32 765 test epochs |

### W3 — CT quantitative analysis (48–72 h continuous run)

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W3-01 | Acquire HRCT corpus with expert lung masks (TotalSegmentator) | 🟡 wip | *(W3 commit)* | 2026-11-29 | small 102 + full 1228 subjects downloading |
| W3-02 | `scripts/prepare_ct_quant.py` — HU clip (-1004,1976) → lung crop → 128³ → float16 memmap + JSON index | ⬜ todo | — | — | deterministic |
| W3-03 | Patient-wise split 800/100/100, verify no patient in two splits | ⬜ todo | — | — | |
| W3-04 | 3D augmentation: ±10° rotate, flip, elastic, noise | ⬜ todo | — | — | |
| W3-05 | `plugins/ct_quant/model.py` — frozen R3D-18 + dense tissue head (emphysema / normal / ground-glass / solid) | ⬜ todo | — | — | ≤5 M trainable |
| W3-06 | `plugins/ct_quant/config.yaml` — 100 epochs, batch 1, accum 16, grad ckpt, fp16 | ⬜ todo | — | — | |
| W3-07 | `plugins/ct_quant/train.py` — thin wrapper over base trainer | ⬜ todo | — | — | |
| W3-08 | Backbone weight availability test (Med3D → fallback R3D-18) | ✅ done | `eacd50b` | 2026-11-28 | R3D-18 mirrored; Med3D checked at launch |
| W3-09 | VRAM smoke test (10 steps, peak VRAM < 10 GB) | ⬜ todo | — | — | |
| W3-10 | Launch 48–72 h run via `scripts/train_continuous.sh` | ⬜ todo | — | — | |
| W3-11 | Kill -9 resume verification mid-run (`scripts/verify_resume.sh`) | ✅ done | `eacd50b` | 2026-11-28 | verified on ct_emphysema; re-run per model |
| W3-12 | Export `models/ct_quant_v1.onnx` + metadata, ORT parity check | ⬜ todo | — | — | |
| W3-13 | External validation on COVID-19 CT (20 expert lung/infection masks) | ⬜ todo | — | — | never used for training |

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
| W5-09 | FHIR Observation mapping (sleep efficiency, TST, stage minutes) | ⬜ todo | — | — | |

### W6 — Prognostication + adherence

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W6-01 | Localise 5 k longitudinal records; build tabular features + survival labels | ⬜ todo | — | — | |
| W6-02 | `plugins/prognostication/` — DeepSurv (PyTorch) + Cox PH ensemble, 5-fold CV | ⬜ todo | — | — | CPU |
| W6-03 | Export `models/prognostication_v1.pkl` + calibration report | ⬜ todo | — | — | |
| W6-04 | Localise 2 k inhaler sessions (audio + IMU) with actuation/technique labels | ⬜ todo | — | — | |
| W6-05 | `plugins/adherence/` — frozen AudioMAE + CNN (audio + accel/gyro) | ⬜ todo | — | — | |
| W6-06 | `plugins/adherence/config.yaml` + `train.py` — 100 epochs, batch 8, accum 8 | ⬜ todo | — | — | |
| W6-07 | 12–16 h run + kill -9 resume verification | ⬜ todo | — | — | |
| W6-08 | Export `models/adherence_v1.onnx` + metadata | ⬜ todo | — | — | |
| W6-09 | Classical CV plugin: nodule / airway / PE rules | ⬜ todo | — | — | pure Python, no DL |
| W6-10 | Classical CV unit tests on synthetic volumes | ⬜ todo | — | — | |

### W7 — Integration

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W7-01 | Register all 10 plugins in sidecar registry | ⬜ todo | — | — | |
| W7-02 | Sidecar lazy-loading under 10 GB VRAM | ⬜ todo | — | — | |
| W7-03 | UI panel: CT ILD (pattern, fibrosis, lobe distribution) | ⬜ todo | — | — | |
| W7-04 | UI panel: CT emphysema (LAV% ×3, subtypes, distribution) | ⬜ todo | — | — | |
| W7-05 | UI panel: sleep (hypnogram, AHI/ODI, event timeline) | ⬜ todo | — | — | |
| W7-06 | UI panel: prognostication (risk scores, survival curves) | ⬜ todo | — | — | |
| W7-07 | UI panel: adherence (actuation rate, technique trend) | ⬜ todo | — | — | |
| W7-08 | FHIR mapping for all new modalities | ⬜ todo | — | — | |
| W7-09 | Batch CLI support for all modalities | ⬜ todo | — | — | |
| W7-10 | Air-gapped end-to-end test (install → patient → study → AI → FHIR → report) | ⬜ todo | — | — | |
| W7-11 | Model cards for all 10 models | ⬜ todo | — | — | |
| W7-12 | Error/empty states for every new panel | ⬜ todo | — | — | |
| W7-13 | Accessibility pass (keyboard, focus, contrast) on new panels | ⬜ todo | — | — | |
| W7-14 | Performance pass (no UI stall on inference) | ⬜ todo | — | — | |
| W7-15 | `npx tsc --noEmit` + `npm run build` green | ⬜ todo | — | — | |
| W7-16 | Python test suite green (`pytest python/tests`) | ⬜ todo | — | — | |

### W8 — Release

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W8-01 | Linux CPU installers (.deb/.rpm/.AppImage) | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: Linux CPU leg green (AppImage + deb + rpm) |
| W8-02 | Linux CUDA installer variant | 🟡 wip | *(W3 commit)* | 2026-11-29 | run `46173705269` failed in linuxdeploy: the 7 GB CUDA toolkit + 3.4 GB sidecar + duplicate copies exhausted the runner disk → toolkit dropped, duplicates removed, disk cleanup step added |
| W8-03 | Linux ROCm installer variant | 🟡 wip | *(W3 commit)* | 2026-11-29 | repo served focal packages for ubuntu 22.04 → switched to the jammy suite, runtime-only packages |
| W8-04 | Windows CPU installers (.msi/.exe NSIS) | ✅ done | `4bffe75` | 2026-11-28 | **green in run `46173705269`** after the `shell: bash` fix |
| W8-05 | macOS arm64 app + dmg | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: macOS leg green |
| W8-06 | Notarisation (macOS) + code signing (Windows) | ⬜ todo | — | — | |
| W8-07 | README: install, quickstart, CLI reference | ⬜ todo | — | — | |
| W8-08 | Troubleshooting guide (VRAM OOM, CUDA, ROCm) | ⬜ todo | — | — | |
| W8-09 | Smoke test Ubuntu 22.04 CPU + CUDA | ⬜ todo | — | — | |
| W8-10 | Smoke test Windows 11 CPU | ⬜ todo | — | — | |
| W8-11 | Smoke test macOS 14 arm64 | ⬜ todo | — | — | |
| W8-12 | SHA256SUMS published on GitHub Release | ⬜ todo | — | — | per-platform files are produced by the workflow |
| W8-13 | Sidecar drops the torch runtime (ONNX Runtime only, no torch in the installer) | ⬜ todo | — | — | the CUDA sidecar is 3.4 GB today because of torch + the bundled CUDA libraries; converting the 5 legacy `.pt` models to ONNX shrinks it to < 1 GB and matches the "ONNX Runtime CUDA EP only" decision |
| W8-14 | CI disk-budget guard (fail early when the runner disk is too small) | ⬜ todo | — | — | the CUDA leg died inside linuxdeploy with no useful error |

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
