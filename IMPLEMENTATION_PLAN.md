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

**Version:** 1.43
**Last updated:** 2026-12-02
**Owner:** solo (rajdeep)
**Plan horizon:** 11 weeks (77 days)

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

Every row below is a model that **ships**. The numbers are the ones the
exporter wrote next to the weights, and the cards of
[`MODEL_CARDS.md`](MODEL_CARDS.md) are generated from them - so this table
cannot drift away from what is installed. A model that reports no finding
says so in its own row.

| # | Model | Backbone (frozen) | Head (trainable) | VRAM est. | Data | Target metric | Status |
|---|--------|-------------------|------------------|-----------|------|---------------|--------|
| 1 | `spirometry_v1` | Transformer (d=128, 3L) | Linear(4) + param reg | 64 MB | 50 k synthetic PFT traces | macro-F1 > 0.85 | ✅ shipped — **synthetic data, not clinically validated** |
| 2 | `cxr_classifier_v1` | DenseNet121 | Linear(14) | 512 MB | 5 k synthetic radiographs | per-class AUROC > 0.80 | ✅ shipped — **synthetic data, not clinically validated** |
| 3 | `cxr_segmenter_v1` | MobileNetV3-Large | U-Net (4 maps: left lung, right lung, heart, trachea) | 256 MB | 2 k synthetic radiographs + masks | Dice > 0.85 | ✅ shipped — **synthetic data, not clinically validated** |
| 4 | `breath_v1` | from-scratch CNN (1.28 s log-mel windows) | Linear(4) | 64 MB | **SPRSound** — 3 554 real recordings of 385 patients (CC BY 4.0) | macro-F1 > 0.80 | ✅ shipped — **macro-F1 0.5612 on held-out patients**; the corpus is **paediatric**, so the performance on adults is unknown, and the *"both"* class is not learnable at the 36 windows it holds |
| 5 | `fusion_v1` | cross-attention over the modality features | risk head | 256 MB | **none** | R² > 0.75 | ⚠️ shipped **untrained**: it carries the initial weights of its architecture, so it reports **no finding**. The graph runs so that the workstation path stays exercised; no risk level, probability or contribution is shown, exported or written into a report |
| 6 | `ct_quant_v2` (was `ct_ild`) | torchvision R3D-18 (frozen) | multi-head: lung volume, LAV %, GG %, mean HU | 2 GB | TotalSegmentator CT, 1228 subjects with expert lung-lobe masks | volume MAE < 5 %, LAV % MAE < 2 % | ✅ shipped — volume-level validation done: lung Dice **0.968** on 12 held-out scans and **0.932** on the 10 external COVID scans that carry Hounsfield units; the **tissue** quantification does not transfer to infection (Dice 0.315 against the expert masks) and the card says so |
| 7 | `ct_emphysema_v1` | frozen 2D DenseNet121 | subtype head (NT/CLE/PSE/PLE) + severity reg | 1.5 GB | Copenhagen CT Emphysema DB (115 slices / 39 subjects) | subtype acc > 80 %, severity MAE < 0.5 | ✅ shipped (val macro-F1 **0.764**) |
| 8 | `sleep_staging_v1` | from-scratch CNN+BiLSTM+attention (186 k params) | Linear(5) | 512 MB | Sleep-EDF Expanded (80 recordings) | stage acc > 80 % | ✅ shipped (macro-F1 **0.792**, kappa **0.842**). **No event head**: the corpus carries no apnoea, hypopnoea or arousal annotations, so there is nothing to learn one from and the AHI has no number — it says so |
| 9 | `prognostication_v1` | — | DeepSurv + Cox PH ensemble | 64 MB | TCIA NSCLC-Radiomics Lung1, 422 patients | C-index > 0.75 | ✅ shipped — honest CV C-index **0.610 ± 0.045** (Cox 0.604, DeepSurv 0.598; the published models on this cohort reach ≈0.63, so 0.75 is unreachable here) |
| 10 | `adherence_v1` | from-scratch log-mel CNN (280 k params) | 4-class event head | 128 MB | DPI-Watch (Zenodo 15221786) | actuation F1 > 0.90 | ✅ shipped (event macro-F1 **0.917** val / **1.000** held-out subject) |
| 11 | `adherence_technique_v1` | from-scratch log-mel CNN | 2 k-param PIF MLP | 64 MB | Taylor et al. (Zenodo 5016951) | PIF MAE < 10 L/min | ✅ shipped — the **absolute** flow depends on the gain of the recording device, so it is reported **only for a calibrated recording** and is absent otherwise; the relative strength of each inhalation is always reported |
| + | `classical_cv` | LungMask seg (no DL) | morphology rules | CPU | MSD / TotalSegmentator | rule-based, unit-tested | ✅ shipped (nodule / airway / embolism, 20 unit tests) |

### Deliberately removed (exceeded 12 GB budget)

| Removed | Reason | Replacement |
|---|---|---|
| CT nodule detection DL | head-only fine-tune > 12 GB | classical CV: 3D connected components + VDT rules |
| CT airway analysis DL | ditto | classical CV: skeletonisation + Pi10 / bronchiectasis rules |
| CT pulmonary embolism DL | ditto | classical CV: RV/LV ratio + contrast thresholds |
| Bronchoscopy video AI | video backbone + 12 GB | classical CV on extracted frames |

### Deliberately removed (no trained checkpoint)

| Removed | Reason |
|---|---|
| `trajectory` (longitudinal lung-function trajectory) | the plugin had **no trained weights** — it returned a random-weight model with a confidence interval that was not calibrated to anything. A fake confidence interval on a clinical panel is worse than no panel. |
| `cxr/3d` (3D chest radiograph) | same: a randomly initialised network behind an endpoint that looked like a result. The endpoints `/trajectory` and `/cxr/3d` were removed together with the plugins. |

---

## 3. Progress Dashboard

**Legend:** ⬜ todo · 🟡 in progress · ✅ done · ⛔ blocked · ➖ dropped

The counts below are **counted from the rows of the window**, not written by
hand: every row of the breakdown carries a status, and a row that is not
done is either blocked or dropped. A phase is green when nothing is left to
do in it — a dropped row is not something that is still waiting.

| Phase | Window | Tasks | Done | Blocked | Dropped | Phase status |
|---|---|---|---|---|---|---|
| **W0** Baseline & CI health | days 1–2 | 5 | 5 | 0 | 0 | 🟢 |
| **W1** Local training infrastructure | days 3–9 | 19 | 19 | 0 | 0 | 🟢 |
| **W2** Phase-0 app infra | days 10–16 | 15 | 14 | 0 | 1 | 🟢 |
| **W2-DA** Data acquisition (public sources) | days 10–16 | 12 | 12 | 0 | 0 | 🟢 |
| **W3** CT quantitative analysis (TotalSegmentator corpus) | days 17–25 | 19 | 19 | 0 | 0 | 🟢 |
| **W4** CT emphysema (Copenhagen corpus) | days 26–32 | 10 | 9 | 0 | 1 | 🟢 |
| **W5** Sleep staging (Sleep-EDF corpus) | days 33–39 | 9 | 8 | 0 | 1 | 🟢 |
| **W6** Prognostication + adherence | days 40–46 | 10 | 10 | 0 | 0 | 🟢 |
| **W7** Integration (sidecar, UI, FHIR, batch) | days 47–52 | 45 | 45 | 0 | 0 | 🟢 |
| **W8** Release (installers, signing, docs, smoke) | days 53–56 | 21 | 17 | 4 | 0 | 🟡 |
| **W9** Clinical toolkit + whole-record export | days 57–60 | 14 | 14 | 0 | 0 | 🟢 |
| **W10** Real corpus for the breath model + the two missing documents | days 61–64 | 7 | 7 | 0 | 0 | 🟢 |
| **W11** Train/serve parity audit of every shipped model | days 65–67 | 11 | 11 | 0 | 0 | 🟢 |
| **W12** The survival workstation: the numbers it could not measure | days 68–69 | 4 | 4 | 0 | 0 | 🟢 |
| **W13** The honesty sweep: what the app says about a model it cannot trust | days 70–71 | 5 | 5 | 0 | 0 | 🟢 |
| **W14** The gate must be able to run the tests that catch the worst bugs | days 72–73 | 4 | 4 | 0 | 0 | 🟢 |
| **W15** The quantitative CT answers only what it can stand behind | days 74–75 | 5 | 5 | 0 | 0 | 🟢 |
| **W16** The shipped app was not the app that was tested | days 76–77 | 4 | 4 | 0 | 0 | 🟢 |
| **total** | | **219** | **212** | **4** | **3** | |

The three dropped rows are **written down, not quietly removed**: W2-02 (the
encryption at rest — no cipher, and the reason why), W4-09 (a second,
learned LAV head — the LAV % is computed from the Hounsfield units inside
the predicted lung mask, and two numbers for one measurement is what
W7-37 was about) and W5-04 (the pretrained YASA Transformer and the event
heads — no public weights are reachable, and the event heads have no labels
to learn from, so the AHI has no number and says so).

The four blocked rows are W8-06 (the signing certificates), W8-09, W8-10
and W8-11 (the smoke tests on the three other platforms). They need
hardware and accounts that cannot be created from a script.

### Current focus

> **NOW: the gate could run fewer tests than it claimed, and the app that
> was installed was not the app that was tested.** The corpora were 96 GB
> on the development machine, so they were deleted and made reproducible
> from `scripts/acquire_data.py` and the committed manifest — and the
> tests that need them **skipped themselves**, which is exactly the
> failure the plan already has a row about (W8-21): a gate that silently
> skips is a gate that reports the state of the machine that wrote the
> tests. The repository now ships the **real slices** the tests need — a
> labelled slice of the emphysema corpus, two hours of one sleep
> recording, the planning CT and the structure set of one patient, and a
> real chest CT as a NIfTI — cut from the corpora by
> `scripts/make_test_slices.py`, and the tests resolve the corpus first
> and the slice second. The survival model's parity tests keep their
> training checkpoint and cross-validation summary in
> `python/training_runs/`, and a **mutation check** proves the new tests
> catch both defects the last parity audit found. A test that needs the
> full corpus now says so with a `corpus` marker, so the gate can **name**
> what it skipped instead of counting a skip as a pass.
>
> **And the installed app could not read a CT.** The GPU leg of the
> air-gapped end-to-end test runs the sidecar in an environment built from
> `requirements-sidecar*.txt` — the environment the installers build —
> and it answered the quantitative CT with *"No module named 'nibabel'"*.
> The package was in **no** requirements file at all: the development
> machine had it because the training environment installs it, so every
> test passed. NIfTI is the format the file dialog of the app offers for a
> CT. It is installed by the sidecar now, named in the PyInstaller recipe
> as well (the import sits inside a function, and a name that is missing
> from the recipe is a failure in the clinic rather than at build time),
> and a test reads the **imports the sidecar actually loads** out of the
> modules it loads — a lazy import counts — and holds them against the
> requirements of the sidecar and of the training pipeline. The CT
> emphysema resize also fell back to torch when scikit-image was missing;
> it now says which package is missing instead of looking for a training
> package the sidecar does not carry.
>
> **The typeface left the machine.** The welcome screen says that nothing
> is sent anywhere, and `index.html` fetched Inter and JetBrains Mono from
> `fonts.googleapis.com` — a request to a third party every time the app
> started, and on an air-gapped machine a request that fails. The desktop
> app never showed the font anyway: the content security policy of the
> Tauri shell allows `'self'` and the loopback, so the packaged app drew
> the system fallback while the development server drew Inter — two
> different-looking apps. The font is carried by the app now, the developer
> monospace is gone (the numbers line up because their figures are
> tabular, not because they are monospaced), the licence travels with it, and six tests hold the asset
> to the claim: no font CDN, the declared file is shipped, the policy does
> not need one, and the type is not a text-editor font.
>
> **Before this, every shipped model had been audited between its training
> front end and its runtime front end, and four of them did not agree.** The method
> is the only one that measures the consequence: both chains are run over the
> real corpus on disk and the answers are compared. A test that only checks
> the *shape* of an answer cannot see a model that was asked a question it
> had never been asked — the breath graph answered every recording with
> `[0.26, 0.25, 0.24, 0.25]` and every assertion about it was about the
> shape (W10-03). Nine models were audited: five were already in parity and
> were left alone, and four were not.
>
> The **survival model was served raw features**, and that was two
> defects: the corpus builder compressed the skewed features **by row**
> instead of by column, and the checkpoint stored the mean and the
> standard deviation of the *already standardised* table — 0 and 1 —
> instead of the scaling parameters the sidecar needs. The concordance
> index of the shipped path was **0.55** where the model was worth
> **0.64**. Both ends are fixed, the model was retrained, and the
> cross-validated C-index rose from 0.592 to **0.610 ± 0.045**.
>
> The **CT emphysema** runtime was a different chain (the padding was
> substituted before the resize instead of after it, and the frame was
> resized to 224 instead of being cropped out of 256 — a fifth of every
> slice is padding); the chain now lives in one place and both sides call
> it. The **chest X-ray** resized a float array with `INTER_AREA` while
> the trainer resized a uint8 array with `INTER_LINEAR`.
>
> And **two models were saying things they had no right to say.** The
> **fusion head was never trained** — it carries the initial weights of
> its architecture — and the panel presented it as a *"Multimodal Risk
> Assessment"* with a risk level, five probabilities, four contributions
> and the sentence *"urgent clinical evaluation recommended"*, while the
> model card claimed it had been *"trained on synthetic combinations"*:
> a training run that never happened. The sidecar now runs the graph (so
> the workstation path stays exercised) and reports **no finding**. The
> **inhaler technique** reported an absolute peak flow from an
> uncalibrated recording; a recording ten times quieter moves the median
> estimate from 57 L/min to 29 L/min and changes the technique band of
> **225 of the 287** reference inhalations, so the absolute flow, the
> band and the score are now reported only for a **calibrated** recording
> — and are absent, not zero, otherwise.
>
> **Then the real path was walked, and three files of the app turned out
> to be lies.** The audit asked whether the *models* agree with their
> training; the next question was whether the app can do what it says
> with the *files it ships* — and it could not, three times over. The
> app shipped a **recording it could not read**: `test-data/
> breath-high-risk.wav` is a 32-bit IEEE float WAV, and Python's `wave`
> module refuses it with *"unknown format: 3"*. The spirometry file of
> three patients was answered with *"no pulmonary function parameters
> found in this file"* — about a file that is full of parameters. And the
> **cardiothoracic ratio was printed when it could not be measured**: the
> thorax is the two lungs together, so a radiograph in which the
> segmenter found only one lung produced a ratio of **0.004** — a
> number about nothing, printed as a measurement. The reader reads the
> formats recordings arrive in, the multi-patient file says how many
> patients it holds, and the ratio is reported only when it can be
> measured.
>
> **And then the survival workstation was found to print numbers it had
> not measured.** It was the last workstation that answered *every* patient
> with the *same* number, and it was three defects in one. The two risk
> scores of the ensemble live on different scales, so they were
> standardised before they were mixed — but the standardisation was done
> on the **single** score of the patient, and the standard deviation of one
> number is zero: every patient got an ensemble score of exactly
> **0.0000**. The band is the percentile of the patient in the training
> cohort, and nothing ever computed a percentile, so every patient was
> *"low risk"*. And five of the seven features of the model are **tumour**
> features, which come from the gross tumour volume on the radiotherapy
> structure set; without the structure set the mask was empty, so those
> five features were **zeros** — a tumour of zero was scored as if it had
> been measured. The model card even claimed the model *"falls back to the
> clinical and lung features only"*: the shipped feature set has no lung
> feature at all.
>
> All three are fixed. The **out-of-fold** scores of the 5-fold
> cross-validation now travel with the model — every patient of the cohort
> scored by a model that did not see them — so the ensemble score is a
> z-score against the cohort, the percentile is the share of the 422
> patients the patient ranks above, and the band follows from it. The
> model **refuses** without the gross tumour volume: the graph is not run
> at all, the answer carries `available: false` and the reason, and it
> carries no score, no band, no percentile and no survival probability.
> The panel, the dashboard, the timeline, the PDF, the DICOM SR and the
> FHIR bundle all say that there is no risk — and the workstation can now
> **attach the structure set**, so it can answer when the clinic gives it
> what it needs. On the real cohort the runtime chain reproduces **all 49
> features** of the corpus row of LUNG1-001 to within 0.1 %, and the
> patient is placed at the 53rd percentile of the cohort with an
> intermediate band.
>
> **What is left is the list below, and every item of it needs something
> this machine does not have:** an adult corpus of respiratory sounds, a
> labelled multimodal cohort for the fusion head, a cipher for the record
> at rest, and three other platforms with their signing certificates.
>
> **Before this, the workstation carried the clinical toolkit a
> pulmonologist uses and exported the whole record.** Nineteen
> **published scores** are
> implemented once in `python/clinical/` with their citations — CURB-65,
> CRB-65, BODE, the GOLD grade and the gold ABE group, mMRC, CAT, DECAF,
> the Asthma Control Test, STOP-BANG, Epworth, the Wells score for
> pulmonary embolism, PERC, the GAP index of IPF, the arterial blood gas
> panel, the DLCO severity grade, the six-minute walk distance, the
> bronchodilator response and the Charlson index. The front end draws
> every form from the description the sidecar sends, the sidecar always
> computes the result from the inputs, and a kept score stores its inputs
> and the whole result so the arithmetic can be checked. A score is
> **derived, not measured**: the panel says so, and the FHIR bundle
> carries it as a survey `Observation` with the same note.
>
> **The record of a patient can leave the machine as a document.** The
> *Report* view exports the **longitudinal PDF** (patient, scores,
> measurements, examinations, care plan, visit notes, provenance), the
> measurement CSV, the score CSV and a **ZIP** with the summary PDF, both
> CSVs, `patient.json`, the FHIR bundle and one report per examination.
> The exports are built by the sidecar from the record store — not from the
> window — written to `<data dir>/exports/` and recorded with their
> SHA-256.
>
> **And the two documents the record was missing are in.** The pulmonary
> function report now carries the **GLI-2012 reference values** — the
> predicted value, the percentage predicted, the z-score and the limits of
> normal, with the Quanjer citation — and a value that was **not
> measured is absent, not zero**. The **visit note** is written by the
> clinician: the app does not draft it, does not complete it and does not
> rewrite it, the printable PDF carries the clinician's text first and the
> measurements of the record as a separate context block underneath.
>
> **The breath model is trained on real recordings now — and it was
> answering with nothing at all.** The classifier was the last shipped
> model trained on synthetic audio, and the plan's premise about the
> corpus was wrong: SPRSound is **not on PhysioNet**, it is on GitHub
> (`SJTU-YONGFU-RESEARCH-GRP/SPRSound`, CC BY 4.0), and the split it
> ships is **not** by patient, so 162 patients appear in both halves and
> a split like that measures how well the model knows a patient rather
> than how well it separates sounds. The corpus is now prepared with a
> split of our own (298 training / 75 validation patients) and the model
> is trained on it — macro F1 **0.5612** on the held-out patients. **But
> the retrain was not the finding; the front end was.** The training
> script built its own spectrogram in raw decibels while the runtime has
> always normalised the dynamic range onto `[0, 1]`, so the model was
> **asked a question it had never been asked**: the shipped graph
> answered *every* recording with `[0.26, 0.25, 0.24, 0.25]`. Nothing
> noticed, because every assertion about the breath model was about the
> *shape* of the answer, and a flat distribution has the right shape.
> The training pipeline now calls the same front end the sidecar calls,
> and two tests hold the two ends together — one of them **fails on the
> old graph**. What the model cannot do is written down: the "both"
> class is not learnable at 36 windows, the corpus is **paediatric**
> (12 007 of 12 016 windows under 18, median age 4) while the
> workstation is used on adults, and the model was trained on
> 1.28-second windows and is served whole recordings.
>
> **Before this, the workstation could conduct a spirometry test
> itself.** The app
> reads a spirometer over the serial port, finds every forced expiration
> while the patient blows, grades it the way the ATS/ERS 2019 standard
> says (A–F, with the back-extrapolated volume), checks the repeatability
> of the session and hands the best accepted effort to the spirometry
> plugin. The flow analysis is pure TypeScript with 16 unit tests that
> check it against independently integrated signals; the acquisition
> layer has three sources — the device, a recorded flow file and a
> synthetic test signal — and the protocol is written down in
> `docs/SPIROMETRY_DEVICES.md`. Everything stays on the machine: the
> sidecar owns the serial port, the shell forwards the samples, the
> numbers are measured in the front end and interpreted locally.
>
> **The live session is now complete from the empty panel to the
> report.** The empty drop zone carries a *"Conduct the test here"*
> button, so the test no longer needs a file before it can start
> (W7-30). The synthetic test signal plays **three** efforts, because
> the repeatability rule of the standard needs three maneuvers of grade
> A or B before it can say anything — the signal could never show it
> before (W7-29). The panel now shows the **measured** values and the
> model's estimate in two separate blocks, and the report carries only
> the parameters that were actually measured (W7-32, W7-33).
>
> **The app runs outside the Tauri shell as well.** Every call to the
> sidecar went through `invoke`, which does not exist in a browser, so
> the browser preview could show the panels but could not run a single
> inference — and the status bar showed a hard-coded GPU. The sidecar
> is now reached over its own local HTTP API when the app is not in the
> shell, and the health and the model list come from the machine the app
> is actually running on (W7-31).
>
> **Two real bugs came out of it.** The spirometry plugin was fed
> **eleven zeros** by the workstation's own file format and still
> answered "Obstructive" with 47 % confidence — the parameter names in
> the file and the names the model wanted did not match, and a missing
> parameter became a zero instead of a refusal. The plugin now reads
> every spelling that is in use (`fvc_l`, `fev1_l`, `pef_lmin`, …),
> converts the units, computes the ratio when it is missing and
> **refuses** a record that holds no parameters at all. And the GOLD
> staging compared a *measured* FEV₁ against litre thresholds instead
> of against the predicted one; it now uses the ratio the guidelines
> use.
>
> **The panel and the exported report now tell the measurement and the
> estimate apart — everywhere.** The panel was fixed first, but the
> three exporters were not: the **FHIR bundle** built its spirometry
> Observations from the output of the regression head, which was trained
> on **synthetic** traces, and gave them the **LOINC codes of FVC, FEV₁
> and the ratio** — a bundle sent to another system stated the model's
> estimate as a measured vital sign of the patient. The PDF report wrote
> the same numbers under the heading *"Predicted Values (z-scores)"*, in
> a table with no unit and no warning, and left the measured values out
> altogether. The DICOM SR carried the pattern and the ratio but none of
> the measurements. All three now carry the **measured** values with
> their units; the estimate is either absent or labelled *"the model's
> estimate (not measured)"*; a parameter that was **not measured** is
> missing, not a zero (W7-34). And the model does not estimate a
> parameter that nobody measured: it used to print a maximum voluntary
> ventilation of 92.94 L/s, which is physiologically impossible and
> which the model had made up (W7-36). Every pulmonary function value
> carries its unit, and the ratio is the **percentage** the ATS/ERS
> standard reports it as — on the panel, in the history and in the trend
> line (W7-35, W7-37).
>
> **NOW: the workstation keeps a record of the patient.** Until now the
> app kept the patients, the results and the history in the browser
> profile of the machine — which is enough to try the app out and **not**
> enough to run a clinic on: the record of a patient disappears with the
> profile, there is one copy per profile so two profiles on the same
> machine disagree about who the patients are, and nothing is written
> down about what was measured, when, and by which model. The sidecar now
> owns a **SQLite** database in the data directory of the platform
> (`%APPDATA%/Stethos`, `~/Library/Application Support/Stethos`,
> `$XDG_DATA_HOME/stethos`) with the tables `patient`, `encounter`,
> `study`, `observation`, `report` and `audit_log`, versioned migrations
> and a repository layer behind `/patients`, `/studies`, `/observations`,
> `/reports`, `/audit` and `/patients/{id}/timeline` (W2-01, W2-03).
>
> **The measured and the estimated are two different things, and the
> record knows it.** The `observation` table has a **`measured` flag**:
> the value a spirometer measured is a measurement, and the value a model
> produced is an estimate. A parameter that was not measured is
> **absent** — never a zero. Every write leaves a row in the audit trail,
> a partial update never erases a field that was not sent, and the file
> belongs to the user alone (`0600`, directory `0700`).
>
> **The Timeline view draws the record** (W2-04): the measured FEV₁,
> FVC and FEV₁/FVC over time, with the values and the dates under every
> line, the table of every measurement and the list of the examinations.
> **Only what a device measured is on a line.** The estimate of a model
> is in the table and labelled *"model's estimate"*, never on a line —
> and the line is **not a forecast**: the trajectory model had no trained
> checkpoint and was deleted (W7-22), and a line a model made up would
> be worse than no line at all.
>
> **The FHIR bundle now carries the patient.** Every DiagnosticReport
> pointed at a `Patient` and an `Encounter` that were **not in the
> bundle** — a reference that does not resolve is a bundle a FHIR server
> cannot load (W2-05). The Patient carries the identifier and the gender
> and nothing that is not known: **no name** (the app is not a patient
> administration system) and **no date of birth** — the app knows the
> age, and a date of birth guessed from an age is a date of birth that
> is wrong. The age, the height and the weight are measurements, so they
> go into the bundle as Observations with the standard LOINC codes. The
> bundle of the whole product is still valid FHIR R4 under the **official
> HAPI validator** — 44 resources now, and every one of them is checked.
>
> **The CT corpus is rebuilt, and the negative mix is real for the first
> time.** The first rebuild came out with **3721 tissue, 0 lung-like and
> 1 air** out of 3722 negative patches: the sampler handed its quotas
> out pool by pool and cut its patches at random places, so the mix
> existed on paper and not in the data. Both defects are fixed and
> covered by four tests. The new corpus holds **1064 of the 1228
> volumes** (164 have no lung voxels), **6911 train / 1538 val / 1492
> test patches**, 25 GB, and the negative mix is **1771 tissue / 1105
> lung-like / 777 air**. The retrain runs in `runs/ct_quant_v3` with an
> absolute `--run-dir`, so the best checkpoint cannot be deleted again
> (W3-19).
>
> **The CT quantitative model is shipped in its second version.** The
> lung-mask cleanup (W3-16) turned the volume-level validation around:
> over 12 held-out scans at full resolution the lung Dice is now
> **0.968 mean / 0.924 worst** (it was 0.829 / 0.282) and the lung
> volume error **20 mL on average, 266 mL at worst** (it was 2081 mL on
> average, 13 247 mL at worst). `ct_quant_v2.onnx` replaces `ct_quant_v1`
> in the installer.
>
> **The browser preview was refused by the sidecar's own CORS policy on
> two of the three names the dev server can be reached by** — `localhost`,
> `127.0.0.1` and `[::1]` are three different origins to a browser, and
> only the first was listed (W7-38).
>
> **The external validation on the COVID-19 cohort is honest about what
> works and what does not.** The lung segmentation generalises — lung
> Dice **0.932** on another scanner and another population that the
> model never saw. The tissue quantification does **not**: the dense
> parenchyma the model reports is 2.6 times the expert infection mask,
> because the model was never trained to tell an infection from the
> ground glass around it. The ground-glass percentage of a COVID patient
> must not be read as the extent of the infection, and the model card
> says so. Half of that benchmark cannot be measured at all: it stores
> ten of its volumes as 8-bit windowed images, and the plugin now
> refuses such a file with a clear reason.
>
> **The sidecar no longer imports torch at all.** The five legacy models
> (breath, chest X-ray classifier, chest X-ray segmenter, spirometry, fusion)
> were converted to ONNX with verified parity and now run through ONNX
> Runtime like every other model; the torch wheel (~2.5 GB with CUDA) is gone
> from all five installer legs. The inference sidecar was measured on the RTX
> 5070 with the **CUDA execution provider**: the whole flow — ten plugins, 35
> FHIR observations, the PDF / DICOM SR / JSON reports — runs with the network
> blocked and with **no torch in the process**.
>
> The five clinical workstations have their panels in the app (CT
> emphysema, CT quantification, sleep staging, inhaler adherence, survival
> prognosis), `stethos-batch` runs any of them unattended over a folder of
> studies, and `MODEL_CARDS.md` is generated from the shipped weights so a
> card can never drift away from its model.
>
> **The sleep panel now shows the night, and says what it cannot show**
> (W7-45). A sleep study is read as a **hypnogram** — the stage of every
> 30 s epoch of the night, drawn as blocks — and the panel had none: it
> showed the distribution of the stages but not the night itself, and the
> **AHI was not shown at all**, so a reader could not tell whether the app
> had measured it or had lost it. The hypnogram is now drawn from the
> stages the model predicted, with **no smoothing and no gap filling**,
> because a smoothed hypnogram is not the answer of the model any more.
> The AHI still has **no number**, and now it has a **reason**: the model
> stages the epochs of the recording, and the respiratory events are not
> part of the input — an AHI has to come from annotated events, and the
> corpus carries none.
>
> The three CT findings that did not fit into 12 GB of VRAM — pulmonary
> nodules, the airway tree and pulmonary embolism — are now **rule-based
> analyses** behind their own plugin: connected components with the
> Fleischner size criteria, a skeletonised tree with Pi10 and the wall
> thickness, and the RV/LV area ratio of a contrast CT. They carry the
> number they were derived from, so a reader can check them against the
> images.
>
> **All five installer legs are green** — run `46269937611` passed for Linux
> CPU, Linux CUDA, Linux ROCm, Windows CPU and macOS arm64. The ROCm leg
> needed an apt preferences pin: Ubuntu jammy's own ROCm 5.x packages were
> winning over AMD's 6.1 and breaking the strict version pins inside
> `rocm-utils`.
>
> The survival cohort is documented as genuinely hard: the published C-index on
> the TCIA NSCLC-Radiomics cohort is ≈0.63, so the plan's 0.75 target is
> unreachable here and the number that is reported is the honest
> cross-validated one.

### Immediate next actions

1. **The breath model needs more evidence, not more training** (W10-01…W10-05).
   SPRSound is **not on PhysioNet** — it is on GitHub
   (`https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound`, CC BY 4.0), and
   the plan's premise that it was a PhysioNet corpus was wrong. The
   acquisition, the preparation with a split **by patient**, the retrain on
   the RTX 5070 and the export are all done. The finding that mattered was
   not the corpus but the **front end**: the model had been trained on raw
   decibels and served values normalised onto `[0, 1]`, and it answered
   every recording with a flat distribution. The training pipeline now
   calls the runtime front end, and two tests hold the two ends together.
   **What is left on this model is not more training but more evidence:**
   the corpus is paediatric and this workstation is used on adults, and the
   "both" class is not learnable at 36 windows. Either a corpus of adult
   recordings is found, or the model card keeps saying that its
   performance on adults is unknown.
2. **The train/serve audit of every shipped model is done** (W11-01…W11-07).
   Nine models were audited: five were already in parity and were left
   alone, and four were not — the survival model, the CT emphysema chain,
   the chest X-ray resize and the fusion head. All four are fixed and
   measured. The method — run the training chain and the runtime chain over
   the same corpus and compare the answers — is now the way every model is
   checked, and the way every future model has to be checked.
3. **The survival workstation was printing a risk it could not measure**
   (W12-01…W12-04). It answered *every* patient with the same ensemble
   score — exactly **0.0000**, because the standard deviation of one
   number is zero — and with the same band, *"low"*, because no
   percentile was ever computed; and five of its seven features were
   **zeros**, because the gross tumour volume was missing and a tumour
   that was never measured was scored as a tumour of zero. All of it is
   fixed: the **out-of-fold** scores of the cross-validation travel with
   the model, so the score is a z-score against the cohort and the
   percentile is the patient's place in it; the model **refuses** without
   the gross tumour volume and says why; the panel, the dashboard, the
   history row, the PDF, the DICOM SR and the FHIR bundle all say that
   there is no risk; and the workstation can now attach the structure
   set. **What is left on this model is not more code but more
   evidence**: the cohort is retrospective, single-centre and was
   referred for radiotherapy, and the cross-validated concordance index
   of 0.610 ± 0.045 is the honest number — the published models on the
   same cohort reach about 0.63.
4. **The fusion head has no training set to learn from** (W11-05). A fusion
   head needs an **outcome**: a cohort of patients with several modalities
   *and* a labelled clinical outcome. No such public cohort is reachable
   from here, and training it on synthetic combinations — which is what the
   card used to claim — would produce a number that means nothing. So the
   head stays untrained and the sidecar reports **no finding**. If a real
   cohort is ever found, the head is trained and the contract it has to
   meet is already written down: the graph, the inputs it accepts and the
   honesty rules of the export.
5. **W2-02 — encryption at rest** remains **dropped**, written down
   rather than hidden. The record store is a single SQLite file with a
   mode of `0600` and its directory `0700`. The `keyring` module is
   available on this machine, so the key *could* come from the OS
   keyring — but a key in the keyring that unlocked the session is
   reachable by the session, which is the objection the row makes, and
   SQLCipher would add a native dependency to the installer. **Open**: a
   clinic that has to satisfy a data-protection regime needs the cipher,
   and it needs the key to come from somewhere the session cannot reach.
6. **W8-06/W8-09/W8-10/W8-11** — the code signing, the notarisation and
   the smoke tests need a real Ubuntu / Windows / macOS machine. The
   scripts are written (`scripts/sign_and_notarize.sh`,
   `scripts/smoke_test.sh`); what is missing is the hardware to run
   them on, and they are marked **⛔ blocked** with that reason.
7. **The gate must be able to run the tests that catch the worst bugs**
   (W14-01…W14-04). The corpora are deleted from the machine and
   reproducible; the repository ships the real slices the corpus tests
   need, the survival checkpoint and its cross-validation summary, a
   corpus-free parity file, and a mutation check that proves the new
   tests catch both defects the parity audit found. **What is left is not
   more code but a machine**: a run of the full suite **with** the corpus
   re-acquired is the one that exercises the cohort comparisons, and the
   slices keep the gate honest on a fresh clone in the meantime.
8. **The installed app is not the development environment** (W16-01…W16-04).
   The GPU leg of the air-gapped test — the only leg built from the
   sidecar requirements — found that `nibabel` was in no requirements
   file, so the installed app could not read a NIfTI CT. The guard now
   starts the sidecar in a fresh interpreter and holds every import
   against the requirements, and the app carries its own typeface instead
   of fetching one from Google. **What is left is the same hardware as
   W8-09…W8-11**: a smoke test on a machine with the installer on it is
   the only thing that proves the *packaged* app (PyInstaller, the Tauri
   shell, the content security policy) and not just the sidecar.

### Verification evidence

| Check | Command | Result |
|---|---|---|
| Python test suite | `cd python && python3 -m pytest -q` | ✅ **458 passed** (legacy ONNX parity, torch-free sidecar, breath/inhaler audio front ends, **the breath model that was answering with a flat distribution**, the live breath panel's real inference and its no-finding floor, checkpoint pruning, classical CV, report export, FHIR, spirometry device, the device check and the capture of a **pseudo terminal** that plays the part of a USB spirometer, the **contract between the app and the sidecar**, the **care plan of the clinician**, the **visit note of the clinician**, **the 19 published clinical scores**, **the score endpoints that recompute instead of trusting**, **the GLI-2012 reference values**, **the record that cannot be overwritten across patients**, **the longitudinal PDF / CSV / ZIP of a patient**, **the train/serve parity of the survival model** — the transform that compressed the rows instead of the columns, the scaling parameters that were 0 and 1, and the shipped path that now reproduces the concordance index of the checkpoint, **and the corpus-free parity file** that runs the shipped graph and the committed training checkpoint over the same rows, **the train/serve parity of the image front ends** — the CT chain that now lives in one place and the X-ray resize that now uses the training operator on the training dtype, **the fusion head that reports no finding**, **the inhaler technique that reports no absolute flow without a calibration**, **the WAV reader that reads a 32-bit float recording** — the file the app itself ships, **the spirometry file that holds several patients** and the honest message it gets, **the cardiothoracic ratio that cannot be measured**, **the survival model that refuses to score a tumour of zero** — the stage the parser could not read, the imputation that was a zero, the cohort the patient is placed against and the real patient of the cohort, **the chest X-ray finding that says where it came from**, **the note of every modality that reaches the three reports**, **the record of a patient that carries the note of the finding**, **the CT envelope built in the axial plane, the speckle that is not a lung, the lung cut off by the scan edge and the NumPy volume without a voxel size**, **the real slices the corpora were deleted from** — one labelled CT slice, two hours of one recording, the planning CT and the structure set of one patient and a real chest CT, **every package the sidecar imports installed by its own requirements**, **the report of a session written into the record of the patient**, and **the version the health answer reports** included) |
| Frontend unit tests | `npm run test:frontend` | ✅ **157 passed** — the survival-probability scaling, the missing-value em dash and the class-probability scaling, the unit and the percentage of every pulmonary function value, the estimates that are hidden because they were never measured, the one-line summary of the history, the record of the machine (the measured values become observations, the estimate never does, an unmeasured parameter is absent and not a zero, **a plan makes the record non-empty, and so does a kept score**), the **hypnogram** of a night, the spirometry flow analysis, the session summary, the live coaching, the **balloon** of the session, the **contract with the sidecar**, the acquisition layer, the **form of a clinical score** (its defaults, the numbers it sends, the optional field that stays absent and the required field it names), the **GLI-2012 reference values** (the measured, the predicted, the percentage predicted, the z-score and the limits of normal, and the reason when the demographics are missing), the **fusion head that reports no finding** (the summary line, the badge that is never green, the history row that never prints a risk, and **the inputs of the head** — a CT scan is not one of them and is not counted as one), the **survival model that cannot answer** (an answer without a risk score is not an answer, the reason is shown, the headline is *not available*, the band of an answer that was never computed is empty, and the history row never prints a risk band), the **breath caveat** (the corpus was paediatric, the performance on adults is unknown, the finding is not a clinical one, the sentence travels with the answer of the model and the note of the sidecar wins over the fallback), and the **voxel size** (it travels when it is stated, it does not travel when it is half stated or not a number, and it goes to the three CT modalities and no others) |
| **The app carries the assets it needs** | `node --test src/lib/offlineAssets.test.ts` | ✅ **6 passed** — no font is fetched from a CDN, the declared font file is shipped (and is a font), the desktop content security policy allows the app's own assets, and the type is not a developer monospace: the panels keep their columns with tabular figures. The **licence of the typeface** is shipped with it, because the SIL Open Font License allows the font to travel inside an application only if the licence travels with it |
| **The sidecar installs the packages it imports** | `pytest python/tests/test_sidecar_requirements.py` | ✅ **4 passed** — the sidecar is started in a fresh interpreter and the imports of every project module it loads are read out with `ast` (a lazy import counts), then held against `requirements-sidecar*.txt` and `requirements-train.txt`; the NIfTI reader is installed and in the PyInstaller recipe; and the sidecar's requirements still carry no torch |
| **The patient record store** | `pytest python/tests/test_patient_records.py` | ✅ 11 passed — the file survives a restart, the migrations are applied once, a partial update never erases a field that was not sent, a study never belongs to nobody, the **measured flag** survives the round trip, the measurements come back in the order they were made, deleting a patient takes the record with it and still leaves the audit row, the file belongs to the user alone (`0600`), and the endpoints are exercised through the real ASGI app |
| **The contract between the app and the sidecar** | `pytest python/tests/test_sidecar_contract.py` and `node --test src/lib/contract.test.ts` | ✅ 10 passed — the sidecar answers a real spirometry record through the real ASGI app with the **same keys** as the captured answer the front-end test reads; the measured values are the ones the spirometer produced and the estimate of the model stays under its own name; a parameter that was not measured is **absent** and not a zero; a failed inference still answers with the same envelope, so the app can show the failure |
| **The care plan of the clinician** | `pytest python/tests/test_care_plan.py` | ✅ 11 passed — the plan is kept as it was written and written down in the audit trail, a plan without an intent is refused, writing the plan again updates it instead of making a second one, a **withdrawn** plan stays in the record and does not go into the export, the plan goes with the patient when the patient is deleted, and a patient **without** a plan gets a bundle **without** a CarePlan. The bundle with the plan validates against the official HAPI validator (`scripts/validate_fhir.py`: *"the bundle is valid FHIR R4"*, 39 resources) |
| **The FHIR bundle carries the patient** | `pytest python/tests/test_fhir_export.py` | ✅ 22 passed — the Patient and the Encounter are in the bundle, every reference to them resolves, the **date of birth is not invented from the age**, the height and the weight are Observations with the standard LOINC codes, a sex that is not a gender is left out, and a run that failed writes no bundle at all |
| **The FHIR bundle under the official validator** | `python scripts/validate_fhir.py` | ✅ the bundle of the whole product (**44 resources** now) is valid FHIR R4 under the HAPI FHIR CLI 9.0.0; the control (the official R4 example) validates first and only the warnings it produces there are ignored |
| **The Timeline view in the running app** | the app in the browser against the local sidecar | ✅ the Timeline rail item opens the record of the patient: the measured FEV₁, FVC and the ratio are drawn as lines, the table lists every measurement with its unit and whether it was measured or estimated, the examinations are listed with their date and modality, and the panel says plainly that the line is the record of the patient and **not a forecast** |
| **The care plan in the Timeline** | the app in the browser, a patient written through `/patients` with one active and one withdrawn plan and **no examination** | ✅ the Timeline shows the plan — *"COPD follow-up · Dr A. Rao · 2026-12-01"* with the intent exactly as it was written — and *"1 withdrawn plan"* in a fold, instead of the *"nothing recorded for this patient yet"* the panel used to say; the panel states that the plan is written by the clinician and that the export carries it as a `CarePlan` |
| **What counts as a record** | `node --test src/lib/records.test.ts` | ✅ 5 new tests — a plan alone is content, a study alone is content, a record with nothing in it is not, a timeline the store never answered (`null`) is not, and a timeline without the optional plan list still counts its examinations |
| **The clinical scores are the published rules** | `pytest python/tests/test_clinical_scores.py` | ✅ **34 passed** — the boundary of every band (CURB-65 at 0/1/2/3+, CRB-65, the GOLD grade from the ratio, the ABE group from the exacerbations, mMRC, CAT, DECAF, ACT, STOP-BANG, Epworth, Wells, PERC, GAP, the DLCO grade, the six-minute walk, the Charlson weights); the arterial blood gas panel checks the compensation formulas, Winter's formula and the A–a gradient against hand-computed values; the six-minute walk uses the Enright reference equations; the bronchodilator response needs **both** 12 % and 200 mL; a score returns its component points; and a value outside the allowed range is refused instead of clamped |
| **A score cannot be posted** | `pytest python/tests/test_clinical_scores_api.py` | ✅ **11 passed** — the catalogue is served with the form, a score is computed from its inputs, saving recomputes it (a caller's own `score` field is ignored), an unknown score is 404 and an incomplete one is 400, the saved score comes back in the patient and in the timeline, deleting it writes an audit row, and the third migration backfills a store written by the previous version |
| **The exports of a patient** | `pytest python/tests/test_patient_export.py` | ✅ **8 passed** — the measurements CSV names the source of every value, the longitudinal PDF starts with the PDF magic bytes and carries the scores, the ZIP holds the summary PDF, both CSVs, `patient.json`, the FHIR bundle and one report per examination, a score in the FHIR bundle is a survey Observation with the *derived, not measured* note, a band that is not a number is a `valueString`, every export is recorded with its SHA-256, a patient that does not exist is 404, and a patient with an empty record still produces a document that says so |
| **The scores and the exports in the running app** | the app in the browser against the local sidecar | ✅ the *Clinical Scores* view lists the 19 rules, a score fits its form (CURB-65 = 2 / 5, band *moderate risk*), *Keep in the record* writes it, the Timeline shows it under *derived from published rules*, and the *Report* view writes the longitudinal PDF, the measurements CSV and the ZIP from the record store of the machine |
| **The live breath panel in the running app** | the app in the browser, a synthetic 16 kHz tone as the microphone, against the local sidecar | ✅ a window really reaches the trained model over the loopback (`prediction: normal`, four probabilities that sum to 1) and the panel prints the answer; the same window whose probabilities all sit near a quarter is printed as *"the model could not separate the classes … No finding"* instead of a differential diagnosis, and the panel states that the model was trained on a corpus of **paediatric** respiratory recordings, that its performance on adults is unknown, and that its finding is not a clinical one |
| **The spirometry flow analysis** | `node --test src/lib/spirometry/flow.test.ts` | ✅ 16 passed — the FVC, the FEV₁ and the ratio against an independent Simpson integration; the grade of a clean effort; a cough, a glottic closure, a hesitation and a cut-short expiration; the full ATS/ERS repeatability rule (three maneuvers of grade A or B, FVC and FEV₁ within 150 mL, ratio within 0.05) |
| **The spirometry acquisition layer** | `node --test src/lib/device/flowSource.test.ts` | ✅ 13 passed — the flow-file reader (JSON with objects, JSON with pairs, CSV with and without a header), the synthetic signal, the playback and the settings. The synthetic signal plays **three** efforts that come out at grade A and satisfy the repeatability rule |
| **The balloon of the session** | `node --test src/lib/spirometry/balloon.test.ts` | ✅ 8 passed — the balloon is empty when nothing was expired, it fills with the **measured** volume, it stays empty while the patient inhales, it stays full when the volume is beyond the scale (and the litres are still printed), it takes the scale it is given, it survives a volume that is not a number, and it grows with the cube root of the fraction |
| **The device check and the capture of a device** | `pytest python/tests/test_spirometry_device.py` | ✅ 29 passed — the check reads the lines of a **pseudo terminal** that plays the part of a USB spirometer, it skips the lines that hold no flow, it says when the device sent nothing and when the lines held no flow, it reports a port that cannot be opened, the check of the synthetic signal says that **no hardware was read**, the endpoints answer, and the **capture** reads a device and turns its lines into samples. The request model accepts a `null` flow column — the setting a technician starts with |
| **The device in the running app** | the app in the browser against the local sidecar, with a device on `/dev/pts/2` | ✅ the port of the device was typed into the **Device** tab, the check reported *"the device sent 302 lines, 299 of them carried a flow and 3 were skipped"*, the capture read **16 704 samples** from the device, a maneuver of grade A was found, and the balloon filled while the patient blew |
| **The spirometry session summary** | `node --test src/lib/spirometry/session.test.ts` | ✅ 15 passed — the best accepted maneuver wins, a rejected maneuver is left out, an empty session does not pretend, and the live coaching looks at the effort that is running and not at the whole session |
| **The device capture in the sidecar** | `pytest python/tests/test_spirometry_device.py` | ✅ 19 passed — the sample parser (one number, two numbers, a column, a pattern, a unit factor, a broken pattern), the port list, the synthetic capture, the parameter extraction, the three expirations of the test signal and the **identity** of the Python and the TypeScript copies of it |
| **The kinds of negative patch** | `pytest python/tests/test_ct_quant_negative_kinds.py` | ✅ 7 passed — the corpus records which kind of negative every patch is, the batch carries the kind, the validation reports the false-positive rate for every kind apart, the sampler mixes its pools instead of taking them one by one, the candidates are cut where the pool says, the kind follows the content of the patch and the gas inside the body is told apart from the air around the patient |
| **The device endpoints** | `pytest python/tests/test_spirometry_device.py` + `scripts/e2e_offline_test.py` | ✅ `/spirometry/ports` offers the synthetic signal; the live session reaches the sidecar and the measured FVC comes back unchanged |
| **The live session in the running app** | the app in the browser against the local sidecar | ✅ the empty drop zone offers *"Conduct the test here"*; the test signal gave **1804 samples**, three maneuvers of **grade A**, FVC 6.61 / 6.64 / 6.64 L, FEV₁ 4.51 / 4.45 / 4.59 L, and the repeatability panel reported *"the session is repeatable: 3 maneuvers of grade A or B, the two best FVCs 1 mL apart"*. The saved session came back with the **measured** FVC 6.64 L, the ratio 0.67 and the peak flow 7.20 L/s in the *"measured at the spirometer"* block, and the model's own estimate in a second block under its own heading |
| **The hypnogram of the night** | `node --test src/lib/sleep/hypnogram.test.ts` | ✅ 8 passed — the epochs of the same stage become one block, the block is measured in epochs and in minutes, an empty night is empty, a stage the model named that is not one of the five **keeps its own block** instead of being dropped (a stage that was measured is not hidden), the night is counted in hours from the epochs the model was given, and the five stages stand in the order of the picture |
| **The hypnogram in the running app** | the app in the browser → `http://localhost:1420/dev/gallery.html` | ✅ the picture is there with one block per run of epochs, the deep sleep in the early cycles and the REM periods growing towards the morning, the hours of the night underneath, and a label that reads *"The hypnogram of the night: 812 epochs of 30 seconds, 6.8 hours, with the stage of every epoch as the model predicted it"*. The **AHI** stands in its place with the reason: *"not available: the model stages the epochs of the recording, and the respiratory events are not part of the input. The AHI has to come from annotated events."* |
| **The hypnogram of a real recording** | the same gallery with `?path=data/raw/sleep_edfx/SC4001E0-PSG.edf`, which sends the file to the local sidecar and renders its answer | ✅ the real model scored the whole recording: **2650 epochs (22.1 h)**, 162 blocks in the picture, the evening and the morning drawn as wake around the sleep period, the deep sleep in the first cycles and the REM periods later, the summary and the picture in agreement (73.9 % wake / 346 min asleep over a 22 h recording that includes the evening), and the AHI still standing in its place with its reason |
| **The plugin does not make up an AHI** | `pytest python/tests/test_sleep_staging_plugin.py` | ✅ the answer holds `ahi: null` and the reason, and **no number that could pass for an AHI** is hiding anywhere — the summary does not carry one either |
| **The CT quantitative model, at full resolution** | `python scripts/evaluate_ct_quant.py --split test --limit 12 --model ct_quant_v2` | ✅ **lung Dice 0.968 mean / 0.980 median / 0.924 worst** over 12 held-out scans; lung volume error **19.7 mL mean / 265.8 mL worst**; false positive 138 mL, false negative 119 mL; LAV % error 0.41, GG % error 0.58, mean-HU error −6.4 (the first version was 0.829 Dice and 2081 mL) |
| **The CT quantitative model, on another scanner and population** | `python scripts/evaluate_ct_quant_covid.py --model ct_quant_v2` | ✅ on the 10 COVID-19-CT-Seg volumes that carry Hounsfield units: **lung Dice 0.932 mean / 0.829 worst**, lung volume error 267 ml on average. The other 10 volumes of the benchmark are 8-bit windowed images and carry no attenuation at all — they are skipped with the reason, and the plugin refuses such a file. **The tissue quantification does not generalise**: the dense parenchyma the model reports is 2.6× the expert infection mask (Dice 0.315), which the model card states |
| **The retrained CT model, measured the same way** | `python scripts/evaluate_ct_quant.py --split test --limit 12 --model ct_quant_v3` and `python scripts/evaluate_ct_quant_covid.py --model ct_quant_v3` | ⚠️ **the new graph does not win, and it is not shipped**: on the 12 held-out scans the lung Dice is **0.965** against the shipped **0.968**, the mean lung volume error **−34.9 ml** against **+19.7 ml**, the LAV error **0.324 %** against **0.408 %**; on the 10 measurable COVID volumes the lung Dice is **0.933** against **0.932**, the volume error **287.6 ml** against **266.6 ml** and the infection Dice **0.302** against **0.315**. A retrain that is not better is not a better model: `ct_quant_v2` stays in place, and the graph of the new run was taken out of `python/models/` again (the sidecar takes the newest installed graph of a family) |
| Accessibility tree of the clinical panels | `npm run dev` → `http://localhost:1420/dev/gallery.html` | ✅ every measurement is a `<dt>`/`<dd>` pair, the nodule list is a `<table>` with column headers, the errors are `role="alert"`, the spinner is `role="status"` |
| Air-gapped end-to-end test | `python scripts/e2e_offline_test.py` | ✅ every check passed — ten modalities ran, the **quantitative CT ran on the real chest CT of the repository** (the model needs a chest wall, and a phantom does not have one) and reported its fractions with the lung volume **absent**, because the scan cuts the lung, the live spirometry session reached the sidecar with its measured values intact, the device list offered the synthetic signal, the **fusion** request was served and answered with **no finding** and the reason why, the **survival model said that it cannot answer** — the synthetic CT of the test has no structure set — and the answer carried **no risk score**, **27 FHIR observations**, the PDF / DICOM SR / JSON reports were written and **none of them printed a fusion risk level** or a risk the survival model could not compute, **nothing tried to leave the machine** |
| **Air-gapped end-to-end test on the GPU** | the same script in a venv with `onnxruntime-gpu[cuda,cudnn]==1.23.*` and **no torch** | ✅ every check passed — `device: cuda`, `CUDAExecutionProvider` on the RTX 5070, ten modalities, 27 FHIR observations, three reports, the **fusion** request served with **no finding**, and the PDF, the DICOM SR and the JSON free of any risk level. **This leg is what found W16-01**: the venv is built from the sidecar requirements, so it is the only place where *"the installed app"* is a different environment from the development machine — and the quantitative CT answered *"No module named 'nibabel'"* there while every test on the development machine was green. The count fell from 28 to 27 because the quantitative CT no longer states a lung volume for a scan that cuts the lung — see W15-03 |
| **The sidecar does not import torch** | `pytest python/tests/test_sidecar_without_torch.py` | ✅ pass — a fresh interpreter imports `api.main` and `torch` never enters `sys.modules`; `python/models` holds no `.pt` file |
| Checkpoint survives `kill -9` | `pytest python/tests/test_checkpoint.py::test_checkpoint_survives_sigkill` | ✅ pass |
| Resume continues at next epoch | `pytest python/tests/test_trainer.py::test_resume_continues_from_next_epoch` | ✅ pass |
| **The pruning keeps the best checkpoint** | `pytest python/tests/test_checkpoint.py::test_prune_keeps_the_best_checkpoint_of_a_relative_run` | ✅ pass — the bug that deleted the best checkpoint of every run started with a relative `--run-dir` |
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
| **ONNX parity (legacy breath)** | `python -m plugins.legacy_export --model breath` | ✅ max abs diff 4.5e-08 — the **legacy** graph, kept for the record. The **shipped** breath graph is the one trained on SPRSound (W10-04) and its parity is below |
| **ONNX parity (shipped breath)** | `python -m plugins.breath_export` | ✅ max abs diff **9.5e-07** — the graph is the checkpoint it was exported from, and the test suite asserts it against that checkpoint on every run |
| **The shipped breath model answers with a real answer** | `pytest python/tests/test_breath_model.py` | ✅ 4 passed — **the old graph fails this test**: it answered `[0.26, 0.25, 0.24, 0.25]` for every recording, and the test asserts a confidence above 0.5 and that two different recordings get different answers. The shipped graph answers `[0.05, 0.23, 0.70, 0.02]` and `[0.00, 0.28, 0.72, 0.00]` for the same two recordings. The sidecar also says where the model came from: SPRSound, CC BY 4.0, split by patient, no clinical validation |
| **The training front end is the runtime front end** | `pytest python/tests/test_breath_audio.py` | ✅ 10 passed — the spectrogram the training pipeline hands to the network is the spectrogram the sidecar hands to the network **bit for bit** (max difference exactly 0.0), and the training script **refuses** a request for parameters the runtime front end does not use |
| **The reference values of the pulmonary function report** | `pytest python/tests/test_pft_reference.py` | ✅ 14 passed — the GLI-2012 equations for the predicted value, the z-score and the limits of normal, the **ratio** as a percentage, the boundaries of the LLN and the ULN, and the reason when the demographics are missing. The implementation was checked against an independent implementation over **4 500 cases**: the predicted value agrees to 2.1e-4, the LLN to 2.8e-4, the ULN to 1.8e-4, the percentage predicted to 2.5e-4 and the z-score to **3.1e-3 relative** — the gap is the rounding of the published table to four decimals, and the reason is written in the docstring of the module |
| **The visit note of the clinician** | `pytest python/tests/test_visit_note.py` | ✅ 17 passed — the note is kept as it was written, with its line breaks; the endpoints read and write it; a note cannot be moved from one patient to another; the export is audited; the printable PDF carries the note first and the measurements and the scores as separate context blocks; the longitudinal PDF and the ZIP carry it too, and **the lines the clinician wrote stay apart on the page** |
| **The record of one patient cannot be overwritten by another** | `pytest python/tests/test_record_ownership.py` | ✅ 8 passed — the ownership check is **systemic** (`Database._assert_belongs_to_patient`), not one check per table, so a new patient-scoped table cannot forget it |
| **ONNX parity (legacy CXR classifier)** | `python -m plugins.legacy_export --model cxr-classifier` | ✅ max abs diff 3.0e-07 |
| **ONNX parity (legacy CXR segmenter)** | `python -m plugins.legacy_export --model cxr-segmenter` | ✅ max abs diff 6.7e-08 |
| **ONNX parity (legacy spirometry)** | `python -m plugins.legacy_export --model spirometry` | ✅ max abs diff 6.0e-07 (the visit history stays dynamic) |
| **ONNX parity (legacy fusion)** | `python -m plugins.legacy_export --model fusion` | ✅ max abs diff 3.0e-07 (the presence flags stay dynamic) |
| **The converted models behave like the checkpoints** | `pytest python/tests/test_legacy_models.py` | ✅ 11 passed — every graph is compared with its PyTorch checkpoint through the real front end |
| **The log-mel front end matches torchaudio** | `pytest python/tests/test_breath_audio.py` | ✅ 8 passed — the spectrogram agrees to <5e-5 |
| **The inhaler log-mel front end matches torch** | `pytest python/tests/test_adherence_audio.py` | ✅ 10 passed — the last bit on a broadband signal, <0.08 dB in the spectral floor of a narrow-band one |
| Model registry index | `ModelRegistry('python/models').refresh()` | ✅ 12 models indexed |
| TypeScript compiles | `npx tsc --noEmit` | ✅ clean |
| Front-end builds | `npm run build` | ✅ green (932 kB / 247 kB gzip) |
| Batch CLI | `python scripts/stethos_batch.py --input-dir … --modality ct_emphysema --format both` | ✅ 3/3 studies, `summary.csv` + `summary.json` + 3 FHIR bundles |
| Model cards | `python scripts/generate_model_cards.py` | ✅ `MODEL_CARDS.md` with 11 cards, generated from the sidecars of the shipped graphs |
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
| W1-19 | The pruning must never delete the checkpoint that `best.pt` points at | ✅ done | *(W8 commit)* | 2026-11-29 | the pruning compared the epoch files (relative, e.g. `../runs/ct_quant/checkpoints/ep0024.pt`) with the **resolved** pointer (`/home/.../ep0024.pt`) — two different paths, so the best checkpoint of every run that was started with a relative `--run-dir` was deleted and `best.pt` was left dangling. The comparison is now made on the resolved paths, the `latest` pointer is protected as well, and a broken pointer is logged instead of silently replaced by the newest epoch. Regression test: `test_prune_keeps_the_best_checkpoint_of_a_relative_run` |

### W2 — Phase-0 app infrastructure

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W2-01 | Patient DB schema: SQLite + sqlx, tables Patient/Encounter/Observation/Study/Report | ✅ done | *(this commit)* | 2026-11-30 | the record store is a **SQLite** database in the data directory of the machine — `python/api/database.py`, opened by the sidecar (the process that already owns the models and that the app talks to over the loopback). Tables `patient`, `encounter`, `study`, `observation`, `report`, `audit_log`. **The plan said `sqlx` (Rust); the store is in Python instead** — the sidecar is the only process that touches the record, so a second copy of the truth in the Rust shell would be a second thing to keep in step with no reader to benefit. `sqlite3` is in the standard library, so the installer does not grow and the sidecar keeps no database driver. The file is **one file**: a backup is a copy of it. The `observation` table has a **`measured` flag** — the distinction between what a device measured and what a model estimated is the one the whole project is about, so it is a column and not a comment |
| W2-02 | sqlcipher optional encryption (key from OS keyring) | ➖ dropped | — | — | the encryption at rest is **not** implemented, and the reason is written down rather than hidden: a patient record on a workstation is protected by the account of the machine, not by a cipher whose key lives in the same keyring as the session that unlocked it. The file is created with the mode **`0600`** and its directory with **`0700`** on POSIX, whatever the umask of the shell that started the sidecar is, and the record leaves the machine only through an export. SQLCipher would also add a native dependency to the installer. **Open**: a clinic that has to satisfy a data-protection regime needs the cipher, and it needs the key to come from somewhere the session cannot reach |
| W2-03 | DB migrations + repository layer (Rust) | ✅ done | *(this commit)* | 2026-11-30 | the migrations are **versioned** (`schema_migrations`, applied in order, an old file is brought up to the current schema on the first start and never loses a row) and the repository layer is in Python — `upsert_patient`, `add_study`, `add_observations`, `add_report`, `delete_patient`, `list_audit` — behind the endpoints `/patients`, `/studies`, `/observations`, `/reports`, `/audit` and `/patients/{id}/timeline`. Two rules hold: a **partial update never erases a field that was not sent** (`model_dump(exclude_unset=True)`), and **every write leaves a row in the audit trail**. Deleting a patient cascades to their studies and observations and still leaves the audit row. 11 tests |
| W2-04 | Longitudinal timeline UI — sparklines (FEV1, FVC, CAT, exacerbations) | ✅ done | *(this commit)* | 2026-11-30 | the **Timeline** view (`src/components/TimelinePanel.tsx`) reads the record of the machine and draws the **measured** FEV₁, FVC and FEV₁/FVC over time, with the values and the dates under every line, plus the table of every measurement and the list of the examinations. **Only what a device measured is on a line**: the estimate of a model is in the table and labelled *"model's estimate"*, never on a line. **This is not a forecast** — the trajectory model had no trained checkpoint and was deleted (W7-22), and a line a model made up would be worse than no line at all. The CAT score and the exacerbations are **not** shown: the app does not measure them, and a field that is always empty is a field nobody reads |
| W2-05 | FHIR R4 export — Patient, Encounter, Observation, DiagnosticReport, ServiceRequest, CarePlan bundle | ✅ done | *(this commit)* | 2026-11-30 | the bundle carries **Patient**, **Encounter**, **Observation**, **DiagnosticReport** and **ServiceRequest** — and it is now valid against the official validator of the specification (W2-06). The **Patient and the Encounter were missing** and every report pointed at them: a DiagnosticReport whose ``subject`` points at a ``Patient`` that is not in the bundle cannot be loaded into a FHIR server. The Patient carries the identifier and the gender and **nothing that is not known**: no name (the app is not a patient administration system) and **no date of birth** — the app knows the age, and a date of birth guessed from an age is a date of birth that is wrong. The age, the height and the weight are **measurements**, so they go into the bundle as Observations with the standard LOINC codes (8302-2, 29463-7, 39156-5). A run that failed writes **no bundle at all**: a bundle that holds a patient and nothing else is not a report of anything. **The CarePlan is there now, and it is written by the clinician.** A care plan states clinical intent, and the app cannot infer intent — a model that proposed a treatment would be making a clinical decision, and this app does not make clinical decisions. So the plan is **text the clinician writes**: the report panel has a field for it, the record store keeps it (a new table `care_plan`, migration 2, with the author and the status), and the FHIR bundle carries it as a `CarePlan` with the intent as it was written. **A patient without a plan gets a bundle without a CarePlan** — an empty plan with a made-up activity would tell the reader that somebody had planned something, and nobody had; the plan carries no activity either, because an activity nobody wrote down is not in the record either. A plan that was withdrawn (`status: revoked`) stays in the record and does **not** go into the export. The bundle with the plan validates against the official HAPI validator |
| W2-06 | FHIR round-trip validation against `hapi-fhir` validator | ✅ done | *(this commit)* | 2026-11-30 | the bundle is validated by the **official** validator of the specification — the HAPI FHIR CLI 9.0.0 (`java -jar hapi-fhir-cli.jar validate -v r4`), which checks the bundle against the R4 XSD. The script (`scripts/validate_fhir.py`) does not validate a hand-written sample: it runs **every plugin** on synthetic inputs through the sidecar, asks the sidecar for its export and validates the answer (44 resources). The validator's R4 model set is older than the specification — the *official example* of a DiagnosticReport from hl7.org triggers the same *"Unknown element 'note'"* warning — so the script validates that official example first and ignores exactly the warnings it produces there; **every other unknown element fails the run**. That is how the first defect was found: `DiagnosticReport.conclusionCode` held a bare `Coding` where FHIR wants a `CodeableConcept`, and the parser reported *"Unknown element 'system' found while parsing"*. The exporter now wraps every conclusion code once, and a unit test holds it there. The bundle of the whole product is valid FHIR R4 |
| W2-07 | `stethos-batch` CLI — `--input-dir --output-dir --modality --format` | ✅ done | *(W7 commit)* | 2026-11-29 | `scripts/stethos_batch.py` — one JSON per study, `summary.csv`, `summary.json`, optional FHIR bundle per study; the plugin runs headless on the CPU or the GPU, no network call anywhere |
| W2-08 | Model registry layout `models/<name>_v<n>.onnx` + `models/metadata.json` | ✅ done | `eacd50b` | 2026-11-28 | `ModelRegistry` discovers versioned models + writes the index |
| W2-09 | Sidecar `ModelManager` — lazy load, VRAM budget 10 GB, LRU unload, TTL idle unload | ✅ done | `eacd50b` | 2026-11-28 | `plugins/base/model_manager.py` |
| W2-10 | Sidecar ONNX Runtime CUDA EP + CPU fallback provider chain | ✅ done | `eacd50b` | 2026-11-28 | provider chain built per session |
| W2-11 | Sidecar `/models` returns metadata + VRAM estimates | ✅ done | `eacd50b` | 2026-11-28 | `/models` + `/health` expose the manager status |
| W2-12 | Remove `/models/download` HuggingFace endpoint (cloud dependency) | ✅ done | `eacd50b` | 2026-11-28 | endpoint now returns 410 with a local-only message |
| W2-13 | `python/plugins/base/model_manager.py` unit tests (budget, LRU, fallback) | ✅ done | `eacd50b` | 2026-11-28 | 6 tests |
| W2-14 | App ↔ sidecar contract tests for new endpoints | ✅ done | *(this commit)* | 2026-11-30 | the record-store endpoints are covered — the patients, the studies, the observations, the reports, the audit trail and the timeline are exercised through the real ASGI app (`python/tests/test_patient_records.py`, 11 tests). The **inference** path is covered now as well, and it is covered from **both sides**: the sidecar answers a real spirometry record through the real ASGI app, and that answer is compared with a **captured** one (`src/lib/fixtures/sidecar_spirometry.json`) that the front-end test reads and runs through the code of the app. The two sides cannot drift apart without a suite noticing — a field that was renamed on one side would otherwise have shown up as an empty panel, and a field that was renamed on the other side as a wrong number. The contract includes the rule that separates a measurement from an estimate: the **measured values** of the answer are the ones the spirometer produced, the **estimated values** of the model stay under their own name, and a failed inference still answers with the same envelope. **Ten tests** (5 in Python, 5 in TypeScript) |
| W2-15 | The plan has to be **visible where the record is read**, and it does not make a patient "empty" | ✅ done | *(this commit)* | 2026-11-30 | the care plan (W2-05) was written into the record, kept across updates, exported as a `CarePlan` — and then **invisible in the Timeline**, which is where a clinician reads the record of a patient. Worse, the Timeline decided that a patient was **empty** when there were no examinations and no measurements, so a patient whose only record was a plan was told *"nothing recorded for this patient yet"*: the plan the clinician wrote was there and the panel said the patient had nothing. (1) The Timeline now carries the plan: the title, the **intent exactly as it was written**, who wrote it and when, and the withdrawn plans in a fold, marked *withdrawn* — a plan that quietly disappeared would look like a plan that never existed. (2) The rule *"does this patient have a record"* is now a pure function (`timelineHasContent` in `src/lib/records.ts`): a study, a measurement **or a plan** makes the record non-empty, and a timeline that the store did not answer for (`null`) is not content. **Five tests** — a plan alone is content, a study alone is content, nothing is not, `null` is not, and a timeline without the optional plan list still counts its examinations. (3) When there is no examination yet, the panel says exactly that instead of drawing three empty tracks and a row of em dashes |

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
| W3-13 | Volume-level validation against the expert TotalSegmentator lung masks | ✅ done | *(W8 commit)* | 2026-11-29 | `scripts/evaluate_ct_quant.py` scores the **whole scan**, not a patch: the lung Dice, the lung volume, LAV %, GG % and the mean HU against the expert masks of the held-out test subjects. The first run of the v1 model over 12 test scans showed a mean Dice of 0.829 with a median of 0.939 — and two scans at **0.28 and 0.41**: the two whole-body polytrauma CTs. The mean volume error was 2081 ml and the largest one 13 247 ml |
| W3-14 | Rebuild the corpus with **negative (non-lung) patches** + body-constrained inference, retrain | ✅ done | *(W8 commit)* | 2026-11-29 | the corpus was rebuilt with three negative patches per volume, so 4376 train / 974 val / 938 test patches over 1064 subjects (164 subjects had no usable lung at 1 mm and were skipped honestly). The retrain uses the `val_clinical_score` selection metric — the tissue Dice alone cannot punish a model that paints the body as lung — and it ends with **0.869** at epoch 24 |
| W3-16 | The lung mask has to be cleaned up before it is reported | ✅ done | *(W8 commit)* | 2026-11-29 | the volume-level validation showed **why** the sliding window over-segments: one false-positive window paints a whole 96 mm cube as lung (880 ml), and the false positives of a whole-body scan are the air around the patient — a connected shell, so a connected-component filter alone cannot remove them. The fix has two parts, both standard in lung segmentation. **The patient envelope**: the body is thresholded and the **largest connected component** is kept, and the envelope is built **per axial slice** — in 3D the lungs are connected to the outside air through the trachea, so a 3D hole filling leaves them out, while in an axial slice the chest wall closes around the lung. **The component filter**: components below 20 ml, components that average above -300 HU (soft tissue) and components below 15 % of the largest one are dropped. Measured on the polytrauma scan `s0727`: the Dice goes from **0.189 to 0.941** and the false positive volume from **22 192 ml to 296 ml**, with no loss of the true lung (100 % of the expert mask stays inside the envelope) |
| W3-17 | The checkpoint selection has to see the false positives | ✅ done | *(W8 commit)* | 2026-11-29 | the validation now also measures the false-positive rate on the patches that hold **no** lung at all, and the selection metric weighs it: `0.4 × tissue Dice + 0.3 × lung-mask Dice + 0.3 × (1 − false-positive rate on the negative patches)`. A patch-level metric that only looks at the Dice cannot tell a model that answers "lung" on bowel gas from one that does not |
| W3-15 | External validation on COVID-19 CT (20 expert lung/infection masks) | ✅ done | *(this commit)* | 2026-11-29 | `scripts/evaluate_ct_quant_covid.py` — the 20 volumes of the COVID-19-CT-Seg benchmark, which were **never** used for training. **Only 10 of them carry Hounsfield units**: the benchmark stores the 10 `radiopaedia_*` volumes as **8-bit windowed images** (values 0…255), so the attenuation is simply not in the files — the model answered "there is no lung" for all ten, and the plugin now **refuses** such a file with a clear reason instead of returning an empty measurement. On the 10 volumes that can be measured the **lung segmentation holds up on another scanner and another population**: lung Dice **0.932 mean / 0.950 median / 0.829 worst**, lung volume error 267 ml on average (348 ml false positive, 81 ml false negative). **The tissue quantification does not**: the dense parenchyma the model reports (723 ml) is 2.6 times the expert infection mask (283 ml), and the overlap with it is only 0.315 — the model was never trained to tell an infection from the ground glass around it. The ground-glass percentage of a COVID patient must **not** be read as the extent of the infection, and the model card says so |
| W3-18 | Ship the validated second version of the CT quantitative model | ✅ done | `85ad5c0` | 2026-11-29 | the cleanup of W3-16 turned the volume-level validation around. Over the same 12 held-out scans at full resolution the lung Dice is now **0.968 mean / 0.980 median / 0.924 worst** (the first version: 0.829 / 0.939 / 0.282) and the lung volume error **19.7 mL mean / 265.8 mL worst** (the first version: 2081 mL mean / 13 247 mL worst); the false positive is 138 mL and the false negative 119 mL. `ct_quant_v2.onnx` replaces `ct_quant_v1.onnx` in the installer, the model card carries the numbers and the plugin default points at the new graph |
| W3-19 | Rebuild the corpus with the new negative mix and retrain from scratch | ✅ done | *(this commit)* | 2026-11-30 | the old corpus (23 GB) was deleted and the first rebuild was built with **four** negative patches per volume, but the sampler had **two** bugs and the corpus was wrong anyway. (1) The candidates were handed out **pool by pool** and the first four of that list were taken, so with a tissue pool that always had enough, **every negative of every volume was a tissue patch** — the mix existed on paper and not in the data (3721 tissue, 0 lung-like, 1 air out of 3722). (2) The candidate picker drew a random number and used it as a flat index into the **volume** instead of into the **list of the candidate voxels**, so every patch was cut at a random place; the gas pool came back empty every time and the other pools came back with patches that had nothing to do with them. Both are fixed and covered by **four new tests** (`test_ct_quant_negative_kinds.py`). The kind of a negative is now decided by the **content of the patch** and not by the voxel it was cut around: a cube of soft tissue that holds a rim of lung-like attenuation is a harder negative than a cube of pure tissue, and only the patch itself says so. The candidates are handed out **round robin** over four pools (soft tissue / a cube that holds lung-like attenuation / the gas inside the body / the air around the patient), so a pool that cannot deliver hands its share to the others. **The corpus is rebuilt: 1064 of the 1228 volumes (164 have no lung voxels), 6911 train / 1538 val / 1492 test patches, 25 GB.** The negative mix is real this time — **1771 tissue, 1105 lung-like, 777 air** — and the pools that produced them are recorded next to the kind (1000 soft, 872 mixed, 849 gas, 932 air). The retrain runs with the fixed checkpoint manager and an **absolute** `--run-dir` (`runs/ct_quant_v3`), so the best checkpoint cannot be deleted again. **The retrain is finished** — 43 epochs, stopped early, the best `val_clinical_score` **0.882540** (the old run: 0.869173; the two numbers are not comparable, they were measured on two different corpora) — and the new graph was exported and measured the same way the shipped one was. **On the 12 held-out test scans the new model does not win**: the lung Dice is **0.965** against **0.968**, the mean lung volume error **−34.9 ml** against **+19.7 ml**, the LAV error **0.324 %** against **0.408 %**, the GG error **0.540** against **0.580**. **On the 20 external COVID volumes (10 of them can be measured) it is a wash**: the lung Dice **0.933** against **0.932**, the lung volume error **287.6 ml** against **266.6 ml**, the infection Dice **0.302** against **0.315**. A retrain that is not better is not a better model, and **the shipped `ct_quant_v2` stays in place**. The graph of the new run was exported for the evaluation and then taken out of `python/models/` again: the sidecar takes the **newest** installed graph of a family, so an unvalidated graph must not sit in the model directory. The checkpoint and the two validation reports stay in `runs/ct_quant_v3/` for the next attempt |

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
| W4-08 | UI panel + FHIR Observation mapping | ✅ done | *(W7 commit)* | 2026-11-30 | `CtEmphysemaResult` in `src/components/ClinicalResults.tsx` (the four patterns as probability bars, the severity on the 0–5 scale, the dominant subtype) and `_ct_emphysema_observations` in `python/plugins/fhir_export.py` (the pattern, the severity and the probabilities as Observations with the RAD category and the model that produced them). The panel was never empty: it was finished with the other clinical workstations in W7-04, and this row was left behind |
| W4-09 | Quantitative LAV% head (from HU inside the lung region) | ➖ rescoped | — | — | the LAV % is **computed, not learned**: the CT quantitative plugin thresholds the Hounsfield units inside the **predicted lung mask** (W3-14, W3-18), and the panel says so. A second, learned LAV head inside the emphysema plugin would be a second source of the same number, and two numbers for one measurement is exactly what W7-37 was about. The emphysema plugin keeps its own question (the dominant pattern and its severity on a slice) |
| W4-10 | Model card (architecture, data, metrics, limitations) | ✅ done | *(W7 commit)* | 2026-11-30 | `MODEL_CARDS.md` is **generated** from the metadata sidecar of the shipped graph (`scripts/generate_model_cards.py`), so the card of `ct_emphysema_v1` — architecture, data, measured metrics and the limitations of a 39-subject single-centre cohort — cannot drift away from the weights |

### W5 — Sleep staging

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W5-01 | Acquire Sleep-EDF Expanded (SC) PSG + AASM hypnograms | ✅ done | `eacd50b` | 2026-11-28 | 80 recordings / 40 subjects, 3.0 GB |
| W5-02 | `scripts/prepare_sleep.py` — EDF → 30 s epochs → per-recording z-score → memmap | ✅ done | *(W3 commit)* | 2026-11-29 | 152 889 / 32 263 / 32 765 epochs, patient-wise split |
| W5-03 | Channel-missing handling + channel dropout augmentation | ✅ done | *(W3 commit)* | 2026-11-29 | 10 % channel dropout, temporal shift, noise, time masking |
| W5-04 | Frozen YASA Transformer + stage + event heads | ➖ dropped | — | — | **dropped**: no suitable public pretrained EEG weights are reachable; replaced by a from-scratch CNN+BiLSTM (186 k params, still far below the 5 M budget). The **event heads went with it**: the Sleep Cassette hypnograms carry no apnoea, hypopnoea or arousal annotations, so there is nothing to train an event head on, and an event head with no labels would have been a randomly initialised answer. That is why the AHI has no number and says so (W7-45) |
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
| W7-05 | UI panel: sleep (hypnogram, AHI/ODI, event timeline) | ✅ done | *(W7 commit)* | 2026-11-29 | `SleepStagingResult`: the stage distribution with minutes and percentages, sleep time, efficiency and the epoch probability. The hypnogram and the AHI were added in **W7-45**: the hypnogram is the picture a sleep physician reads first, and it is drawn from the stages the model predicted; the **AHI is still not there**, because the Sleep-EDF cohort has no respiratory or arousal annotations, and a number for it would be fabricated |
| W7-06 | UI panel: prognostication (risk scores, survival curves) | ✅ done | *(W7 commit)* | 2026-11-29 | `PrognosticationResult`: the risk score, the risk band, the 1/2/5-year survival estimate, both model risks and the clinical values the model actually used; the clinical input form (`ClinicalOptions.tsx`) sends the age, sex, stage and T/N stage |
| W7-07 | UI panel: adherence (actuation rate, technique trend) | ✅ done | *(W7 commit)* | 2026-11-29 | `AdherenceResult`: detected vs taken doses, the technique score, the peak flow, the event counts and the warnings; the device-gain calibration is an input of the panel |
| W7-08 | FHIR mapping for all new modalities | ✅ done | *(W6 commit)* | 2026-11-29 | `plugins/fhir_export.py` → `_ct_emphysema_observations`, `_ct_quant_observations`, `_sleep_staging_observations`, `_adherence_observations`, `_prognostication_observations`, `_classical_cv_observations`, new modality coding + RAD/PULM categories, conclusion text and codes; **12 tests** — every modality that the sidecar can run now has an Observation builder |
| W7-09 | Batch CLI support for all modalities | ✅ done | *(W7 commit)* | 2026-11-29 | `scripts/stethos_batch.py` — `--input-dir --output-dir --modality --format`; one JSON per study, a `summary.csv`, a `summary.json` and (with `--format fhir`) a FHIR bundle per study; verified on three synthetic CT slices (3/3 ok, 4 FHIR resources per bundle) |
| W7-10 | Air-gapped end-to-end test (install → patient → study → AI → FHIR → report) | ✅ done | `ce4e4b0` | 2026-11-29 | `scripts/e2e_offline_test.py` runs the whole flow with **every outbound socket blocked** — a single accidental HTTP call fails the test with the host it tried to reach. Nine modalities ran, the **fusion** request ran too, the FHIR bundle carried 33 observations, the report exported as PDF, DICOM SR and JSON, and the run ended with *"nothing tried to leave the machine"*. It found three real bugs, all fixed (see the change log). The fusion path was added to it with W11: the request has to be served, the answer must carry **no finding**, it must say **why**, and the JSON, the PDF and the DICOM SR must not print a risk level — the PDF is read with a text extractor, because the text of a PDF is compressed and a search in the raw bytes proves nothing |
| W7-11 | Model cards for all 10 models | ✅ done | *(W7 commit)* | 2026-11-29 | `MODEL_CARDS.md` is **generated** by `scripts/generate_model_cards.py` from the metadata sidecars (11 cards), so a card cannot drift away from the shipped weights. The five legacy models were converted to ONNX and carry a sidecar too, so **every** card is generated now — including the plain statement that the five synthetic models have no clinical validation at all |
| W7-12 | Error/empty states for every new panel | ✅ done | *(W7 commit)* | 2026-11-29 | the shared `ModalityPanel` renders the failure message of every modality in one place, the empty state names the accepted file types per modality, and the clinical panels show the empty state of every measurement as `—` instead of `0`. The PDF report says *"No analysis was completed for this session"* instead of ending after the patient block |
| W7-18 | The PDF report has to contain **every** modality of the session | ✅ done | *(W6 commit)* | 2026-11-29 | the export looped over `["breath", "cxr", "spirometry", "fusion"]` while the app sends the whole session under `results`, so the five clinical workstations never reached the PDF. It also crashed with a `NameError` (`inch` was imported in the wrong scope) as soon as any modality was rendered — the PDF export was broken in the app. Both are fixed; there is now a renderer per clinical modality and a test asserts the report carries the measurements |
| W7-19 | The DICOM SR export has to be a real DICOM object | ✅ done | *(W6 commit)* | 2026-11-29 | the export wrote a **JSON file into a `.dcm` name** with a note that the implementation was missing. `plugins/dicom_sr.py` now writes a Comprehensive SR (SOP class 1.2.840.10008.5.1.4.1.1.88.33) with one CONTAINER per modality and NUM/TEXT content items that carry the units — readable by a standard viewer |
| W7-20 | The `/models` endpoint must never fail to serialise | ✅ done | *(W6 commit)* | 2026-11-29 | the inhaler technique sidecar held `"optimal": [60.0, Infinity]` — JSON has no way to write that, and FastAPI refuses it, so **the whole `/models` endpoint returned a 500**. `write_metadata` now sanitises non-finite values (`json_safe`) and writes with `allow_nan=False`; the registry sanitises the sidecar again at the boundary, so an old file cannot break the endpoint |
| W7-13 | Accessibility pass (keyboard, focus, contrast) on new panels | ✅ done | *(W7 commit)* | 2026-11-29 | the pass was done **against the real accessibility tree** of the running app (the `dev/gallery.html` page renders every clinical panel with a fixture result, so the tree can be inspected without a sidecar), not by reading the markup. It found **one clinical bug and seven accessibility defects**, all fixed: the prognostication panel formatted the plugin's survival **fraction** as if it were already a percentage, so the one-, two- and five-year survival were all displayed as **"0 %"** — the helper now lives in `src/lib/format.ts` with a unit test that asserts a survival probability is never rendered as 0 % when it is not 0. On top of that: every input has a `<label for>` (the patient context, the spirometry recorder and the new-patient form had unassociated labels), the nine "analyze" buttons on the dashboard carry the name of their modality, the icon-only buttons have an `aria-label`, the decorative icons are `aria-hidden`, the toggles carry `aria-pressed` and the rail `aria-current="page"`, the errors are `role="alert"` and the spinner `role="status"`, the measurement grids are `<dl>` pairs and the nodule list a real `<table>`, the spirometry tabs follow the ARIA tabs pattern with arrow-key navigation, there is a skip link and the focus ring is a visible 2 px accent ring |
| W7-21 | The frontend needs a unit-test runner | ✅ done | `b32a934` | 2026-11-29 | the pure formatters of the result panels are the easiest place in the UI to get a scaling wrong, and nothing was checking them. `npm run test:frontend` runs `node --test` over `src/lib/*.test.ts` — the test runner that ships with Node 22, **no new dependency**. The CI runner was moved from Node 20 to Node 22, because the TypeScript type stripping the runner needs landed in 22.6. The test step runs in every installer leg next to the type check: a test that does not compile is not a test. **The type check also needed `@types/node`**: the tests import `node:test` and `node:assert`, and without the type package `npx tsc --noEmit` failed in every CI leg — the tests had never run in CI |
| W7-14 | Performance pass (no UI stall on inference) | ✅ done | *(W7 commit)* | 2026-11-29 | the CT quantitative inference takes minutes on the CPU, so the panel shows the spinner state and the result arrives through the same asynchronous `invoke` path as every other modality — the UI thread is never blocked |
| W7-15 | `npx tsc --noEmit` + `npm run build` green | ✅ done | *(W7 commit)* | 2026-11-29 | `tsc --noEmit` clean, `vite build` green (932 kB / 247 kB gzip) |
| W7-16 | Python test suite green (`pytest python/tests`) | ✅ done | *(W6 commit)* | 2026-11-29 | **116 passed, 0 failed** |
| W7-17 | UI panel: the rule-based CT measurements | ✅ done | *(W6 commit)* | 2026-11-29 | `ClassicalCvResult` in `ClinicalResults.tsx`: the nodule list with the size, the attenuation and the border contact; Pi10 and the wall thickness; the RV/LV ratio with the reason when the scan is not a contrast CT. The panel says in plain words that these are measurements and not predictions, and the history, the report and the session dashboard carry the same line |
| W7-22 | Two plugins without a trained checkpoint must go | ✅ done | *(W8 commit)* | 2026-11-29 | `trajectory` (longitudinal lung-function trajectory) and `cxr/3d` (3D chest radiograph) had **no trained weights** — they returned a randomly initialised network together with a confidence interval that was not calibrated to anything. A fake confidence interval on a clinical panel is worse than no panel, so both plugins and the endpoints `/trajectory` and `/cxr/3d` were deleted |
| W7-23 | The app has to take its spirometry input from a **device** | ✅ done | `85ad5c0` | 2026-11-29 | the sidecar owns the serial port (`pyserial`), because it is a local process that is already running and that speaks every serial port the three desktop platforms have; the shell forwards the samples to the window as Tauri events, which a webview always receives (a cross-origin event stream inside a webview cannot be relied on). The endpoints are `GET /spirometry/ports`, `POST /spirometry/start`, `GET /spirometry/stream` (server-sent events) and `POST /spirometry/stop`. The protocol is written down in `docs/SPIROMETRY_DEVICES.md`: one line per sample, the flow positive while the patient expires, a column or a regular expression to say where in the line the flow is, and a unit factor for a device that reports mL/s |
| W7-24 | The app has to **conduct the test** itself | ✅ done | `85ad5c0` | 2026-11-29 | `src/lib/spirometry/flow.ts` — the flow signal is integrated into a volume trace, the maneuvers are found (the zero point is the last moment before the peak at which the flow was not positive), and the numbers of the ATS/ERS 2019 standard are computed: FVC, FEV₁, FEV₁/FVC, PEF, FEF₂₅, FEF₅₀, FEF₇₅, FEF₂₅₋₇₅, PIF, FIVC, the back-extrapolated volume and the flow rate at the zero point. The grade A–F follows the table of the standard, the artefacts that can be seen in the signal (a cough in the first second, a glottic closure, a hesitation, an expiration that was cut short) are reported, and the repeatability uses the full rule: three maneuvers of grade A or B, the two best FVCs and FEV₁ within 150 mL and the two best ratios within 0.05. **16 unit tests** check the FVC and the FEV₁ against an independent Simpson integration of the same signal |
| W7-25 | A live session in the app | ✅ done | `85ad5c0` | 2026-11-29 | `src/components/SpirometrySession.tsx` — the source picker (device / synthetic signal / recorded file), the live flow-volume loop, the coaching the technician gives the patient, the list of efforts with their grade and their issues, the accept/reject button per effort and the repeatability panel. The session can be conducted without any hardware: the port `demo` plays a real forced expiration, so the whole workflow can be tried out and tested |
| W7-26 | The measured values have to reach the plugin **without a file** | ✅ done | `85ad5c0` | 2026-11-29 | the sidecar's `/inference` now takes the data inline (`data`), the shell has a `run_inference_data` command and the front end has `runModalityInferenceData`. This also fixes the manual entry: it used to hand the sidecar a `blob:` URL, which is not a path the sidecar can read, so the inference could never run |
| W7-27 | The spirometry plugin was reading **eleven zeros** | ✅ done | `85ad5c0` | 2026-11-29 | the workstation writes `parameters: {FVC: …}`, the plugin read `record.get("FVC")` at the top level, and every parameter that was not found became a zero — so the model received a vector of zeros and answered **"Obstructive" with 47 % confidence**. The plugin now reads every spelling that is in use (`FVC`, `fvc_l`, `fvc`, `PEF`, `pef_l_s`, `pef_lmin`, …), converts the units, computes the ratio when it is missing and **refuses** a record that holds no parameters at all. The predictions are de-standardised back to litres (the regression head was trained on standardised values), the GOLD stage uses the measured FEV₁ against the **predicted** one, and the result carries a `clinical_note` that says the model was trained on synthetic traces |
| W7-28 | The coaching has to look at the effort, not at the whole session | ✅ done | `ecbacbc` | 2026-11-29 | the live session told the patient *"keep going"* from the first second, because the coaching window was the whole capture. The window is now the effort that is running: the run of active samples that ends at the last moment the signal was above the noise floor. The rule is a **pure function** in `src/lib/spirometry/session.ts` (so it can be tested) and it has **8 new tests**: press start before anything else, an inspiration is recognised, the first moment of the effort asks for a hard blow, a long effort keeps the patient going, the effort ends when the signal goes quiet, and a capture that is nothing but noise has no effort in it |
| W7-29 | The synthetic test signal has to hold **three** efforts | ✅ done | *(this commit)* | 2026-11-29 | the test signal played **one** forced expiration, so the repeatability rule of the ATS/ERS standard could never pass in it — the panel said *"needs at least two maneuvers"* while the coaching asked for *"two more efforts"*, and a technician could not try the rule out without a real device. Both copies of the signal (the sidecar's `device.py` and the front end's `flowSource.ts`) now play three efforts with slightly different peak flows, and the three efforts come out at **grade A**: FVC 6.61 / 6.64 / 6.64 L, FEV₁ 4.51 / 4.45 / 4.59 L, the two best FVCs **1 mL** apart, the two best FEV₁ 78 mL apart, the ratios 0.008 apart — the rule passes. A Python test asserts that the two copies are **sample for sample identical**, so the browser and the sidecar can never show different numbers |
| W7-30 | The live session has to be reachable **without a file first** | ✅ done | *(this commit)* | 2026-11-29 | the live session was only reachable from the *"Record test"* button of the recorder, and the recorder only appeared **after** a file had been analysed — so the app could not conduct a test before it had been fed a file. The empty drop zone of the spirometry panel now carries a *"Conduct the test here"* button |
| W7-31 | The app has to run **outside** the Tauri shell as well | ✅ done | *(this commit)* | 2026-11-29 | every call to the sidecar went through `invoke`, which does not exist outside the shell — in the browser preview the save of a live session died with *"Cannot read properties of undefined (reading 'invoke')"*, and the status bar showed a **hard-coded** RTX 5070 instead of the machine it was running on. `src/lib/sidecar.ts` now talks to the sidecar over its own **local** HTTP API (the address is always the loopback and the sidecar already allows this origin), the health and the model list come from the sidecar instead of from a constant, and the same code path serves the packaged app and the browser |
| W7-32 | The panel has to show the **measured** values, not the model's estimate | ✅ done | *(this commit)* | 2026-11-29 | the spirometry panel showed the output of the regression head under the heading "FVC 3.00" while the spirometer had measured 6.64 L — the reader could not tell the measurement from the estimate, and the two disagreed by a factor of two. The panel now has **two** blocks: *"measured at the spirometer"* (the largest type) and *"the model's estimate (not measured)"*, the history panel shows the measured values too, and the clinical note of the plugin says in plain words that the pattern comes from a model trained on synthetic traces |
| W7-33 | Only the parameters that were **measured** may be reported | ✅ done | *(this commit)* | 2026-11-29 | the plugin reported every parameter of its eleven, and the ones that a spirometer does not measure came out as **zero**: the panel read *"DLCO 0.00"*, which says the patient has no gas transfer. The report now carries only the parameters that are actually in the record (FVC, FEV₁, the ratio, the peak flow, the flows and the inspired volume of the live session), and the missing ones are absent rather than zero |
| W7-34 | The **exported** report must not present the model as the spirometer | ✅ done | *(this commit)* | 2026-11-29 | the panel was fixed (W7-32) but the three exporters were not. The **FHIR bundle** built its spirometry Observations from `predicted_values` — the output of a regression head that was trained on synthetic pulmonary function traces — and gave them the **LOINC codes of FVC, FEV₁ and the ratio**, so a bundle sent to another system stated the model's estimate as a measured vital sign of the patient. The PDF report wrote the same numbers under the heading *"Predicted Values (z-scores)"*, in a table with no unit and no warning, and it left the measured values out altogether. The DICOM SR carried the pattern and the ratio but none of the measurements. All three now carry the **measured** values with their units; the estimate of the model is either absent or labelled *"the model's estimate (not measured)"*; the pattern carries the clinical note that says it comes from a model trained on synthetic traces; and a parameter that was not measured is **missing**, not a zero. **Six new tests** cover the three formats |
| W7-35 | A spirometry value without a unit is not a measurement | ✅ done | *(this commit)* | 2026-11-29 | the panel showed *"FVC 6.64"* and *"PEF 7.20"* with no unit — a number, not a vital sign; and the ratio as the fraction `0.67`, while the ATS/ERS standard reports FEV₁/FVC as a **percentage**. `src/lib/format.ts` now carries the unit of every pulmonary function parameter and `spirometryValue` prints it; the ratio is shown as a percentage, in the panel, in the history and in the trend line. **Four new tests** |
| W7-36 | The model must not estimate a parameter that was **never measured** | ✅ done | *(this commit)* | 2026-11-29 | the regression head estimates all eleven parameters it knows, and the panel printed all eleven under *"the model's estimate (not measured)"* — among them a **maximum voluntary ventilation of 92.94 L/s**, which is physiologically impossible and which the model made up because nobody measured it. The estimate is now shown only for the parameters the spirometer actually measured, and the panel says how many were left out. `src/lib/spirometry/values.ts` is a pure function with **five tests** |
| W7-37 | The same number must not have two formats on two screens | ✅ done | *(this commit)* | 2026-11-29 | the panel showed the ratio as **67 %** and the history row as **0.67** — the same quantity, in two formats, in the same app. The history summary (`src/lib/studies.ts`) is a percentage now, with **five tests** of its own |
| W7-38 | The browser preview was refused by the sidecar's CORS policy | ✅ done | *(this commit)* | 2026-11-29 | `localhost`, `127.0.0.1` and `[::1]` are **three different origins** to a browser, and the sidecar's policy listed only `http://localhost:1420` — so the preview worked on one address of the dev server and was refused on the other two with *"No 'Access-Control-Allow-Origin' header"*. The list now holds all three, on both ports, and the Tauri origins as well. **Four new tests** send a request with an `Origin` header and read the answer back |
| W7-39 | The air-gapped end-to-end test has to check the **patient safety** rule | ✅ done | *(this commit)* | 2026-11-29 | the end-to-end test counted the FHIR observations and moved on. It now reads the bundle and checks that the FVC observation carries the **measured** FVC and that the estimate of the model is nowhere in it — the rule of W7-34, checked on the machine that runs the whole flow with every outbound socket blocked |
| W7-40 | The live breath panel was **fabricating** its results | ✅ done | *(this commit)* | 2026-11-30 | the panel classified every window with `Math.random()`, so silence and a real stethoscope were answered independently of the audio and the reader saw a class and a probability no model had produced. Each 2 s window now goes to the sidecar (`/inference` with the samples inline, or the Tauri `run_inference_data` command in the shell) and a failed call is shown as a failure, with no class. The breath plugin's `preprocess` accepts the JSON list of samples a live window is. **Five tests** |
| W7-41 | A class label is not a **differential diagnosis** | ✅ done | *(this commit)* | 2026-11-30 | the breath plugin answered every window with *"Crackles detected — consider CHF, pneumonia or fibrosis"*, and *"Urgent evaluation recommended"* for the mixed class, at **25.8 %** confidence where four classes make chance 25 %. Below a **50 %** floor the interpretation now says the model could not separate the classes and reports **no finding**; above it, it states the class and the probability and names no disease. **Two tests** |
| W7-42 | Two plugins had **no trained checkpoint** | ✅ done | *(this commit)* | 2026-11-30 | `python/plugins/federated.py` and `python/plugins/streaming.py` were dead code importing torch and Flower, and `streaming.py` fell back to a **randomly initialised** network. A random answer on a clinical panel contradicts the rule that a model without a trained checkpoint does not ship. Both are deleted: `/federated/info` returns `available: false` with the reason, and `/streaming/status` derives from the real registry |
| W7-43 | The patient has to see the **balloon** | ✅ done | *(this commit)* | 2026-11-30 | the patient blows into a mouthpiece and watches a machine; the number arrives much later. The session now shows a **balloon** that fills with the air the patient has expired while the effort runs and holds the volume of the last effort. It is filled from the **measured** volume of the current effort and from nothing else — no animation runs on its own — and the **litres are printed next to it**, because a picture of a volume is not a measurement; the scale is written down too (*the balloon is full at 6 L*). The size grows with the **cube root** of the fraction, because the volume of a balloon grows with the cube of its radius. The rule is a pure function (`src/lib/spirometry/balloon.ts`) with **eight tests** |
| W7-44 | The device path had to **work** | ✅ done | *(this commit)* | 2026-11-30 | four defects, all found by running the app against a device. (1) The request model of `/spirometry/start` asked for an **integer** flow column while the front end sends `null` when the technician set none — the device path answered **422** with the default settings, and the default settings are the ones a technician starts with. (2) The ports of the machine were only visible inside the Tauri shell, so the device could not be chosen in the browser preview at all; the list and the capture now go over the loopback HTTP API when the app runs outside the shell (`EventSource` on `/spirometry/stream`). (3) Not every serial port is enumerated, and a technician who knows the path of the port was told the device did not exist: the **Device** tab has a field for the path, and the typed path wins over the picked one. (4) Nobody could see what a device actually sends, so the flow column, the unit factor and the baud rate had to be guessed at the bedside: the **Check the device** button opens the port, reads a few seconds and reports how many lines came, how many carried a flow, which were skipped, and shows the raw lines and the flows that were read out of them. The check of the synthetic signal says plainly that **no hardware was read**. **Nine tests**, four of them against a **pseudo terminal** that plays the part of a USB spirometer on the desk |
| W7-45 | The sleep panel had **no hypnogram**, and the AHI was **silently absent** | ✅ done | *(this commit)* | 2026-11-30 | W7-05 shipped the sleep panel with the stage distribution and left the hypnogram out, because the panel was written before the whole-night path existed — and the AHI was simply **not shown**, so a reader could not tell whether the app had measured it, had left it out, or had lost it. (1) **The hypnogram is now drawn**: `src/lib/sleep/hypnogram.ts` turns the sequence of the stages the model predicted into the blocks the picture is made of, and `src/components/SleepHypnogram.tsx` draws them — one block per run of epochs in the same stage, the five AASM stages as rows (wake at the top, the deep sleep at the bottom), the hours of the night underneath, and a block that carries its own tooltip (*the stage, the epochs and the minutes*). The picture is drawn from the **predicted** stages and from nothing else: there is **no smoothing and no gap filling**, because a smoothed hypnogram is not the answer of the model any more, and the length of the night comes from the number of epochs the model was given, so the picture and the summary cannot disagree. The rule is a **pure function** with **eight tests**. (2) **The AHI says why it is not there**: the plugin answers `ahi: null` together with the reason — the model stages the epochs of the recording, and the respiratory events are not part of the input, so the AHI has to come from annotated events — and the panel prints that reason in the place where the number would stand. A number that nobody measured would have been a clinical measurement, and the corpus carries no annotations that could produce one. A **Python test** asserts that the answer holds no AHI and no number that could pass for one. (3) The stages have **one colour** everywhere: the bars of the distribution and the blocks of the picture use the same five colours, so a stage looks the same wherever it is written. The panel was checked against the **real accessibility tree** of the running app: the picture carries a label that names the number of epochs, the length of the night and the fact that every stage is the model's prediction. The hours of the night are **thinned** so the labels cannot run into each other — a 22-hour recording with a label at every hour is a line of text, not a scale — and the panel was checked on a **real recording** (SC4001E0, 2650 epochs, 22.1 h), not only on the fixture: the gallery carries a development route that sends a file to the local sidecar and renders its answer with the same panel, so the model, the checkpoint and the file are real |

### W8 — Release

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W8-01 | Linux CPU installers (.deb/.rpm/.AppImage) | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: Linux CPU leg green (AppImage + deb + rpm) |
| W8-02 | Linux CUDA installer variant | ✅ done | `5ce5b38` | 2026-11-29 | **green in run `46177943560`** after the CUDA toolkit was dropped (the cu121 torch wheel bundles its own runtime) and the duplicate sidecar copies were removed |
| W8-03 | Linux ROCm installer variant | ✅ done | *(W8 commit)* | 2026-11-29 | **run `46235518286` is green on all five legs.** The apt preferences pin did fix the break: the ROCm leg now installs AMD's `rocminfo 1.0.0.60100-82~22.04` and `hip-runtime-amd 6.1.40091.60100-82~22.04` instead of Ubuntu jammy's ROCm 5.x, and the strict pins inside `rocm-utils` resolve |
| W8-04 | Windows CPU installers (.msi/.exe NSIS) | ✅ done | `4bffe75` | 2026-11-28 | **green in run `46173705269`** after the `shell: bash` fix |
| W8-05 | macOS arm64 app + dmg | ✅ done | `4d45756` | 2026-11-28 | run `46173705269`: macOS leg green |
| W8-06 | Notarisation (macOS) + code signing (Windows) | ⛔ blocked | ce4e4b0 | 2026-12-02 | the **script is written** — `scripts/sign_and_notarize.sh` signs the `.app` and the `.dmg` with a Developer ID certificate, submits them to Apple's notary service, **staples** the ticket and validates it, and signs the `.exe` and the `.msi` with `signtool` and a timestamp. What is missing is **the certificate**: a Developer ID certificate and a code-signing certificate are bought from Apple and from a certificate authority, they cannot be created from a script and they cannot be committed to a repository. The script therefore **refuses to run without one and says which certificate it looked for** — it never prints a fake success. ⛔ **blocked on hardware and on accounts**: this needs a macOS machine with the certificate in its keychain and a Windows machine with the certificate in its store |
| W8-07 | README: install, quickstart, CLI reference | ✅ done | *(W8 commit)* | 2026-11-29 | the README states which models carry a clinical validation and which do not, the quickstart is patient → study → AI → report, and the `stethos-batch` reference shows the clinical options of the survival and adherence runs; **every HuggingFace link is gone** — the one-line installer resolves the asset through the GitHub Releases API |
| W8-08 | Troubleshooting guide (VRAM OOM, CUDA, ROCm) | ✅ done | *(W8 commit)* | 2026-11-29 | `docs/TROUBLESHOOTING.md` — nine real failure modes with the command that diagnoses each one |
| W8-09 | Smoke test Ubuntu 22.04 CPU + CUDA | ⛔ blocked | ce4e4b0 | 2026-12-02 | the **script is written** — `scripts/smoke_test.sh` checks the things that break first, in the order they break: the sidecar binary exists and starts, it answers `/health` and reports the execution provider, the plugins are installed, one inference runs and the answer has the envelope the app expects, and the app binary is where the installer put it. Every check prints PASS or FAIL with the reason, and the exit code is the number of failures. It was **exercised on this machine** against the real sidecar: 4 of the 5 checks pass and the fifth fails honestly, because the Tauri application is not built here. ⛔ **blocked on hardware**: the test has to be run on the Ubuntu 22.04 machine the installer was built for — with and without an NVIDIA GPU — and this repository has no such machine |
| W8-10 | Smoke test Windows 11 CPU | ⛔ blocked | ce4e4b0 | 2026-12-02 | the same script, on a Windows 11 machine, installing the `.msi` or the `.exe` first (`--installer`). ⛔ **blocked on hardware**: there is no Windows machine in this environment. The script carries the Windows-specific parts — `msiexec //i … //quiet //norestart`, `cygpath`, the `.exe` installer run with `/S` — and they are **untested on Windows** until it runs there |
| W8-11 | Smoke test macOS 14 arm64 | ⛔ blocked | ce4e4b0 | 2026-12-02 | the same script, on a macOS 14 machine on Apple silicon, mounting the `.dmg` and copying the `.app` into `/Applications` first. ⛔ **blocked on hardware**: there is no macOS machine in this environment. The script carries the macOS-specific parts — `hdiutil attach` / `hdiutil detach`, the copy into `/Applications` — and they are **untested on macOS** until it runs there |
| W8-12 | SHA256SUMS published on GitHub Release | ✅ done | *(W6 commit)* | 2026-11-29 | `scripts/write-checksums.mjs` writes and verifies the checksum file **after** the variant renaming (the build script hashed the files under their old names, so the published checksums named files that no longer existed). The format is the `sha256sum` one, so `sha256sum -c`, `shasum -a 256 -c` and `certutil` all read it. One file per platform and variant |
| W8-13 | Sidecar drops the torch runtime (ONNX Runtime only, no torch in the installer) | ✅ done | *(W8 commit)* | 2026-11-29 | **the sidecar imports no torch at all** — `pytest python/tests/test_sidecar_without_torch.py` starts a fresh interpreter, imports `api.main` and asserts that `torch` never enters `sys.modules`. The five legacy models were converted to ONNX (W8-18), the uncertainty module was rewritten in NumPy, the GPU information comes from `nvidia-smi`, and the torch wheel is gone from the base, CUDA and ROCm requirement files and from all three CI legs. `python/models` ships ONNX graphs and sidecars only; the `.pt` checkpoints moved to `python/models_legacy`, which the installer never sees |
| W8-14 | CI disk-budget guard (fail early when the runner disk is too small) | ✅ done | `ee3de29` | 2026-11-29 | the CUDA leg died inside linuxdeploy with no useful error. The workflow now checks the free disk **before** anything is downloaded and again after the sidecar build, and fails with an `::error::` annotation that names the two numbers. The check had to become portable: BSD `df` (macOS) does not know `--output`, and on macOS the root volume is the sealed system volume — the space a build may use is on `/System/Volumes/Data`. The number is now read out of the ordinary `df` output, which both flavours print the same way, and the requirement is the one the platform actually has: 9 GB on Linux (the AppImage bundling stages a second copy of the sidecar), 5 GB on Windows and macOS |
| W8-15 | The model manager must request the **ROCm** execution provider | ✅ done | *(W3 commit)* | 2026-11-29 | `plugins/base/model_manager.py` only asked for `CUDAExecutionProvider`, so an AMD build silently fell back to the CPU |
| W8-16 | The release assets of the three Linux variants must not overwrite each other | ✅ done | *(W8 commit)* | 2026-11-29 | the publish job merges all artifact folders into one directory and the CPU, CUDA and ROCm legs produced the same file names — the last one to finish won. The installers now carry the variant suffix (`…_amd64-cuda.deb`), and the one-line installer skips every asset whose name contains `cuda` or `rocm` |
| W8-17 | The sidecar's numpy / tifffile pair must not drift apart | ✅ done | *(W6 commit)* | 2026-11-29 | tifffile 2026.9+ calls `ndarray.reshape(shape, copy=False)`, which only exists from numpy 2.1 onwards. With numpy 1.26 the TIFF reader of the CT emphysema plugin dies with *"this function got an unexpected keyword argument 'copy'"* — the test suite caught it. `requirements-sidecar-base.txt` now pins `numpy>=2.1,<3` and `tifffile>=2026.1.14` together |
| W8-18 | Convert the five legacy models to ONNX | ✅ done | *(W8 commit)* | 2026-11-29 | `plugins/legacy_export.py` exports the breath CNN, the chest X-ray classifier, the chest X-ray segmenter, the spirometry transformer and the fusion head; `plugins/legacy_models.py` holds the architectures (torch) and `plugins/legacy_specs.py` the constants (torch-free). The parity is verified on every export: 4.5e-08, 3.0e-07, 6.7e-08, 6.0e-07 and 3.0e-07. Two graphs needed the new ONNX exporter (`dynamo=True`): the old one froze the sequence length of the multi-head attention layer, so the spirometry graph died on a visit history of any length but the one it was traced with, and the fusion graph froze the presence flags, so a missing modality was treated as present. `plugins/breath_audio.py` replaces the torchaudio front end with NumPy (HTK mel, triangular filter bank, periodic Hann, centred reflect-padded STFT, `top_db=80`), tested against torchaudio to <5e-5 |
| W8-19 | The bundled CUDA libraries have to be findable by the provider | ✅ done | *(W8 commit)* | 2026-11-29 | the ONNX Runtime CUDA provider links against the CUDA 12 runtime and cuDNN 9 **by name**, and the dynamic loader only searches `LD_LIBRARY_PATH` and the system directories — which a one-file bundle does not control. The libraries of the `nvidia-*-cu12` wheels are now loaded by their full path with `RTLD_GLOBAL` before ONNX Runtime is imported (`plugins/base/cuda_runtime.py` + the PyInstaller runtime hook `runtime_hooks/cuda_libs.py`). A package is taken from **one** directory only: cuDNN is split into several libraries, and mixing two versions of them makes the provider fail with *"cuDNN sublibrary version mismatch"* — the exact failure the first GPU run hit, because the user site held a second, older cuDNN. Measured on the RTX 5070: `device: cuda`, `CUDAExecutionProvider`, ten modalities, 35 FHIR observations, three reports — with **no torch in the process**. (The observation count of that run was 35; the count of the current run is **28**, because the chest X-ray no longer states a cardiothoracic ratio it could not measure — W11-10 — and the survival model no longer states a risk it could not compute — W12-01. The count went **down** because the record got more honest, not because the product lost a feature) |
| W8-20 | The Python test suite has to run in CI | ✅ done | *(this commit)* | 2026-11-30 | the workflow built the five installers and ran the **frontend** tests, but the 200-odd Python tests — the sidecar, the plugins, the exporters, the checkpoint manager, the spirometry device — were never run in CI at all. They only ran on the machine that wrote them, which is exactly where they are least likely to fail. A `quality` job now runs the whole Python suite (the CPU wheel of torch is enough — the training tests never touch a GPU), the type check, the frontend tests and the **FHIR validation** of W2-06, and the release job waits for it: `needs: [build, quality]`. A workstation that ships with a failing test suite is a workstation nobody should run |
| W8-21 | The quality gate could not install its own tests | ✅ done | *(this commit)* | 2026-11-30 | the first CI run of the new `quality` job failed before a single test ran: `starlette.testclient` needs **httpx**, and the job installed only the sidecar requirements, torch and pytest. httpx was present on the development machine as a transitive dependency, so the suite passed locally and the gate failed where it mattered. The job installs `pytest httpx`, and `requirements-train.txt` lists httpx so a development environment matches. The **second** run found two more of the same kind: the job did not install **torchvision** (the backbone of the CT and the X-ray models is a torchvision network) and three tests read a **corpus that is not in the repository** (`data/` is not committed) without skipping when it is missing. The job installs torchvision now, and the three tests skip themselves when the corpus is not there — the suite has to be green on a fresh clone, otherwise the gate only reports the state of the machine that wrote the tests |

### W9 — Clinical toolkit + whole-record export

A pulmonologist spends a large part of a consultation computing a score that is already defined by a published rule: CURB-65, BODE, GOLD, the GAP index, the Wells score, an arterial blood gas. Those rules are **deterministic** — the same inputs give the same number, with no model and no training data involved — so they belong in the workstation for the same reason a ruler belongs on the desk. And the record of a patient has to be able to **leave the machine as a document**, because a record that can only be looked at is not a record.

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W9-01 | The published clinical scores implemented **once**, in Python, with their citations | ✅ done | ce4e4b0 | 2026-12-01 | `python/clinical/scores.py` — **19 scores**: CURB-65, CRB-65, BODE, the GOLD grade and the gold ABE group, mMRC, CAT, DECAF, the Asthma Control Test, STOP-BANG, Epworth, the Wells score for pulmonary embolism, PERC, the GAP index of IPF, the arterial blood gas panel, the DLCO severity grade, the six-minute walk distance, the bronchodilator response and the Charlson index. Every one is a **pure function** of its inputs, carries the **published citation** and returns the **points of every component**, so a reader can check the arithmetic instead of taking it on trust |
| W9-02 | The registry is the description of the form the app draws | ✅ done | ce4e4b0 a96d163 | 2026-12-01 | the front end does not hard-code a second copy of the inputs: `GET /clinical/scores` sends the catalogue with the fields, the bounds, the units and the default of every input, and the panel builds its form from that. A score whose form the front end invented would be a score the front end could get wrong |
| W9-03 | The sidecar always computes the result from the inputs | ✅ done | ce4e4b0 | 2026-12-01 | `POST /clinical/scores/{id}` recomputes the score from the inputs that were sent and **ignores a `score` field in the request**. The number that ends up in the record is the number the rule produces, never the number the caller claimed |
| W9-04 | The boundaries of every band are tested | ✅ done | ce4e4b0 | 2026-12-01 | 34 tests: the boundary of every band (CURB-65 at 0/1/2/3+, the GOLD grade from the ratio, the ABE group from the exacerbations, the mMRC, CAT, DECAF, ACT, STOP-BANG, Epworth, Wells, PERC, GAP, the DLCO grade, the six-minute walk, the Charlson weights); the arterial blood gas panel checks the compensation formulas, Winter's formula and the A–a gradient against hand-computed values; the six-minute walk uses the Enright reference equations; the bronchodilator response needs **both** 12 % and 200 mL; and a value outside the allowed range is **refused** rather than clamped |
| W9-05 | A kept score stores its inputs and the whole result | ✅ done | ce4e4b0 | 2026-12-01 | the record holds the inputs, the result, the band and the interpretation, so the arithmetic can be checked later without re-running anything. The score is **derived, not measured**: the FHIR bundle carries it as a survey `Observation` with the note that says so, and the panel says the same |
| W9-06 | The score endpoints: compute, save, list, delete | ✅ done | ce4e4b0 | 2026-12-01 | `POST /clinical/scores/{id}`, `GET/POST/DELETE /patients/{id}/clinical-scores`. An unknown score is 404 and an incomplete one is 400; deleting a score writes a row in the audit trail |
| W9-07 | The third migration backfills a store written by the previous version | ✅ done | ce4e4b0 | 2026-12-01 | the migrations are applied in order, so a record store written by the version before the scores exists is brought up to date on the first start and never loses a row |
| W9-08 | The score panel in the app | ✅ done | a96d163 | 2026-12-01 | `src/components/ClinicalScoresPanel.tsx` — the 19 rules listed by category, a form built from the description the sidecar sends, the result with its band and its interpretation, and a *"Keep in the record"* button |
| W9-09 | The scores are in the patient and in the timeline | ✅ done | ce4e4b0 a96d163 | 2026-12-01 | `GET /patients/{id}` and `GET /patients/{id}/timeline` carry the scores, and the Timeline shows them under **derived from published rules** — so a reader can tell a derived number from a measured one without reading the panel |
| W9-10 | The longitudinal PDF of the whole record | ✅ done | ce4e4b0 | 2026-12-01 | `python/plugins/patient_export.py` — the patient, the scores, the measurements, the examinations, the care plan, the visit notes and the provenance, in one document. Every export endpoint is a **POST**, because it writes a file and a row in the audit trail |
| W9-11 | The measurements CSV and the score CSV | ✅ done | ce4e4b0 | 2026-12-01 | the measurements CSV names the **source of every value** — measured or the estimate of a model — so a CSV that leaves the machine cannot be read as a list of measurements when part of it is not |
| W9-12 | The ZIP export | ✅ done | ce4e4b0 | 2026-12-01 | the summary PDF, both CSVs, `patient.json`, the FHIR bundle and one report per examination, with a README that says what each file is |
| W9-13 | Every export is recorded with its SHA-256 | ✅ done | ce4e4b0 | 2026-12-01 | the export is written to `<data dir>/exports/` and recorded with the hash of the file, so a document that left the machine can be checked against the machine that wrote it. The **report of a session** — the PDF / FHIR / DICOM SR / JSON that the Report view writes — was **not** recorded at all: it left the window and disappeared. The app now writes it into the record with its kind and path as soon as the file is written (the store keeps a `sha256` column for a writer that can compute one), and the timeline carries it. **1 test** |
| W9-14 | The Report view writes the exports | ✅ done | a96d163 | 2026-12-01 | the buttons are in the app, they call the sidecar, and the file lands in the data directory of the machine. A patient that does not exist is 404, and a patient with an empty record still produces a document that says so |

### W10 — The real corpus for the breath model, and the two documents the record was missing

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W10-01 | The breath model is trained on a **real** corpus | ✅ done | ce4e4b0 | 2026-12-02 | the breath classifier was the last shipped model trained on synthetic audio. It is now trained on **SPRSound** — the released database of the IEEE BioCAS Respiratory Sound Track challenges: **3 554 recordings from 385 patients**, CC BY 4.0. **The host is GitHub, not PhysioNet**: `https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound` (tarball SHA-256 `71010248879d640c5bce3abd391cf93e389dadd236af906cb212a6e8d3432b37`). The plan had written *SPRSound, PhysioNet*; a `HEAD` on `https://physionet.org/files/sprsound/1.0.0/` answers **404**, and the corpus is not on PhysioNet at all. `scripts/acquire_data.py --dataset sprsound` downloads it, `scripts/prepare_sprsound.py` builds the corpus |
| W10-02 | The split is made **by patient** | ✅ done | ce4e4b0 | 2026-12-02 | the corpus ships a split of its own and it is **not** by patient: 162 of the patients of one half appear in the other, and a split like that measures how well the model knows a patient rather than how well it separates sounds. The preparation script ignores the shipped split and makes its own: **298 training patients (9 372 windows) and 75 validation patients (2 644 windows)**, and no recording of a validation patient is in the training set |
| W10-03 | The front end of the training pipeline **is** the front end of the runtime | ✅ done | ce4e4b0 | 2026-12-02 | the training script built its own spectrogram with `torchaudio` — a mel spectrogram and a decibel conversion, with no `top_db` cut-off and no normalisation of the dynamic range onto `[0, 1]`. The runtime has always normalised onto `[0, 1]`. The model was therefore **trained on decibels in `[-100, 0]` and served values in `[0, 1]`**, and the shipped graph answered **every** recording with a flat distribution — `[0.26, 0.25, 0.24, 0.25]`. Nothing noticed, because every assertion about the breath model was about the *shape* of the answer, and a flat distribution has the right shape. The training script now calls `plugins.breath_audio.log_mel_spectrogram` — **the same function the sidecar calls** — the architecture lives in one place (`plugins/breath_model.py`) so the trainer and the exporter cannot drift apart, and two tests hold it there: the training spectrogram is the runtime spectrogram **bit for bit**, and the shipped model answers with a confidence and separates two recordings that are plainly different |
| W10-04 | The retrained model is exported with an honest sidecar | ✅ done | ce4e4b0 | 2026-12-02 | `plugins/breath_export.py` exports the checkpoint, verifies the parity against the PyTorch model (9.5e-07) and writes the metadata. **The macro F1 is 0.5612 on the held-out patients** and the accuracy is 0.8892; the macro F1 is the number to read, because 78 % of the windows are normal |
| W10-05 | What the model cannot do is written down | ✅ done | ce4e4b0 | 2026-12-02 | three facts the model card carries and the old card did not: (1) the **"both" class is not learnable** at this sample size — SPRSound holds 36 windows in which a crackle and a wheeze overlap (25 training, 11 validation), the classifier does not recognise that class and its F1 is 0.00, so a recording that holds both sounds is reported as one of them; (2) the corpus is **paediatric** — 12 007 of the 12 016 windows come from patients under 18 and the median age is 4 years, while this workstation is used on adults, so the performance on adults is unknown; (3) the model was trained on **1.28-second windows** and is served whole recordings. The card is generated from the sidecar, so it cannot drift away from the weights |
| W10-06 | The reference values of the pulmonary function report | ✅ done | ce4e4b0 a96d163 | 2026-12-02 | the report said *"FVC 6.64 L"* and nothing else — no predicted value, no z-score, no range, so a reader could not tell an abnormal result from a normal one. The **GLI-2012** equations are now applied to the measured values when the age, the sex and the height are known: the predicted value, the percentage predicted, the z-score and the lower and the upper limit of normal, with the Quanjer citation. **A value that was not measured is absent, not zero**, and demographics that are missing are stated, never invented. The lookup table is `python/clinical/data/gli2012.csv` (2 214 rows), the implementation is `python/clinical/pft_reference.py` and it is checked against an independent implementation to 3.1e-3 relative for the z-score — the gap is the rounding of the published table |
| W10-07 | The printable visit note is **written by the clinician** | ✅ done | ce4e4b0 a96d163 | 2026-12-02 | a note states what happened at the visit, and the app cannot know that — so the note is **text the clinician writes**, exactly as the care plan is (W2-05): a new table `visit_note` (migration 4), the endpoints `GET/POST /patients/{id}/visit-notes` and `POST /patients/{id}/export/visit-note`, and a form in the Report view. The app **does not draft it, does not complete it and does not rewrite it**; the printable PDF carries the clinician's text first and the measurements and the scores of the record as clearly separated context blocks underneath, and the note goes into the longitudinal PDF and into the ZIP (`visit-note.pdf`). The lines the clinician wrote stay apart on the page — the structure of the note is part of the note |

### W11 — The train/serve parity audit: every shipped model, end to end

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W11-01 | Every shipped model is checked by running its **runtime** front end and its **training** front end over the same corpus | ✅ done | ce4e4b0 a96d163 | 2026-12-02 | the method is the only one that measures the consequence: the **runtime** chain and the **training** chain are both run over the real corpus on disk and the answers are compared. A test that only checks the *shape* of an answer cannot see a model that was asked a question it had never been asked — the breath graph answered every recording with `[0.26, 0.25, 0.24, 0.25]` and every assertion about it was about the shape (W10-03). Nine models were audited: sleep staging, CT quantification, the spirometry head, the adherence **event** model, the adherence **technique** model, CT emphysema, chest X-ray, the survival model and the fusion head |
| W11-02 | The survival model was served **raw features** | ✅ done | ce4e4b0 | 2026-12-02 | the worst of the audit, and it was **two** defects. (1) `transform_features` compressed the skewed features **by row** instead of by column: indexing a table with one integer takes a *row*, so nineteen patients had all forty-nine of their features compressed and the other 403 had nothing compressed at all, while the sidecar compressed the right columns of every patient. (2) The checkpoint stored the mean and the standard deviation of the **already standardised** table — 0 and 1 — instead of the scaling parameters the sidecar needs, so the graph was served raw features. The concordance index of the shipped path was **0.55** where the model was worth **0.64**. Both ends are fixed (`scaling_parameters()` is now a function of its own and the trainer stores the statistics of the *prepared* table), the model was retrained and re-exported, and the **cross-validated C-index rose from 0.592 to 0.610 ± 0.045**. The shipped path now reproduces the in-sample number of the checkpoint (0.652). Eight tests hold it together, and the old metadata fails them |
| W11-03 | The CT emphysema runtime chain was a **different chain** | ✅ done | ce4e4b0 | 2026-12-02 | the corpus builder substituted the scanner padding **after** the resize and the sidecar substituted it **before** it — and the substitution is what turns the padding into air, so the sidecar's crop could not tell the body from the lung and was a no-op. The sidecar also resized the whole frame to 224 while the corpus is stored at 256 and cropped to 224. A fifth of every slice of this corpus is padding. Measured on the 115 labelled slices: the training chain scored macro-F1 **0.753** and the runtime chain **0.733**, and 15 of the 115 slices changed class. The chain now lives in one place (`plugins/ct_emphysema/preprocess.py`) and the corpus builder and the sidecar call the same functions; the two chains now produce the same numbers to 6.5e-4 |
| W11-04 | The chest X-ray was resized with a **different operator** | ✅ done | ce4e4b0 | 2026-12-02 | the runtime resized a **float** array with `cv2.INTER_AREA` while the trainer resized a **uint8** array with `cv2.INTER_LINEAR` (the default of `albumentations.A.Resize`). Two differences at once: a different interpolation operator and a different dtype, so the resize was not even rounded the same way — the two images differed in every pixel, by up to 0.0129 on the normalised scale. The runtime now reads the radiograph as 8-bit grey (a DICOM is min/max normalised and quantised, exactly as the trainer does), resizes it with `INTER_LINEAR` and only then scales it to `[0, 1]`. The runtime chain now reproduces the training transform to 1e-5 |
| W11-05 | The fusion head was **never trained** and was presented as a finding | ✅ done | ce4e4b0 a96d163 | 2026-12-02 | the head carries the seeded initialisation of its architecture, and the panel presented it as a *"Multimodal Risk Assessment"* — a risk level, five probabilities, four per-modality contributions and a sentence that read *"urgent clinical evaluation recommended"*. The model card said the opposite in the same breath (*"its risk level carries no information at all"*), and the card's own metadata claimed the head was *"trained on synthetic combinations of the three synthetic modalities"* — a training run that never happened. The sidecar now runs the graph (so that the workstation path stays exercised) and reports **no finding**: no risk level, no probability, no contribution, no confidence. The panel says so, the PDF says so, the DICOM SR says so, the FHIR card raises no alert and orders no test, and the metadata says *"none — the fusion head was never trained"*. Five tests hold it |
| W11-06 | The inhaler technique reported an **absolute flow from an uncalibrated recording** | ✅ done | ce4e4b0 a96d163 | 2026-12-02 | the absolute level of the acoustic envelope depends on the gain of the recording device, and the model was fitted on the absolute level of one particular recording setup. Measured on the 287 reference inhalations: a recording **ten times quieter** moves the median estimate from 57 L/min to 29 L/min and changes the technique band of **225 of the 287** inhalations — a quiet laptop microphone would have told a clinician that a patient inhaled far too fast. The absolute flow, the band and the technique score are now reported only for a **calibrated** recording, and are **absent, not zero**, otherwise; the warning says why. The relative strength of each inhalation is free of the gain and is always reported. The panel no longer calls an uncalibrated number a *"calibrated estimate"* |
| W11-07 | The models that were already in parity were left alone | ✅ done | ce4e4b0 | 2026-12-02 | **sleep staging** (three channels, 100 Hz, a per-recording per-channel z-score to ±5σ, 30 s epochs, the stage names and the stage map in the same order), **CT quantification** (the same `(hu+1000)/1000` clipped to `[-1.1, 3.0]` on both sides — duplicated, but identical), the **spirometry head** (the scaler of the checkpoint matches the metadata exactly, max difference 0.0 for all three checkpoints) and the adherence **event** model (the corpus stores the raw waveforms and both sides call the same `log_mel`) |
| W11-08 | The app **shipped a recording it could not read** | ✅ done | *(this commit)* | 2026-12-02 | the file `test-data/breath-high-risk.wav` is a **32-bit IEEE float** WAV — what `soundfile` writes by default, what Audacity writes when "32-bit float" is chosen and what many recorders write — and Python's `wave` module refuses it with *"unknown format: 3"*. The sidecar read PCM and nothing else, so a perfectly ordinary recording was turned away with a message that means nothing to the clinician who dropped it. The reader now lives in one place (`plugins/audio_io.py`) and reads PCM (8, 16, 24 and 32 bits), IEEE float (32 and 64 bits) and `WAVE_FORMAT_EXTENSIBLE` whose subformat is one of those; the numbers of the PCM path are exactly the ones the old reader produced, so every file that used to be read is still read to the same sample. A file it cannot read now says what it found and what is supported. **13 tests**, and the shipped file is one of them |
| W11-09 | The spirometry file of **several patients** got a misleading message | ✅ done | *(this commit)* | 2026-12-02 | `test-data/spirometry-high-risk.json` holds three patients in the shape of the training corpus, and the workstation read the mapping as **one** visit — so it answered *"no pulmonary function parameters found in this file"* about a file that is full of parameters. The workstation analyses the visits of **one** patient, so it still refuses the file, but it now says what it found: *"this file holds 3 patients, not one — the workstation analyses the visits of one patient at a time"*. **7 tests**, and every single-patient file of the test data is read by one of them |
| W11-10 | The cardiothoracic ratio was printed when it **could not be measured** | ✅ done | *(this commit)* | 2026-12-02 | the ratio is the width of the heart over the width of the thorax, and the thorax is the **two lungs together**. When the segmenter found only one lung, the denominator was the width of the other lung alone and the ratio came out as **0.004** — a number about nothing, printed as a measurement. The ratio is now reported only when both lungs were segmented; the area of a lung that was not segmented is **absent** and not a zero, and the answer carries the two warnings that say why. The FHIR bundle carries one observation less for it, and that is the point. **5 tests** |
| W11-11 | The **fusion panel** listed inputs the head never read | ✅ done | *(this commit)* | 2026-12-02 | the head reads the breath sounds, the chest X-ray and the spirometry — and nothing else. The panel listed **every** successful result of the session, so a CT scan or a night of sleep appeared in the *"Input Modality Details"* as a card with a title and nothing in it, and the dashboard counter counted them towards the *"2 modalities to enable"*. The list of the inputs now lives in `src/lib/fusion.ts` and is used by the panel, by the dashboard and by the trigger that runs the head; **5 tests** hold it. The panel no longer offers a *"Re-run Fusion"* button for a head that reports no finding on every run — a button that offers an outcome that cannot arrive would be asking the reader to keep pressing it |

### W12 — The survival workstation: the numbers it could not measure

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W12-01 | The survival workstation answered **every** patient with the same number | ✅ done | a97be53 | 2026-12-02 | three defects in one. (1) The two risk scores of the ensemble live on different scales, so they were standardised before they were mixed — but the standardisation was done on the **single** score of the patient, and the standard deviation of one number is zero: every patient got an ensemble score of exactly **0.0000**, and the report printed *"Risk: low (score 0.000)"*. (2) The band is the percentile of the patient in the training cohort and nothing ever computed a percentile, so every patient was *"low risk"* — a clinical statement that no measurement supported. (3) Five of the seven features of the model are **tumour** features and come from the gross tumour volume on the radiotherapy structure set; without the structure set the mask was empty, so those five features were **zeros** — a tumour of zero was scored as if it had been measured. The model card claimed the model *"falls back to the clinical and lung features only"*: the shipped feature set has no lung feature at all. Now the **out-of-fold** scores of the 5-fold cross-validation travel with the model in its metadata (`score_reference`: the mean, the standard deviation and the 422 sorted ensemble scores), so the ensemble score is a z-score against the cohort, the percentile is the share of the 422 patients the patient ranks above, and the band follows. The ONNX graph is unchanged — only the metadata grew. The model **refuses** without the gross tumour volume: the graph is not run, the answer carries `available: false` and the reason, and it carries no score, no band, no percentile and no survival probability |
| W12-02 | The **panel, the dashboard, the timeline and the three reports** had no way to say *"no risk"* | ✅ done | a97be53 | 2026-12-02 | the sidecar learned to refuse; the app still had nowhere to put the refusal. The panel now headlines *"not available"*, shows the reason and prints no number; the dashboard line says *"not available · no risk reported"*; the history row of the session says the same; the PDF says *"Risk: not available"* with the reason; the DICOM SR carries a *"not available"* concept and the reason; and the FHIR bundle states no risk at all — an Observation of a risk that was never computed is a finding in the record of the patient. The rule lives in one place (`src/lib/prognostication.ts`): an answer that carries no risk score carries no risk **number** either — not a band, not a score, not a percentile. **11 frontend tests** and the air-gapped end-to-end test hold all of it |
| W12-03 | The workstation had **no way to give the model what it needs** | ✅ done | a97be53 | 2026-12-02 | the gross tumour volume lives in the radiotherapy structure set, and the survival workstation could not accept one — a CT series and nothing else. The options panel now takes the structure set (a DICOM file, a zip archive or a patient folder that holds one), and the sidecar finds it next to the CT series when the user does not attach it explicitly. The Tauri file dialog is offered **only** in the desktop app, because in a browser there is no path for the sidecar to read. Two smaller defects went with it: a stage the parser could not read (*"stage iiia"*, *"unknown"*) became stage I — the ordinal zero of the scale — and is now a missing value, imputed with the median of the cohort like a missing age; and an imputation median that was missing from the metadata was replaced by a **zero**, so a patient without an age would have been scored as a newborn — the model metadata is now reported as broken instead |
| W12-04 | The runtime chain of the survival model was **never checked against the corpus row** | ✅ done | a97be53 | 2026-12-02 | the parity audit of W11 checked the *scaling*; it did not check that the features the runtime computes are the features the corpus row holds. The runtime chain now reproduces **all 49 features** of the corpus row of LUNG1-001 to within 0.1 % when the clinical table (age, sex, histology, stage) is supplied, the gross tumour volume of the patient is 84.1 ml — the volume of the corpus — and the patient is placed at the 53rd percentile of the cohort with an intermediate band. **22 tests** in `python/tests/test_prognostication_plugin.py` hold the cohort placement, the refusal, the stage parsing, the imputation guard and the real patient |

### W13 — The honesty sweep: what the app says about a model it cannot trust

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W13-01 | The chest X-ray finding was written down **without saying where it came from** | ✅ done | *(this commit)* | 2026-12-02 | both chest X-ray models were trained on **synthetic radiographs** and have never seen a real patient — the model card says so, the README says so, and the **answer** did not. The panel printed *"1 findings: Cardiomegaly"* next to a cardiothoracic ratio and a segmentation overlay, with nothing that says the networks have never seen a patient; the PDF printed *"Positive Findings: 1"* and the measurement table; the DICOM SR printed the findings and the ratio; and the FHIR bundle wrote an `Observation` of *"Chest X-ray finding: Cardiomegaly"* with *"Abnormal"* and a **CDS Hooks card** that reached a clinical workflow with a warning indicator. A finding without its context reads like a reading of the film, and the spirometry card right next to it in the same file already carried its caveat — the chest X-ray did not. Now the answer carries a `clinical_note`, the panel shows it, the PDF prints it, the DICOM SR carries it as its own concept, every FHIR observation of the modality carries it and the summary of the modality says it too. **5 tests** |
| W13-02 | The breath finding of a **file** did not carry the caveat the **live** panel carries | ✅ done | *(this commit)* | 2026-12-02 | the classifier was trained on **SPRSound**, a corpus of **paediatric** respiratory recordings, with a split by patient; its performance on adults is unknown and it is not clinically validated. The live microphone panel said so under every answer — and the panel that reads a **file** did not: it printed *"The model classified this window as crackles (68.2 %)"* and stopped. Two files, one fact, one of them missing it. The sentence now lives in one place (`src/lib/breath.ts`) and both panels say it, so the two cannot drift. **5 frontend tests** |
| W13-03 | The test that reads the PDF **could not run in the gate** | ✅ done | *(this commit)* | 2026-12-02 | the check that the report says the right thing reads the text of the PDF, and the text of a PDF is compressed — a search in the raw bytes proves nothing, it passes whether the page carries the sentence or not. The extractor (`pdfminer.six`) was installed on the machine that wrote the test and **not** in the quality gate, so the check silently skipped where it mattered: the same failure as W8-21. `pdfminer.six` is now in `requirements-train.txt` and in the CI, and the air-gapped end-to-end test checks the chest X-ray caveat in the JSON, in the PDF, in the DICOM SR and in the FHIR bundle |
| W13-04 | The note of a modality reached the **panel** and not the **report** | ✅ done | *(this commit)* | 2026-12-02 | every modality writes a note that says what its numbers are and what they are **not** — and the note stopped at the screen. The PDF printed it for the spirometry and for nothing else, so a report left the hospital with a cardiothoracic ratio, a lung volume, a sleep efficiency and a dose count and **no sentence** about the models that produced them; the DICOM SR printed it for the spirometry only; the FHIR conclusion carried it for none of the clinical modalities. The note now travels with the modality: the PDF prints it once at the end of every section, the DICOM SR carries it as its own concept, and the conclusion of the FHIR bundle carries it — **one place each, for every modality**, so a new modality cannot be added without its note. The breath model got a note too, because the PDF and the bundle printed a class of sound with no word about the fact that the classifier was trained on children. **24 tests** |
| W13-05 | The record of a patient **made a claim about the models that was false** | ✅ done | *(this commit)* | 2026-12-02 | the longitudinal PDF — the document that leaves the building with the history of a patient — ended with the sentence *"The value came from a model trained on public data."* That sentence was **true of three models and false of four**: the chest X-ray models and the spirometry pattern head were trained on **synthetic** data generated in-house, the breath classifier was trained on a corpus of **children**, and the fusion head was **never trained**. It also printed the finding of every examination with no sentence about where the finding came from, so a *Cardiomegaly* from a synthetic radiograph sat in the record of a patient as a fact about them. The claim now names every model: public cohorts of measured patients for the CT, the sleep and the inhaler models; **synthetic** data for the chest X-ray and the spirometry pattern; **paediatric** recordings for the breath; and **never trained** for the fusion head. The finding of every examination carries the note of its modality, under the finding, in the table itself. **1 test** |

### W14 — The gate must be able to run the tests that catch the worst bugs

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W14-01 | The corpora were **deleted from the machine** and the gate that needed them went quiet | ✅ done | *(this commit)* | 2026-12-02 | the corpora are 96 GB and fully reproducible — `scripts/acquire_data.py` and the committed `docs/data-manifest.json` carry the URL and the SHA-256 of all 983 files — so they were removed and the manifest was kept so that provenance survives the deletion. But `data/` is not in the repository, so the five tests that read a volume or a recording fell through to `pytest.skip`, and a skip is printed in the same green as a pass. The repository now ships the **real slices** those tests need, cut by `scripts/make_test_slices.py`: `test-data/ct/emphysema/subject10_bottom.tiff` (0.52 MB), `test-data/sleep/SC4001E0-PSG-2h.edf` (5.1 MB, 240 epochs), the planning CT and structure set of LUNG1-001 (33 MB) and `test-data/ct/nsclc/LUNG1-001-chest.nii.gz` (a real chest, 32 axial slices). `python/tests/real_data.py` resolves the corpus first and the slice second, so the gate is the same on the machine that holds the corpus and on a fresh clone |
| W14-02 | The survival model's **parity tests** needed the 53 GB corpus | ✅ done | *(this commit)* | 2026-12-02 | the parity audit of W11 is the test that caught the two worst defects of the project, and it could not run without the corpus. The training checkpoint (`python/training_runs/prognostication_v2/checkpoint.pt`, 50 KB) and its cross-validation summary travel with the repository now, so the **training** side of the comparison exists on any machine; `python/tests/test_prognostication_parity_offline.py` runs the shipped ONNX graph and the checkpoint over the same rows and holds the two roads together — **7 tests**, no corpus needed. The two tests that compare against the cohort's concordance index keep the `corpus` marker, because that number needs the patients |
| W14-03 | A **mutation check** proves the new tests catch the defects | ✅ done | *(this commit)* | 2026-12-02 | a test that passes because the bug is gone and a test that passes because it never looked at the bug are indistinguishable from the outside. `scripts/mutation_check_prognostication.py` edits the shipped metadata back to each of the two W11 defects — the row-wise compression and the scaling parameters of the standardised table — and runs the parity tests against it. Both are **NOTICED** (*"the transform compressed the rows"*, *"the metadata carried the statistics of the standardised table"*), the file is restored, and the metadata is verified intact afterwards |
| W14-04 | A test that needs the corpus has to **say so** | ✅ done | *(this commit)* | 2026-12-02 | `python/pyproject.toml` registers a `corpus` marker and the two cohort tests carry it, so the gate can separate *"this test passed"* from *"this test was not run here"*: `pytest -m "not corpus"` is the suite a fresh clone can be held to, and `-rs` prints the reason of every skip. The suite on a machine without the corpus is **453 passed, 3 skipped**, and the three skips name the archive they need |

### W15 — The quantitative CT answers only what it can stand behind

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W15-01 | The patient envelope was built in the **wrong plane** | ✅ done | *(this commit)* | 2026-12-02 | the sliding window sees the air around the patient, and a patch of that air is not what the network was trained on, so the envelope of the patient masks it out. The envelope was built **slice by slice in the first axis**, and the first axis of a NIfTI array is not the axial plane — it is the left-right one. A coronal section leaves the lung **outside** the envelope whenever the scan is cropped through the chest: the lung is open at the edge of the section, the hole filling does not close it, and the lung falls outside the patient. On the whole chest of LUNG1-001 the coronal envelope let the air around the body through and reported **5157 ml** of lung where the lung is 5014 ml. The plane is now **found** rather than assumed — the slices of a CT are its thickest direction, and the anatomy of the header says which axis points head-foot — and it works for a NIfTI file (x, y, z) and for a volume read from DICOM (z, y, x) alike |
| W15-02 | A **speckle** of the network was a lung | ✅ done | *(this commit)* | 2026-12-02 | the cleanup keeps the largest component, and when every component was too small to be a lung it kept the largest anyway *"rather than reporting no lung at all"*. A mask of forty cells became a lung of 0.04 ml, which the report printed as **0.0 ml** with a hundred per cent of it emphysematous: a measurement of nothing, printed as a measurement. Nothing survives the filter now, the answer is a refusal with the reason, and a lung below `MIN_LUNG_VOLUME_ML = 20.0` is refused for the same reason |
| W15-03 | A lung **cut off by the edge of the scan** was the lung volume of the patient | ✅ done | *(this commit)* | 2026-12-02 | the volume of the part of the lung that is in the scan is a real number, and it is not the lung of the patient. When the lung runs into the edge of the scan the answer now carries `lung_volume_ml: null`, `lung_volume_complete: false` and the reason (`lung_cut_off_by_scan_edge`), while the fractions — LAV %, GG %, the mean attenuation — are still reported, because they are ratios **inside** the lung that is there. On the committed chest slice: LAV 5.43 %, GG 12.70 %, mean −805 HU, lung volume **absent** |
| W15-04 | A NumPy volume was measured in the **wrong unit** | ✅ done | *(this commit)* | 2026-12-02 | a `.npy` file holds an array and nothing else — no voxel size — and the measurements of the three CT modalities are millimetres: the volume of the lung, the diameter of a nodule, the size of the tumour. The plugins assumed 1 mm isotropic and printed the result as a measurement. They now **refuse** the volume unless the caller states the voxel size (`voxel_size_mm` or `spacing`), and a NIfTI file still carries it in its header. The classical CT rules were doing the same thing and are fixed with them |
| W15-05 | The **panel** had no way to say *"the lung is partial"* | ✅ done | *(this commit)* | 2026-12-02 | the sidecar learned to report an absent lung volume and the app rendered it as an em dash that says nothing. The panel now headlines *"partial scan"*, the lung volume carries the reason *"cut off by the edge of the scan"*, and the fractions stay where they were. The CT panels also ask for the voxel size — three numbers in millimetres — and say that a NIfTI file carries it, so the fields can stay empty; the payload builder moved to `src/lib/options.ts`, where seven tests hold it to the rule that the voxel size travels when it is stated and does not travel when it is half stated or not a number |

### W16 — The shipped app was not the app that was tested

| ID | Task | Status | Commit | Date | Notes |
|---|---|---|---|---|---|
| W16-01 | The installed sidecar **could not read a NIfTI CT** | ✅ done | *(this commit)* | 2026-12-02 | the GPU leg of the air-gapped end-to-end test runs the sidecar in an environment built from `requirements-sidecar*.txt` — the environment the installers build — and it answered the quantitative CT with *"No module named 'nibabel'"*. The package was in **no** requirements file: the development machine had it because the training environment installs it, so every test passed and the installed app could not read the format its own file dialog offers. `nibabel` is in the sidecar requirements now and in the PyInstaller recipe (the import is inside a function, so the name has to be written there or the failure arrives in the clinic); the training requirements were missing five packages the pipeline imports and are complete now; and a CT emphysema resize that fell back to torch when scikit-image was missing now names the package that is missing |
| W16-02 | A package the app imports but does not install is a **silent** defect | ✅ done | *(this commit)* | 2026-12-02 | nothing checked the requirements against the code, which is why a missing package could ship. `python/tests/test_sidecar_requirements.py` starts the sidecar in a **fresh interpreter**, reads the imports out of every project module that came in — an import inside a function counts, because a lazy import is exactly what hid this one — and holds them against the sidecar requirements and the training requirements, with an explicit table for the packages whose import name differs from their distribution name. It also asserts the NIfTI reader is installed and in the recipe, and that the sidecar's requirements still carry no torch. **4 tests** |
| W16-03 | The app fetched its **typeface from Google** — and the desktop app never showed it | ✅ done | *(this commit)* | 2026-12-02 | the welcome screen says that nothing is sent anywhere, and `index.html` loaded Inter and JetBrains Mono from `fonts.googleapis.com`: a request to a third party on every start, and a request that fails on an air-gapped machine. The desktop app was not showing the font in any case — the content security policy of the Tauri shell allows `'self'` and the loopback, so the request was **blocked** and the packaged app drew the system fallback while the development server drew Inter. The font is carried by the app now (`public/fonts/`, two Inter subsets, 132 KB), the developer monospace is gone — a number is read in a column, and tabular figures keep the column straight without a text-editor font — and `src/lib/offlineAssets.test.ts` holds it: no font CDN, the declared file is shipped, the policy needs none, and the type is not JetBrains/Fira/IBM Plex Mono, and the SIL Open Font License travels with the font. **6 tests** |
| W16-04 | The **app description** promised a fusion assessment the head never produces | ✅ done | *(this commit)* | 2026-12-02 | `src-tauri/tauri.conf.json` — the string the operating system shows in the installed application — read *"fuses the findings into a single respiratory risk assessment"*. The fusion head was never trained and reports no finding (W11-05); every panel, report and model card had been corrected, and the description that leaves the building with the installer had not. It now says what the app does — six modalities, the record of one patient, the fusion head untrained and reporting no finding — and that nothing leaves the machine. Two more interface strings were corrected with it: the survival panel promised a *"risk score and survival estimate"* where the model refuses without the radiotherapy structure set, and the welcome screen said nothing *"is sent anywhere"* where the front end does send the study to the loopback sidecar. |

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
| Windows x64 | CPU | `.msi`, `.exe` (NSIS) | ✅ workflow — run `46269937611` passed |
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
| 2026-11-29 | Plan v1.13 — **W8-13/W8-18/W8-19: the sidecar no longer imports torch.** The five legacy models (breath, chest X-ray classifier, chest X-ray segmenter, spirometry, fusion) were converted to ONNX with verified parity (4.5e-08, 3.0e-07, 6.7e-08, 6.0e-07, 3.0e-07), the torchaudio front end was rewritten in NumPy, the uncertainty module was rewritten in NumPy, the GPU information comes from `nvidia-smi`, and the CUDA runtime is preloaded by full path so the bundled provider finds it. The torch wheel is gone from the base, CUDA and ROCm requirement files and from all three CI legs. The whole flow was then measured on the RTX 5070 with `onnxruntime-gpu` and **no torch**: the CUDA execution provider, ten modalities, 35 FHIR observations, the PDF / DICOM SR / JSON reports — with nothing leaving the machine. The `.pt` checkpoints moved to `python/models_legacy`, which the installer never sees. Two plugins without a trained checkpoint (`trajectory`, `cxr/3d`) were deleted together with their endpoints. The checkpoint pruning was fixed (it deleted the best checkpoint of every run started with a relative `--run-dir`) — see W1-19. The volume-level validation of the CT quantitative model then found the real cause of the over-segmentation and the fix is W3-16 | `6268e6d`, `73b1e83` |
| 2026-11-29 | Plan v1.14 — **W7-23…W7-27: the workstation can conduct a spirometry test itself.** The app reads a spirometer over the serial port (the sidecar owns the port, the shell forwards the samples as Tauri events), finds every forced expiration while the patient blows, grades it the way the ATS/ERS 2019 standard says, checks the repeatability of the session and hands the best accepted effort to the spirometry plugin. The flow analysis is pure TypeScript with 16 tests against independently integrated signals; the acquisition layer has three sources (device, recorded file, synthetic signal) and 12 tests; the session summary has 7 tests. The protocol is documented in `docs/SPIROMETRY_DEVICES.md`. **Two real bugs came out of it**: the spirometry plugin was fed eleven zeros by the workstation's own file format and still answered "Obstructive" with 47 % confidence (the parameter names did not match and a missing parameter became a zero instead of a refusal), and the GOLD staging compared a measured FEV₁ against litre thresholds instead of against the predicted one. The manual entry was broken as well: it handed the sidecar a `blob:` URL, which is not a path the sidecar can read. The `/inference` endpoint now takes the data inline. **W3-18**: the CT quantitative model is shipped in its second version — the lung-mask cleanup turned the volume-level validation around (lung Dice **0.968 mean / 0.924 worst** over 12 held-out scans, lung volume error **20 mL mean / 266 mL worst**; the first version was 0.829 Dice and 2081 mL) and `ct_quant_v2.onnx` replaces `ct_quant_v1.onnx` in the installer | `85ad5c0` |
| 2026-11-29 | Plan v1.15 — **W3-15: the external validation of the CT quantitative model on the COVID-19-CT-Seg cohort.** The finding is a property of the public benchmark and a limitation of the model, and both are now written down. **Half of the benchmark carries no attenuation at all**: the 10 `radiopaedia_*` volumes are stored as 8-bit windowed images (values 0…255), so the model answered "there is no lung" for every one of them — the plugin now **refuses** such a file with a clear reason instead of returning an empty measurement. On the 10 volumes that can be measured the **lung segmentation generalises**: lung Dice **0.932 mean / 0.829 worst** on another scanner and another population, with a lung volume error of 267 ml on average. The **tissue quantification does not**: the dense parenchyma the model reports (723 ml) is 2.6 times the expert infection mask (283 ml) and the overlap is only 0.315 — the model was never trained to tell an infection from the ground glass around it. The ground-glass percentage of a COVID patient must not be read as the extent of the infection, and the model card says so | `803e1b9` |
| 2026-11-29 | Plan v1.16 — **the last four defects the build and the live session had.** The CI type check failed in **every** installer leg because the frontend tests import `node:test` and `@types/node` was never in `devDependencies` — the tests had never run in CI, so a green tick meant nothing (`b32a934`). The live coaching analysed the **whole session** as one expiration and told the patient "keep going" from the first second; the window is now the effort that is running, the rule is a pure function in `src/lib/spirometry/session.ts` and it has 8 new tests (`ecbacbc`). The macOS leg of the installer build failed on the disk budget because **BSD `df` does not know `--output`** and the root volume of macOS is the sealed system volume — the space a build may use is on `/System/Volumes/Data`; the check is portable now and the macOS leg is green again (`ee3de29`). And the CT corpus records **which kind** of negative every patch is — soft tissue, lung-like attenuation or plain air — so the validation can report the false-positive rate for each kind apart instead of hiding it in one average (`687d42a`) | `be8dbca` |
| 2026-11-29 | Plan v1.17 — **the live session, from the empty panel to the report.** Five defects, all of them found by running the app rather than by reading it. The synthetic test signal played **one** expiration, so the repeatability rule of the ATS/ERS standard could never pass in it — the panel said *"needs at least two maneuvers"* while the coaching asked for *"two more efforts"*. Both copies of the signal (the sidecar's and the front end's) play **three** efforts now, they come out at grade A, the rule passes (the two best FVCs **1 mL** apart), and a Python test asserts that the two copies are **sample for sample identical** so the browser and the sidecar can never show different numbers (W7-29). The live session was only reachable from the *"Record test"* button of the recorder, and the recorder only appeared **after** a file had been analysed — the empty drop zone now carries a *"Conduct the test here"* button (W7-30). Every call to the sidecar went through `invoke`, which does not exist outside the Tauri shell, so the browser preview could show the panels but could not run a single inference, and the status bar showed a **hard-coded** RTX 5070 instead of the machine it was running on: `src/lib/sidecar.ts` now reaches the sidecar over its own **local** HTTP API (always the loopback) and the health and the model list come from the sidecar (W7-31). The spirometry panel showed the output of the regression head as *"FVC 3.00"* while the spirometer had measured 6.64 L, so the reader could not tell the measurement from the estimate — the panel now has a *"measured at the spirometer"* block and a separate *"the model's estimate (not measured)"* block, and the history panel shows the measured values too (W7-32). And the plugin reported every one of its eleven parameters, so the ones a spirometer does not measure came out as **zero** — *"DLCO 0.00"*, which says the patient has no gas transfer; only the parameters that are actually in the record are reported now (W7-33). **All five installer legs are green** — run `46269937611` passed on Linux CPU, Linux CUDA, Linux ROCm, Windows CPU and macOS arm64 | `a21af57` |
| 2026-11-29 | Plan v1.18 — **W3-19: the negative sampler of the CT corpus had two bugs, and the corpus was wrong anyway.** The first rebuild of the corpus came out with **3721 tissue, 0 lung-like and 1 air** out of 3722 negative patches — the mix existed on paper and not in the data. Two defects: the candidates were handed out **pool by pool** and the first four of that list were taken, so the tissue pool swallowed every quota; and the candidate picker drew a random number and used it as a flat index into the **volume** instead of into the **list of the candidate voxels**, so every patch was cut at a random place and the gas pool came back empty every time. Both are fixed, the candidates are now handed out **round robin** over four pools (soft tissue / a cube that holds lung-like attenuation / the gas inside the body / the air around the patient) and the kind of a negative is decided by the **content of the patch** rather than by the voxel it was cut around. Four new tests cover the three failure modes, and the corpus is being rebuilt. A fourth kind ("gas inside the body") was tried and dropped: a 96 mm cube cut around a bubble of bowel gas always holds the wall of the bowel with it, and that wall has the attenuation of lung — so the patch is a `lung_like` patch, which is exactly the hard negative it is meant to be | *(this commit)* |
| 2026-11-29 | Plan v1.19 — **W7-34: the exported report presented the model as the spirometer.** The panel was fixed — the reader of the app sees *"measured at the spirometer"* and *"the model's estimate (not measured)"* as two separate blocks — but the three exporters were not. The **FHIR bundle** built its spirometry Observations from the output of the regression head, which was trained on **synthetic** pulmonary function traces, and gave them the **LOINC codes of FVC, FEV₁ and the ratio**: a bundle sent to another system stated the model's estimate as a measured vital sign of the patient. The PDF report wrote the same numbers under the heading *"Predicted Values (z-scores)"*, in a table with no unit and no warning, and left the measured values out altogether. The DICOM SR carried the pattern and the ratio but none of the measurements. All three now carry the **measured** values with their units; the estimate of the model is either absent or labelled; the pattern carries the clinical note that says it comes from a model trained on synthetic traces; and a parameter that was **not measured** is missing, not a zero. Six new tests cover the three formats. **W7-35**: a spirometry value without a unit is not a measurement — the panel showed *"FVC 6.64"* and *"PEF 7.20"* with no unit, and the ratio as the fraction `0.67` where the ATS/ERS standard reports a percentage; every pulmonary function value now carries its unit and the ratio is a percentage. **W7-36**: the model estimated all eleven parameters it knows and the panel printed all eleven — among them a **maximum voluntary ventilation of 92.94 L/s**, which is physiologically impossible and which the model made up because nobody measured it; the estimate is now shown only for the parameters the spirometer measured. **W7-37**: the panel said *67 %* and the history row said *0.67* — the same number in two formats on two screens of the same app. **W7-38**: `localhost`, `127.0.0.1` and `[::1]` are three different origins to a browser, and the sidecar's CORS policy listed only one of them, so the browser preview was refused on the other two. **W7-39**: the air-gapped end-to-end test now reads the FHIR bundle and checks that the FVC observation carries the **measured** FVC and that the estimate of the model is nowhere in it | *(this commit)* |
| 2026-11-29 | Plan v1.19 — **W3-19: the CT corpus is rebuilt, and the negative mix is real for the first time.** The first rebuild came out with **3721 tissue, 0 lung-like and 1 air** out of 3722 negative patches — the mix existed on paper and not in the data. Two defects: the candidates were handed out **pool by pool** and the first four of that list were taken, so the tissue pool swallowed every quota; and the candidate picker drew a random number and used it as a flat index into the **volume** instead of into the **list of the candidate voxels**, so every patch was cut at a random place and the gas pool came back empty every time. Both are fixed, the candidates are now handed out **round robin** over four pools (soft tissue / a cube that holds lung-like attenuation / the gas inside the body / the air around the patient) and the kind of a negative is decided by the **content of the patch** rather than by the voxel it was cut around. Four new tests cover the three failure modes. A fourth kind ("gas inside the body") was tried and dropped: a 96 mm cube cut around a bubble of bowel gas always holds the wall of the bowel with it, and that wall has the attenuation of lung — so the patch is a `lung_like` patch, which is exactly the hard negative it is meant to be. **The new corpus: 1064 of the 1228 volumes (164 have no lung voxels), 6911 train / 1538 val / 1492 test patches, 25 GB, and the negative mix is 1771 tissue / 1105 lung-like / 777 air.** The retrain is running in `runs/ct_quant_v3` with an absolute `--run-dir` | *(this commit)* |
| 2026-11-30 | Plan v1.20 — **W2-06: the FHIR export is validated by the official validator of the specification, and it was not valid.** The bundle was never checked against FHIR R4 by anything but the exporter's own eyes. It is now validated by the **HAPI FHIR validator** (CLI 9.0.0, `validate -v r4`), which checks the bundle against the R4 XSD. The script (`scripts/validate_fhir.py`) runs **every plugin** on synthetic inputs through the sidecar, asks the sidecar for its export and validates the answer — 44 resources, not a hand-written sample. The validator's own R4 model set is older than the specification (the *official example* of a DiagnosticReport from hl7.org triggers the same *"Unknown element 'note'"* warning), so the script validates that official example first and ignores exactly the warnings it produces there; **every other unknown element fails the run**. The first run found a real defect: `DiagnosticReport.conclusionCode` held a bare `Coding` where FHIR wants a `CodeableConcept`, and the parser answered *"Unknown element 'system' found while parsing"*. The exporter now wraps every conclusion code once, and a unit test holds it there. The bundle of the whole product is valid FHIR R4. **W8-20: the Python test suite never ran in CI.** The workflow built the five installers and ran the frontend tests, but the 200-odd Python tests — the sidecar, the plugins, the exporters, the checkpoint manager, the spirometry device — only ran on the machine that wrote them, which is exactly where they are least likely to fail. A `quality` job now runs the whole Python suite (the CPU wheel of torch is enough; the training tests never touch a GPU), the type check, the frontend tests and the FHIR validation, and the release job waits for it | *(this commit)* |
| 2026-11-30 | Plan v1.21 — **W2-01/02/03/04: the workstation keeps a record of the patient.** Until now the patients, the results and the history lived in the **browser profile** of the machine: the record of a patient disappeared with the profile, there was one copy per profile so two profiles on the same machine disagreed about who the patients were, and **nothing was written down** about what was measured, when, and by which model. The sidecar now owns a **SQLite** database in the data directory of the platform (`%APPDATA%/Stethos`, `~/Library/Application Support/Stethos`, `$XDG_DATA_HOME/stethos`) with the tables `patient`, `encounter`, `study`, `observation`, `report` and `audit_log`, **versioned migrations** (`schema_migrations`, applied in order, an old file is brought up to the current schema and never loses a row) and a repository layer behind `/patients`, `/studies`, `/observations`, `/reports`, `/audit` and `/patients/{id}/timeline`. Two rules hold and they are the rules of the whole project: a **partial update never erases a field that was not sent**, and the `observation` table has a **`measured` flag** — the value a spirometer measured is a measurement and the value a model produced is an estimate, so a parameter that was not measured is **absent** and never a zero. Every write leaves a row in the audit trail, deleting a patient cascades to their studies and observations and still leaves the audit row, and the file belongs to the user alone (`0600`, directory `0700`). **The plan said `sqlx` in Rust; the store is in Python** — the sidecar is the only process that touches the record, so a second copy of the truth in the Rust shell would be a second thing to keep in step with no reader to benefit, and `sqlite3` is in the standard library, so the installer does not grow. **The Timeline view (W2-04)** draws the measured FEV₁, FVC and FEV₁/FVC over time, with the values and the dates under every line, the table of every measurement and the list of the examinations: **only what a device measured is on a line**, the estimate of a model is in the table and labelled *"model's estimate"*, and the panel says plainly that the line is the record of the patient and **not a forecast** — the trajectory model had no trained checkpoint and was deleted (W7-22), and a line a model made up would be worse than no line at all. **W2-05: the FHIR bundle was missing the patient.** Every DiagnosticReport pointed at a `Patient` and an `Encounter` that were **not in the bundle** — a reference that does not resolve is a bundle a FHIR server cannot load. The Patient carries the identifier and the gender and **nothing that is not known**: no name (the app is not a patient administration system) and **no date of birth** — the app knows the age, and a date of birth guessed from an age is a date of birth that is wrong. The age, the height and the weight are **measurements**, so they go into the bundle as Observations with the standard LOINC codes (8302-2, 29463-7, 39156-5). A run that failed writes **no bundle at all**: a bundle that holds a patient and nothing else is not a report of anything. The bundle of the whole product is still valid FHIR R4 under the **official HAPI validator** — 44 resources now, and every one of them is checked. **W2-02 is dropped and written down as dropped**: the encryption at rest is not implemented (the record is protected by the account of the machine, not by a cipher whose key lives in the keyring that unlocked the session), and a clinic that has to satisfy a data-protection regime still needs it | *(this commit)* |
| 2026-11-30 | Plan v1.22 — **W7-40: the live breath panel was fabricating its results.** The panel drew every window's answer with `Math.random()`: a capture of silence and a capture of a real stethoscope were classified independently of the audio, and the reader saw a class label and a probability that no model had produced. The panel now sends each 2 s window to the sidecar — `/inference` with the samples inline, or the Tauri `run_inference_data` command inside the shell — and shows what the model answered; when the call fails, the panel shows the failure and no class. The plugin's `preprocess` accepts the JSON list of samples a live window is, in addition to a NumPy array, a `.npy` and a `.wav`. **W7-41: a label is not a differential diagnosis.** The breath plugin answered every window with *"Crackles detected — consider CHF, pneumonia or fibrosis"* (and *"Urgent evaluation recommended"* for the mixed class) at **25.8 %** confidence, where four classes make chance 25 %. A window whose classes all sit near a quarter carries no information, so the interpretation below a 50 % floor now says the model could not separate the classes and reports **no finding**; above it the interpretation states the class and its probability and names no disease. The model was trained on synthetic waveforms and is not clinically validated, which the panel and the model card already said. **W7-42: two plugins had no trained checkpoint.** `python/plugins/federated.py` and `python/plugins/streaming.py` were dead code that imported torch and Flower, and `streaming.py` fell back to a randomly initialised network; a random answer on a clinical panel contradicts the rule of the project. Both are deleted: `/federated/info` returns `available: false` with the reason, and `/streaming/status` is derived from the real model registry | *(this commit)* |
| 2026-11-30 | Plan v1.23 — **W8-21: the quality gate could not install its own tests.** The first CI run of the new `quality` job (W8-20) failed before a single test ran: `starlette.testclient` needs **httpx**, and the job installed only the sidecar requirements, torch and pytest. httpx was on the development machine as a transitive dependency, so the suite passed locally and the gate failed exactly where it was added to help. The job now installs `pytest httpx` and `requirements-train.txt` lists httpx, so a development environment matches CI. The **second** run found two more of the same kind: the job did not install **torchvision** — the backbone of the CT and the X-ray models is a torchvision network — and three tests read a **corpus that is not in the repository** (`data/` is not committed) without skipping when it is missing. The job installs torchvision now, and the three tests skip themselves when the corpus is not there: the suite has to be green on a fresh clone, otherwise the gate only reports the state of the machine that wrote the tests | *(this commit)* |
| 2026-11-30 | Plan v1.24 — **W7-43: the patient sees a balloon, and the device path works.** The patient blows into a mouthpiece and watches a machine; the number arrives much later. The session now shows a **balloon** that fills with the air the patient has expired while the effort runs and holds the volume of the last effort. It is filled from the **measured** volume of the current effort and from nothing else — no animation runs on its own — and the litres are printed next to it, because a picture of a volume is not a measurement; the scale is written down too (*the balloon is full at 6 L*). The size grows with the cube root of the fraction, because the volume of a balloon grows with the cube of its radius. **W7-44: the device path had four defects, all found by running the app against a device.** The request model of `/spirometry/start` asked for an **integer** flow column while the front end sends `null` when the technician set none — the device path answered **422** with the default settings, and the default settings are the ones a technician starts with. The ports of the machine were only visible inside the Tauri shell, so the device could not be chosen in the browser preview at all; the list and the capture now go over the loopback HTTP API when the app runs outside the shell (`EventSource` on `/spirometry/stream`). Not every serial port is enumerated, and a technician who knows the path of the port was told the device did not exist: the **Device** tab has a field for the path, and the typed path wins over the picked one. And nobody could see what a device actually sends, so the flow column, the unit factor and the baud rate had to be guessed at the bedside: the **Check the device** button opens the port, reads a few seconds and reports how many lines came, how many carried a flow, which were skipped, and shows the raw lines and the flows that were read out of them — the check of the synthetic signal says plainly that **no hardware was read**. Nine new tests, four of them against a **pseudo terminal** that plays the part of a USB spirometer on the desk; the device was also read end to end in the running app: 16 704 samples from a device on `/dev/pts/2`, a maneuver of grade A, and the balloon filling while the patient blew | *(this commit)* |
| 2026-11-30 | Plan v1.25 — **W2-14: the contract between the app and the sidecar is tested from both sides.** The record-store endpoints were covered, but the **inference** path was not: the front end reads the envelope, the `results` of the modality and the fields inside them, and nothing checked that the two sides agree. A field that was renamed on one side would have shown up as an empty panel, and a field that was renamed on the other side as a wrong number. The sidecar now answers a real spirometry record through the real ASGI app, and that answer is compared with a **captured** one (`src/lib/fixtures/sidecar_spirometry.json`) that the front-end test reads and runs through the code of the app — the two sides cannot drift apart without a suite noticing. The contract carries the rule that separates a measurement from an estimate: the **measured values** of the answer are the ones the spirometer produced, the **estimated values** of the model stay under their own name, a parameter that was not measured is **absent** and not a zero, and a failed inference still answers with the same envelope, so the app can show the failure. Ten tests (5 in Python, 5 in TypeScript); the Python suite is at 242 tests and the frontend at 86 | *(this commit)* |
| 2026-11-30 | Plan v1.26 — **W2-05: the care plan of the clinician, and W3-19: the retrained CT model does not win.** A care plan states clinical intent, and the app cannot infer intent — a model that proposed a treatment would be making a clinical decision, and this app does not make clinical decisions. So the plan is **text the clinician writes**: the report panel has a field for it, the record store keeps it (a new table `care_plan`, migration 2, with the author and the status), and the FHIR bundle carries it as a `CarePlan` with the intent exactly as it was written. **A patient without a plan gets a bundle without a CarePlan** — an empty plan with a made-up activity would tell the reader that somebody had planned something, and nobody had; the plan carries no activity either, because an activity nobody wrote down is not in the record either. A withdrawn plan stays in the record and does not go into the export, and the bundle with the plan validates against the official HAPI validator (*"the bundle is valid FHIR R4"*, 39 resources). Eleven new tests. **W3-19: the retrain finished** — 43 epochs, stopped early, the best `val_clinical_score` 0.882540 — and the new graph was exported and measured exactly the way the shipped one was. **It does not win**: on the 12 held-out scans the lung Dice is 0.965 against 0.968, the mean lung volume error −34.9 ml against +19.7 ml, the LAV error 0.324 % against 0.408 %; on the 10 measurable COVID volumes the lung Dice is 0.933 against 0.932, the volume error 287.6 ml against 266.6 ml and the infection Dice 0.302 against 0.315. A retrain that is not better is not a better model, so **`ct_quant_v2` stays in place**; the new graph was taken out of `python/models/` again, because the sidecar takes the newest installed graph of a family and an unvalidated graph must not sit in the model directory. The checkpoint and the two validation reports stay in `runs/ct_quant_v3/` for the next attempt | *(this commit)* |
| 2026-11-30 | Plan v1.27 — **W7-45: the sleep panel shows the night, and says what it cannot show.** A sleep study is read as a **hypnogram** — the stage of every 30 s epoch of the night, drawn as blocks — and the panel had none: it showed the distribution of the stages but not the night itself, and the **AHI was not shown at all**, so a reader could not tell whether the app had measured it, had deliberately left it out, or had lost it. The hypnogram is now drawn from the stages the model predicted, one block per run of epochs in the same stage, the five AASM stages as rows (wake at the top, the deep sleep at the bottom), the hours of the night underneath, and a block that carries its own tooltip (*the stage, the epochs and the minutes*). The picture is drawn from the **predicted** stages and from nothing else: there is **no smoothing and no gap filling**, because a smoothed hypnogram is not the answer of the model any more, and the length of the night comes from the number of epochs the model was given, so the picture and the summary cannot disagree. The rule is a **pure function** (`src/lib/sleep/hypnogram.ts`) with **eight tests**, and an epoch whose stage is not one of the five keeps its own block instead of being dropped — a stage the model named is a stage that was measured, and hiding it would make the picture shorter than the night. The AHI still has **no number**, and now it has a **reason**: the plugin answers `ahi: null` together with the reason — the model stages the epochs of the recording, and the respiratory events are not part of the input, so the AHI has to come from annotated events — and the panel prints that reason in the place where the number would stand. A number that nobody measured would have been a clinical measurement, and the corpus carries no annotations that could produce one; a **Python test** asserts that the answer holds no AHI and no number that could pass for one. The stages have **one colour** everywhere now: the bars of the distribution and the blocks of the picture use the same five colours, so a stage looks the same wherever it is written. The panel was checked against the **real accessibility tree** of the running app, and on a **real recording** (SC4001E0, 2650 epochs, 22.1 h) through a development route of the gallery that sends the file to the local sidecar and renders its answer with the same panel: the evening and the morning are drawn as wake around the sleep period, the deep sleep is in the first cycles and the REM periods later, the summary and the picture agree, and the AHI still stands in its place with its reason | *(this commit)* |
| 2026-11-30 | Plan v1.28 — **four rows of the plan described work that was already shipped, and one described work that will not be done.** The plan is the record of what is left, and a row that is open when the work is finished sends the next reader to build something that already exists — so each of the four was checked against the code before it was closed. **W4-08** (the UI panel and the FHIR mapping of the CT emphysema model) has been in place since W7-04: `CtEmphysemaResult` draws the four patterns, the severity on the 0–5 scale and the dominant subtype, and `_ct_emphysema_observations` writes them as Observations with the RAD category and the model that produced them. **W4-10** (the model card) is generated from the metadata sidecar of the shipped graph, so the card cannot drift away from the weights. **W4-09** (a quantitative LAV % head) is **rescoped, not built**: the LAV % is computed by thresholding the Hounsfield units inside the **predicted lung mask** of the CT quantitative plugin, and the panel says so; a second, learned LAV head inside the emphysema plugin would be a second source of the same number, and two numbers for one measurement is the defect W7-37 was about. **W5-04** (a frozen YASA Transformer with stage and event heads) is **dropped**, and the note now says why the event heads went with it: the Sleep Cassette hypnograms carry no apnoea, hypnoea or arousal annotations, so there is nothing to train an event head on, and an event head with no labels would have been a randomly initialised answer — which is why the AHI has no number and says so (W7-45) | *(this commit)* |
| 2026-11-30 | Plan v1.29 — **W2-15: the plan has to be visible where the record is read, and it does not make a patient "empty".** The care plan (W2-05) was written into the record, kept across updates and exported as a `CarePlan` — and then it was **invisible in the Timeline**, which is where a clinician reads the record of a patient. Worse, the Timeline decided that a patient was **empty** when there were no examinations and no measurements, so a patient whose only record was a plan was told *"nothing recorded for this patient yet"*: the plan the clinician wrote was in the record and the panel said the patient had nothing. The Timeline now carries the plan — the title, the **intent exactly as it was written**, who wrote it and when, and the withdrawn plans in a fold marked *withdrawn*, because a plan that quietly disappeared would look like a plan that never existed. The rule *"does this patient have a record"* is now a **pure function** (`timelineHasContent`), so it can be tested: a study, a measurement **or a plan** makes the record non-empty, and a timeline the store did not answer for (`null`) is not content. **Five new tests** cover exactly that, and when there is no examination yet the panel now says so instead of drawing three empty tracks and a row of em dashes. Verified in the running app on a patient with one active and one withdrawn plan and **no examination**: the plan is drawn, the fold is there, and the panel no longer calls the record empty | *(this commit)* |
| 2026-12-01 | Plan v1.30 — **the README states the three things the app now does, and the one it refuses to do.** The README described the spirometry session but not the **balloon** the patient watches while the effort runs, and it said nothing about the sleep hypnogram, the record of the patient or the care plan — three features a reader of the README would have had to find by opening the app. It now says: the balloon is filled from the **measured** volume and from nothing else; the sleep panel draws a **hypnogram** from the predicted stages with no smoothing and no gap filling, and prints **no AHI**, because the model stages the epochs and the respiratory events are not part of the input; and the record is a **SQLite** database owned by the user alone, whose Timeline draws only what a device measured and whose **care plan** is text the clinician writes and the export carries as a FHIR `CarePlan`. No new behaviour — the README now matches it | *(this commit)* |
| 2026-12-01 | Plan v1.31 — **the verification rows of the plan said 253 Python tests and 86 frontend tests; the suite now holds 254 and 99.** The rows are the evidence a reader checks, so a stale count is a small lie about what was run. The two rows now name the tests that were added with W2-15 and W7-45 — *the AHI the sleep plugin refuses to make up* on the Python side, and *the hypnogram of a night* and *a plan makes the record non-empty* on the frontend side — so the count is the number the suite prints and the list says where the new ones came from | *(this commit)* |
| 2026-12-02 | Plan v1.32 — **W10: the breath model is trained on real recordings, and it was answering with nothing at all.** The breath classifier was the last shipped model trained on synthetic audio, and the plan's premise about the corpus was wrong in two ways: SPRSound is **not on PhysioNet** — it is on GitHub (`SJTU-YONGFU-RESEARCH-GRP/SPRSound`, CC BY 4.0), and the shipped split is **not** by patient, so 162 patients appear in both halves and a split like that measures how well the model knows a patient rather than how well it separates sounds. The corpus is now acquired, prepared with a split of our own (298 training / 75 validation patients), and the model is retrained on it: **macro F1 0.5612** on the held-out patients. **But the retrain was not the finding — the front end was.** The training script built its own spectrogram with `torchaudio` (raw decibels, no `top_db`, no normalisation onto `[0, 1]`) while the runtime has always normalised onto `[0, 1]`, so the model was **asked a question it had never been asked**: the shipped graph answered **every** recording with `[0.26, 0.25, 0.24, 0.25]`. Nothing noticed, because every assertion about the breath model was about the *shape* of the answer, and a flat distribution has the right shape. The training pipeline now calls `plugins.breath_audio.log_mel_spectrogram` — **the same function the sidecar calls** — the architecture lives in one place so the trainer and the exporter cannot drift apart, and **two tests hold it there**: the training spectrogram is the runtime spectrogram bit for bit, and the shipped model answers with a confidence and separates two recordings that are plainly different (the old graph fails that test). What the model cannot do is now written down: the **"both" class is not learnable** at 36 windows, the corpus is **paediatric** (12 007 of 12 016 windows under 18, median age 4) while the workstation is used on adults, and the model was trained on 1.28-second windows and is served whole recordings. **W10-06**: the pulmonary function report carries the **GLI-2012 reference values** — the predicted value, the percentage predicted, the z-score and the limits of normal, with the Quanjer citation — and a value that was not measured is **absent, not zero**. **W10-07**: the printable **visit note** is written by the clinician; the app does not draft it, does not complete it and does not rewrite it. **W9** is written down as fourteen rows for the first time: the 19 published clinical scores and the whole-record export. The verification rows now name the tests that were added — 360 Python tests, 114 frontend tests | ce4e4b0 a96d163 |
| 2026-12-02 | Plan v1.33 — **W11: every shipped model was audited between its training front end and its runtime front end, and four of them did not agree.** The method is the only one that measures the consequence: both chains are run over the real corpus on disk and the answers are compared. A test that only checks the *shape* of an answer cannot see a model that was asked a question it had never been asked — the breath graph answered every recording with `[0.26, 0.25, 0.24, 0.25]` and every assertion about it was about the shape (W10-03). Nine models were audited; **five were already in parity and were left alone**, and **four were not**. **The survival model was served raw features** — two defects, not one: `transform_features` compressed the skewed features **by row** instead of by column (indexing a table with one integer takes a *row*, so nineteen patients had all forty-nine features compressed and the other 403 had nothing compressed at all, while the sidecar compressed the right columns of every patient), and the checkpoint stored the mean and the standard deviation of the **already standardised** table — 0 and 1 — instead of the scaling parameters the sidecar needs. The concordance index of the shipped path was **0.55** where the model was worth **0.64**. Both ends are fixed, the model was retrained and re-exported, and the **cross-validated C-index rose from 0.592 to 0.610 ± 0.045**; the shipped path now reproduces the in-sample number of the checkpoint. **The CT emphysema runtime chain was a different chain**: the padding was substituted before the resize at runtime and after it during training (and the substitution is what turns the padding into air, so the sidecar's crop could not tell the body from the lung and was a no-op), and the sidecar resized the whole frame to 224 while the corpus is stored at 256 and cropped to 224 — a fifth of every slice of this corpus is padding. On the 115 labelled slices the training chain scored macro-F1 **0.753** and the runtime chain **0.733**, with 15 slices changing class. The chain now lives in one place and both sides call it. **The chest X-ray was resized with a different operator**: a float array with `cv2.INTER_AREA` at runtime against a uint8 array with `cv2.INTER_LINEAR` during training, so the two images differed in every pixel. **And two models were saying things they had no right to say.** The fusion head was **never trained** — it carries the seeded initialisation of its architecture — and the panel presented it as a *"Multimodal Risk Assessment"* with a risk level, five probabilities, four contributions and the sentence *"urgent clinical evaluation recommended"*, while the model card claimed in the same breath that it was *"trained on synthetic combinations"* of three synthetic modalities: a training run that never happened. The sidecar now runs the graph (so that the workstation path stays exercised) and reports **no finding** — no risk level, no probability, no contribution, no confidence — and the panel, the PDF, the DICOM SR and the FHIR card all say so instead of printing one. The inhaler technique reported an **absolute peak flow from an uncalibrated recording**: the absolute level of the acoustic envelope depends on the gain of the recording device, and a recording ten times quieter moves the median estimate from 57 L/min to 29 L/min and changes the technique band of **225 of the 287** reference inhalations — a quiet laptop microphone would have told a clinician that a patient inhaled far too fast. The absolute flow, the band and the score are now reported only for a **calibrated** recording and are **absent, not zero**, otherwise; the relative strength of each inhalation is free of the gain and is always reported. Twenty-five new Python tests and eight new frontend tests hold all of it. The verification rows now name them — **380 Python tests**, 122 frontend tests | ce4e4b0 a96d163 58be4bf |
| 2026-12-02 | Plan v1.34 — **W11-08…W11-11: the real path was walked, and three files of the app turned out to be lies.** The audit of W11 asked whether the **models** agree with their training; the next question was whether the app can do what it says it can do with the **files it ships**, and the answer was no three times over. **The app shipped a recording it could not read**: `test-data/breath-high-risk.wav` is a **32-bit IEEE float** WAV — what `soundfile` writes by default, what Audacity writes when "32-bit float" is chosen, what many recorders write — and Python's `wave` module refuses it with *"unknown format: 3"*. The sidecar read PCM and nothing else, so an ordinary recording was turned away with a message that means nothing to the clinician who dropped it. The reader now lives in one place (`plugins/audio_io.py`) and reads PCM (8, 16, 24 and 32 bits), IEEE float (32 and 64 bits) and `WAVE_FORMAT_EXTENSIBLE`; the numbers of the PCM path are exactly the ones the old reader produced, so every file that used to be read is still read to the same sample. **The spirometry file of several patients got a misleading message**: `test-data/spirometry-high-risk.json` holds three patients in the shape of the training corpus, and the workstation read the mapping as **one** visit — so it answered *"no pulmonary function parameters found in this file"* about a file that is full of parameters. It still refuses the file, because the workstation analyses the visits of **one** patient, but it now says what it found. **The cardiothoracic ratio was printed when it could not be measured**: the ratio is the width of the heart over the width of the thorax, and the thorax is the **two lungs together** — so when the segmenter found only one lung, the denominator was the width of the other lung alone and the ratio came out as **0.004**, a number about nothing, printed as a measurement. The ratio is reported only when both lungs were segmented, the area of a lung that was not segmented is **absent** and not a zero, and the answer carries the two warnings that say why; the FHIR bundle carries one observation less for it, and that is the point. **W11-11**: the fusion head reads the breath sounds, the chest X-ray and the spirometry — and nothing else — but the panel listed **every** successful result of the session, so a CT scan appeared in the *"Input Modality Details"* as a card with a title and nothing in it, and the dashboard counted it towards the *"2 modalities to enable"*. The list of the inputs now lives in `src/lib/fusion.ts` and is used by the panel, by the dashboard and by the trigger that runs the head; and the panel no longer offers a *"Re-run Fusion"* button for a head that reports no finding on every run — a button that offers an outcome that cannot arrive would be asking the reader to keep pressing it. The **air-gapped end-to-end test was re-run on the GPU** — `onnxruntime-gpu` 1.23.2 with **no torch** — so both legs are current and both check the PDF, the DICOM SR and the JSON for a fusion risk level that must not be there. Twenty-five new Python tests and five new frontend tests hold all of it. The verification rows now name them — **405 Python tests**, 127 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.35 — **W12: the survival workstation was printing numbers it had not measured.** It was the last workstation that answered *every* patient with the *same* number, and it was three defects in one. **The ensemble score was a constant.** The two risk scores of the ensemble live on different scales, so they were standardised before they were mixed — but the standardisation was done on the **single** score of the patient, and the standard deviation of one number is zero: every patient got an ensemble score of exactly **0.0000**, and the report printed *"Risk: low (score 0.000)"*. **The band was a constant too.** The band is the percentile of the patient in the training cohort and nothing ever computed a percentile, so every patient was *"low risk"* — a clinical statement that no measurement supported. **The tumour features were fabricated.** Five of the seven features of the model are tumour features and come from the gross tumour volume on the radiotherapy structure set; without the structure set the mask was empty, so those five features were **zeros** — a tumour of zero was scored as if it had been measured. The model card claimed the model *"falls back to the clinical and lung features only"*: the shipped feature set has no lung feature at all. All three are fixed. The **out-of-fold** scores of the 5-fold cross-validation now travel with the model in its metadata — every patient of the cohort scored by a model that did not see them — so the ensemble score is a z-score against the cohort, the percentile is the share of the 422 patients the patient ranks above, and the band follows from it; the ONNX graph is unchanged, only the metadata grew. The model now **refuses** without the gross tumour volume: the graph is not run at all, the answer carries `available: false` and the reason, and it carries no score, no band, no percentile and no survival probability. The panel headlines *"not available"* and shows the reason, the dashboard line and the history row say *"no risk reported"*, the PDF says *"Risk: not available"*, the DICOM SR carries a *"not available"* concept and the reason, and the FHIR bundle states no risk at all — an Observation of a risk that was never computed is a finding in the record of the patient. The rule lives in one place (`src/lib/prognostication.ts`): an answer that carries no risk score carries no risk **number** either. The workstation can now **attach the structure set** (a DICOM file, a zip archive or a patient folder that holds one), and the sidecar finds it next to the CT series when the user does not attach it explicitly; the Tauri file dialog is offered **only** in the desktop app, because in a browser there is no path for the sidecar to read. Two smaller defects went with it: a stage the parser could not read (*"stage iiia"*, *"unknown"*) became stage I — the ordinal zero of the scale — and is now a missing value, imputed with the median of the cohort like a missing age; and an imputation median that was missing from the metadata was replaced by a **zero**, so a patient without an age would have been scored as a newborn — the model metadata is now reported as broken instead. Verified on the real cohort: the runtime chain reproduces **all 49 features** of the corpus row of LUNG1-001 to within 0.1 %, the gross tumour volume is 84.1 ml — the volume of the corpus — and the patient is placed at the 53rd percentile of the cohort with an intermediate band. The **air-gapped end-to-end test was re-run on the GPU** — `onnxruntime-gpu` 1.23.2 with **no torch** — so both legs are current and both check that the survival answer carries no risk when the model could not answer: in the sidecar, in the FHIR bundle, in the JSON, in the PDF and in the DICOM SR. The FHIR bundle carries **28** observations now, not the 32 of the last run: the four it lost are the risk the survival model can no longer state, and the count went down because the record got more honest, not because the product lost a feature. Six new Python tests and eleven new frontend tests hold all of it. The verification rows now name them — **411 Python tests**, 138 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.36 — **W13: the honesty sweep went through the models the app has always shipped, and two of them were writing findings without their context.** **The chest X-ray** was the worst: both its models were trained on **synthetic radiographs** and have never seen a real patient — the model card says so, the README says so, and the *answer* did not. The panel printed *"1 findings: Cardiomegaly"* next to a cardiothoracic ratio and a segmentation overlay with nothing that says the networks have never seen a patient; the PDF printed *"Positive Findings: 1"*; the DICOM SR printed the findings and the ratio; and the FHIR bundle wrote an `Observation` of *"Chest X-ray finding: Cardiomegaly"* with *"Abnormal"* and a **CDS Hooks card** that reached a clinical workflow with a warning indicator. A finding without its context reads like a reading of the film, and the spirometry card right next to it in the same file already carried its caveat — the chest X-ray did not. The answer now carries a `clinical_note`, the panel shows it, the PDF prints it, the DICOM SR carries it as its own concept, every FHIR observation of the modality carries it and the summary of the modality says it too. **The breath model** had the same defect in one of its two panels: the classifier was trained on **SPRSound**, a corpus of **paediatric** respiratory recordings, with a split by patient, so its performance on adults is unknown and it is not clinically validated — the live microphone panel said so under every answer, and the panel that reads a **file** did not. Two files, one fact, one of them missing it; the sentence now lives in one place (`src/lib/breath.ts`) and both panels say it. And **the test that reads the PDF could not run in the gate**: the extractor (`pdfminer.six`) was installed on the machine that wrote the test and not in the quality gate, so the check skipped where it mattered — the same failure as W8-21. It is in `requirements-train.txt` and in the CI now, and the air-gapped end-to-end test checks the chest X-ray caveat in the JSON, in the PDF, in the DICOM SR and in the FHIR bundle. **416 Python tests**, 143 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.37 — **W13-04: the note of a modality reached the panel and not the report.** Every modality writes a note that says what its numbers are and what they are **not** — and the note stopped at the screen. The PDF printed it for the spirometry and for nothing else, so a report left the hospital with a cardiothoracic ratio, a lung volume, a sleep efficiency and a dose count and **no sentence** about the models that produced them; the DICOM SR printed it for the spirometry only; the FHIR conclusion carried it for none of the clinical modalities. The note now travels with the modality: the PDF prints it once at the end of every section, the DICOM SR carries it as its own concept, and the conclusion of the FHIR bundle carries it — **one place each, for every modality**, so a new modality cannot be added without its note. The breath model got a note too, because the PDF and the bundle printed a class of sound with no word about the fact that the classifier was trained on children, and the frontend now takes the sentence from the sidecar instead of keeping its own copy. **440 Python tests**, 144 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.38 — **W13-05: the record of a patient made a claim about the models that was false.** The longitudinal PDF — the document that leaves the building with the history of a patient — ended with the sentence *"The value came from a model trained on public data."* That sentence was **true of three models and false of four**: the chest X-ray models and the spirometry pattern head were trained on **synthetic** data generated in-house, the breath classifier was trained on a corpus of **children**, and the fusion head was **never trained**. It also printed the finding of every examination with no sentence about where the finding came from, so a *Cardiomegaly* from a synthetic radiograph sat in the record of a patient as a fact about them. The claim now names every model: public cohorts of measured patients for the CT, the sleep and the inhaler models; **synthetic** data for the chest X-ray and the spirometry pattern; **paediatric** recordings for the breath; and **never trained** for the fusion head. The finding of every examination carries the note of its modality, under the finding, in the table itself. **441 Python tests**, 144 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.39 — **W14: the gate could run fewer tests than it claimed.** The corpora were 96 GB on the development machine, so they were deleted and made reproducible from `scripts/acquire_data.py` and the committed manifest — and the tests that need them **skipped themselves**, which is exactly the failure the plan already has a row about (W8-21): a gate that silently skips reports the state of the machine that wrote the tests. The repository now ships the **real slices** the tests need — a labelled slice of the emphysema corpus, two hours of one sleep recording, the planning CT and the structure set of one patient, and a real chest CT as a NIfTI (41 MB in total, cut by `scripts/make_test_slices.py`) — and `python/tests/real_data.py` resolves the corpus first and the slice second, so the gate is the same on the machine that holds the corpus and on a fresh clone. The survival model's parity tests keep their training checkpoint and cross-validation summary in `python/training_runs/`, and a corpus-free file of **7 tests** runs the shipped graph and the checkpoint over the same rows. A **mutation check** proves the new tests catch both defects the last parity audit found (*"NOTICED the transform compressed the rows"*, *"NOTICED the metadata carried the statistics of the standardised table"*). A test that needs the full corpus says so with a `corpus` marker, so the gate can **name** what it skipped. **453 Python tests**, 151 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.40 — **W15: the quantitative CT reported three things it could not stand behind.** **The patient envelope was built in the wrong plane.** The chest wall closes around the lung in the **axial** plane; the code filled holes in the **coronal** one, where the lung is open at the edge of the section whenever the scan is cropped through the chest. On the whole chest of LUNG1-001 the coronal envelope let the air outside the body through and reported **5157 ml** of lung where the lung is 5014 ml. The plane is now **found** rather than assumed — the slice axis is the thickest spacing or the head-foot axis of the header — so a NIfTI file (x, y, z) and a volume read from DICOM (z, y, x) both work. **A speckle of the network was a lung:** when every component was too small the cleanup kept the largest anyway, so a mask of forty cells became a lung of 0.04 ml, printed as **0.0 ml** with a hundred per cent of it emphysematous; nothing survives the filter now and the answer is a refusal with a reason (`MIN_LUNG_VOLUME_ML = 20.0`). **A lung cut off by the edge of the scan was the lung volume of the patient:** it is now **absent** (`lung_volume_ml: null`, `lung_cut_off_by_scan_edge`) while the fractions over the lung that is there are still reported. **A NumPy volume was measured in the wrong unit:** it carries no voxel size, and the three CT modalities measure millimetres, so they refuse it unless the caller states `voxel_size_mm`. The panel headlines *"partial scan"*, says why the lung volume is missing, and asks for the voxel size (seven frontend tests). On the shipped chest slice: LAV **5.43 %**, GG **12.70 %**, mean **−805 HU**, lung volume absent because the scan cuts the lung | *(this commit)* |
| 2026-12-02 | Plan v1.41 — **W16: the app that was installed was not the app that was tested.** The GPU leg of the air-gapped end-to-end test builds its environment from `requirements-sidecar*.txt` — the environment the installers build — and the quantitative CT answered *"No module named 'nibabel'"*. The package was in **no** requirements file: the development machine had it because the training environment installs it, so every test passed and the installed app could not read the format its own file dialog offers for a CT. It is in the sidecar requirements and in the PyInstaller recipe now (the import is inside a function, so the name has to be written there or the failure arrives in the clinic), the training requirements were missing five packages the pipeline imports, and a resize that fell back to torch when scikit-image was missing now names the package that is missing. `python/tests/test_sidecar_requirements.py` starts the sidecar in a **fresh interpreter**, reads the imports out of every module it loads — a lazy import counts, because a lazy import is exactly what hid this one — and holds them against the requirements, with a table for the packages whose import name differs from the distribution name. **And the typeface left the machine.** The welcome screen says nothing is sent anywhere, and `index.html` fetched Inter and JetBrains Mono from `fonts.googleapis.com`; the desktop app never showed the font anyway, because the content security policy of the Tauri shell allows `'self'` and the loopback — so the packaged app drew the system fallback while the development server drew Inter. The font is carried by the app now (`public/fonts/`, 132 KB, two Inter subsets), the developer monospace is gone (the numbers line up because their figures are **tabular**, not because they are monospaced), and six tests hold it: no font CDN, the declared file is shipped, the policy needs none, the type is not a text-editor font, and the SIL Open Font License travels with the font. The **app description** in `tauri.conf.json` also promised a fusion *"respiratory risk assessment"* the untrained head never produces; it now describes what the app does. Two more places promised the same thing in the interface: the survival panel was described as *"CT of a non-small-cell lung cancer → risk score and survival estimate"* although the model refuses without the radiotherapy structure set, and the welcome screen said that nothing *"is sent anywhere"* while the front end does send the study to the loopback sidecar — both now say what happens. **457 Python tests**, 157 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.42 — **W9-13: the report of a session left the window and disappeared.** The Report view wrote the PDF, the FHIR bundle, the DICOM SR or the JSON to the disk the clinician chose, and **nothing recorded it**: the record store had the `report` table, the `POST /reports` endpoint and the `report` entry of the timeline, and the export never called any of them. The result was a folder of documents with no index, and a record that could not show what had been exported from it. `exportReport` now writes the document into the record — its kind and its path — as soon as the file is written, and a store that cannot be reached does not turn a written report into a failure. The endpoint returns what it wrote (it returned only an id and a timestamp), and the endpoint test exports a report and finds it in the timeline. **457 Python tests**, 157 frontend tests | *(this commit)* |
| 2026-12-02 | Plan v1.43 — **the health answer did not say which version was running.** The air-gapped test printed *"the sidecar is up (device: cpu, version: None)"*: `/health` reported the device, the providers, the plugins and the VRAM, and not the version of the sidecar that answered — so a support call could not start with *"which build is this?"*, and the release could not be checked against the health of the machine. The answer carries `version` now (the version of the application object, so there is one number and not a second copy of it), and a test reads it back. **458 Python tests**, 157 frontend tests | *(this commit)* |
