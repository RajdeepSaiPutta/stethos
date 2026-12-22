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
| **Inhaler adherence** | actuations heard vs inhalations heard after them, inhalation technique, peak flow | DPI-Watch (Zenodo 15221786) + Taylor et al. (Zenodo 5016951) | yes — test-subject macro-F1 1.00. The **absolute** peak flow needs a device calibration; without one it is not reported. The model hears the **sounds** of the session: it cannot tell whether the patient inhaled the drug, so the count is of sounds and never of doses |
| **Survival prognosis** | risk score and 1/2/5-year survival for non-small-cell lung cancer | TCIA NSCLC-Radiomics (Lung1), 422 patients | yes — cross-validated C-index 0.610 ± 0.045. It needs the **radiotherapy structure set** for the gross tumour volume; without it the model **refuses** and reports no risk |

### The four original modalities

| modality | what it does | validated |
|---|---|---|
| **Breath sounds** | 4-class lung-sound classifier (normal / crackle / wheeze / both) | **no** — trained on **SPRSound**, a corpus of **paediatric** respiratory recordings, with a split by patient (macro-F1 0.561 on the held-out patients). Its performance on **adults is unknown**, and the "both" class is not learnable at the 36 windows the corpus holds |
| **Chest X-ray** | 14-pathology DenseNet121 + MobileNetV3 U-Net segmenter (lungs, heart, trachea) | **no** — trained on synthetic radiographs. The **image viewer** in the X-Ray Imaging section is separate: it reads and windows the pixels with no model, and it is not behind the research switch |
| **Spirometry** | obstruction pattern, and the GOLD stage of the measured FEV₁ against the GLI-2012 reference value | **no** — the pattern is trained on synthetic flow-volume curves. The **GOLD stage** is not the model's: it is the measured FEV₁ as a fraction of the reference value of the published equations, and without the age, the sex and the height of the patient there is **no stage** |
| **Fusion** | cross-attention fusion of breath + X-ray + spirometry | **no** — the head was **never trained**: it carries the initial weights of its architecture, so it reports **no finding**. The graph runs so that the workstation path stays exercised, but no risk level, probability or contribution is shown, exported or written into a report |

The five clinical workstations are the ones with a clinical validation
behind them. The breath classifier is trained on real recordings now, but it
is **not clinically validated** and it was trained on children; the chest
X-ray and the spirometry pattern were trained on synthetic data, and the
fusion head was never trained. Every card says so plainly — see
[`MODEL_CARDS.md`](MODEL_CARDS.md), which is generated from
the weights themselves and cannot drift away from them.

### The train/serve parity audit

Every shipped model was checked by running its **runtime** front end and its
**training** front end over the same corpus and comparing the result. Four
models did not agree, and all four are fixed:

- **Survival prognosis** was the worst of them: the corpus builder
  compressed the skewed features **by row** instead of by column, and the
  checkpoint stored the mean and the standard deviation of the *already
  standardised* table — 0 and 1 — instead of the scaling parameters the
  sidecar needs. The graph was therefore served raw features. The
  concordance index of the shipped path was **0.55** where the model was
  worth **0.64**. Both ends are fixed and the model was retrained; the
  cross-validated C-index rose from 0.592 to **0.610 ± 0.045**.
- **CT emphysema** substituted the scanner padding *before* the resize at
  runtime and *after* it during training, and resized the whole frame to
  224 while the corpus was stored at 256 and cropped to 224. A fifth of
  every slice is padding. The chain now lives in one place and both sides
  call it.
- **Chest X-ray** resized a float array with `cv2.INTER_AREA` at runtime
  while the trainer resized a uint8 array with `cv2.INTER_LINEAR` — a
  different operator on a different dtype, so the network was shown
  something the corpus never contained.
- **Inhaler technique** reported an absolute peak flow from an uncalibrated
  recording. The absolute level of the acoustic envelope depends on the
  gain of the recording device: a recording ten times quieter moves the
  median estimate from 57 L/min to 29 L/min and changes the technique band
  of **225 of the 287** reference inhalations. The absolute flow, the band
  and the score are now reported only for a calibrated recording — and are
  **absent**, not zero, otherwise. The relative strength of each
  inhalation is free of the gain and is always reported.

Sleep staging, CT quantification and the adherence **event** model were
already in parity and were left alone.

### The files the app ships, and the numbers it cannot measure

The same walk through the **real** path — the sidecar, the files in
`test-data/`, the panels — found three more things that were wrong:

- the app shipped a **recording it could not read**.
  `test-data/breath-high-risk.wav` is a 32-bit IEEE float WAV — what
  `soundfile` writes by default, what Audacity writes when "32-bit
  float" is chosen, what many recorders write — and Python's `wave`
  module refuses it with *"unknown format: 3"*. The sidecar read PCM
  and nothing else, so an ordinary recording was turned away with a
  message that means nothing to the clinician who dropped it. The reader
  now reads PCM (8, 16, 24 and 32 bits), IEEE float (32 and 64 bits) and
  extensible WAV files, and says what it found when it cannot read one;
- the spirometry file of **three patients** was answered with *"no
  pulmonary function parameters found in this file"* — about a file that
  is full of parameters. The workstation analyses the visits of one
  patient, so it still refuses the file, but it now says how many
  patients it holds;
- the **cardiothoracic ratio was printed when it could not be measured**.
  The ratio is the width of the heart over the width of the thorax, and
  the thorax is the *two lungs together* — so on a radiograph where the
  segmenter found only one lung, the ratio came out as **0.004**, a
  number about nothing, printed as a measurement. The ratio is reported
  only when both lungs were segmented; the area of a lung that was not
  segmented is **absent**, not zero, and the answer carries the two
  warnings that say why.

And the **survival workstation** was printing a risk it had not measured.
Every patient came back with the same ensemble score — exactly
**0.0000**, because the standard deviation of a single number is zero —
and with the same band, *"low"*, because no percentile was ever
computed. Five of the seven features of that model are **tumour**
features, and they come from the gross tumour volume on the radiotherapy
structure set; without the structure set they were **zeros**, so a
tumour that was never measured was scored as a tumour of zero.

The workstation now answers in two ways, and only one of them has a
number in it:

- **with the structure set**: the panel headlines the patient's place in
  the training cohort (*"53rd percentile of the 422 patients of the
  cohort"*) and the band that follows from it. The reference is the
  **out-of-fold** scores of the cross-validation — every patient of the
  cohort scored by a model that did not see them — and it travels with
  the model, so the number is the patient's rank in the cohort and not a
  number on a scale of its own;
- **without it**: the model **refuses**. The graph is not run, the
  answer carries `available: false` and the reason, and it carries no
  score, no band, no percentile and no survival probability. The panel
  says *"not available"*, the dashboard and the history row say *"no
  risk reported"*, the PDF says *"Risk: not available"*, the DICOM SR
  carries the reason, and the FHIR bundle states no risk at all.

The structure set is attached in the workstation's options: a DICOM
file, a zip archive or a patient folder that holds one. In the desktop
app the file dialog is offered; in a browser there is no path for the
sidecar to read, so the sidecar also looks for the structure set next to
the CT series.

And **every finding carries the sentence that says where it came from**
— in the panel, in the PDF, in the DICOM SR and in the FHIR bundle. The
chest X-ray models were trained on synthetic radiographs, the breath
classifier was trained on children, the spirometry pattern comes from
synthetic traces: a report that carries a finding without that sentence
states a reading of the patient that nobody made.

The rule holds in the interface as well. Every panel of a modality names
the condition its number exists under, the **row of the modality list**
carries it in the column that is never truncated, and the **report** prints
the note of every modality under its summary line. A number without its
condition is a claim about the patient; the claim is the one thing this
workstation must not make.

### What the quantitative CT will not state

The CT panels measure the lung, and a measurement is only reported when the
scan can support it:

- **a lung cut off by the edge of the scan** is not the lung of the
  patient. When the lung runs into the edge of the volume the panel
  headlines *"partial scan"*, the lung volume is **absent** — not zero —
  with the reason *"cut off by the edge of the scan"*, and the fractions
  that are ratios **inside** the lung that is there (LAV %, GG %, the mean
  attenuation) are still reported;
- **a speckle of the segmentation is not a lung.** A mask below
  `MIN_LUNG_VOLUME_ML = 20.0` is refused with a reason instead of being
  printed as `0.0 ml`;
- **a NumPy volume carries no voxel size**, and the measurements of the CT
  modalities are in millimetres — the volume of the lung, the diameter of a
  nodule, the size of the tumour. A `.npy` file is refused unless the caller
  states `voxel_size_mm` (or `spacing`); the CT panels ask for the three
  numbers and say that a NIfTI file carries them in its header, so the
  fields can stay empty for one.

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

The **numbers are measured**; the obstruction pattern comes from a model that
was trained on synthetic traces and is **not clinically validated** — the app
says so on the screen and in the exported record. The **GOLD stage** is not
the model's: it is the measured FEV₁ as a fraction of the reference value of
the GLI-2012 equations, so it needs the age, the sex and the height of the
patient, and without them there is **no stage** at all — the panel says why.
The exported report follows the same rule: the PDF, the DICOM SR and the
FHIR bundle carry the measured values, and the FHIR Observations never carry
the estimate of the model.

Beside the measured values the panel carries the **reference values** of the
**GLI-2012 equations** (Quanjer et al., *Eur Respir J* 2012;40(6):1324-43) —
the predicted value, the lower and the upper limit of normal and the
z-score of every parameter that was **actually measured**. A parameter that
was not measured has no reference value at all, and when the record does not
hold the age, the sex or the height the equations need, the panel says which
of them is missing instead of printing a number it cannot justify. The
citation travels with the block, so the table on the screen cannot be
separated from the paper it came from.

#### The change since the last measured visit

When the same patient has a **second measured visit**, the panel reports the
change of the FEV₁ with the rule of the **ERS/ATS technical standard of
2022** (Stanojevic et al., *Eur Respir J* 2022;60:2101499): the **FEV1Q**
index of Box 3 — the measured FEV₁ divided by the first percentile of the
FEV₁ of adults with lung disease (0.5 L for men, 0.4 L for women) — and the
change of the index and of the measurement.

The standard publishes **no** number below which a change is significant: an
absolute change of 100 mL or of 10 % "has historically been used", and the
standard says that those limits came from population data in healthy people
and do not generalise to an individual with a disease. The workstation
therefore reports **how much** the FEV₁ changed and in which direction, and
the verdict stays with the clinician. The first visit of a patient has **no**
change — it is not a stable patient, it is a patient with no previous
measurement. The comparison is only ever made between two **measured** visits
of the **same** patient; without a patient in the record, there is no
comparison and the panel says so.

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
- The **visit note** is written by the clinician too, and the app never
  writes a word of it: there is no template, no suggestion, no auto-fill and
  no summary of the session to paste in. What the clinician types is stored
  as it was typed — line breaks included — together with its title, its
  author and whether it is a draft or signed. A note that is not signed stays
  a draft and says so in the record. The *Print the note* button writes that
  text, **unchanged**, onto a printable sheet; it does not add a section,
  correct a sentence or reorder the lines.

### The safety layer

The record of a patient is protected in three ways. Each of them says what it
does and what it does not do, and `docs/COMPLIANCE.md` has the full account.

- **The clinical narrative is encrypted at rest**, with AES-256-GCM and a
  per-value nonce. The key is 32 bytes: it comes from `STETHOS_RECORD_KEY`, or
  from a file of mode 0600 next to the store, or from a new key for a new
  store. The identifiers and the numeric measurements stay in the clear by
  design, because they are the keys of the joins and the axes of the queries.
- **The workstation is locked.** A machine that has never been unlocked says
  so: the header reads "unattended", `/health` reports
  `workstation_locked: false`, and every row of the trail records an empty
  operator. Once an operator exists, the machine is locked, and every write of
  patient data, every export of a patient and every removal of a score asks
  for the operator token. The PIN is stretched with scrypt, the session token
  is signed with HMAC, and the front end keeps it in memory only: a reload
  re-locks the workstation.
- **The trail is append-only and hash-chained.** A trigger refuses `UPDATE`
  and `DELETE` on the `audit_log` table, and every row carries the SHA-256 of
  its own content together with the hash of the row before it, so a removed
  row breaks the chain at the next row. `GET /health` walks the chain and
  recomputes every hash on every answer, so a deployment knows that its trail
  is whole without having to ask for it.

The sidecar refuses every request that does not carry the token of the
session, `/health` included, and it rejects a request from a foreign
`Origin`. The token is a random 43-character secret in a file of mode 0600,
and the shell of the app reads it at run time. It is not in the shipped
bundle, and the CI build fails if it finds it there.

A store written before the encryption was turned on is opened, encrypted and
given its chain, instead of being refused, so that the record of an
installation that upgrades is not lost. A store whose values are encrypted
and whose key is gone is refused, because the record cannot be read without
that key.

### Clinical scores

The **Clinical Scores** view computes **58 published instruments**, grouped
by the part of respiratory practice they belong to:

- **Pneumonia and sepsis** — CURB-65, CRB-65, the Pneumonia Severity Index
  (PSI) and qSOFA.
- **COPD** — BODE, the GOLD grade, the GOLD ABE group, mMRC, CAT, DECAF and
  the DOSE index.
- **Asthma and sleep** — the Asthma Control Test, FeNO interpretation,
  STOP-BANG, the Epworth sleepiness scale and the AASM severity of the
  apnoea–hypopnoea index.
- **Pulmonary embolism** — the Wells score, PERC, the revised Geneva score
  and the simplified PESI.
- **Interstitial lung disease and bronchiectasis** — the GAP index of IPF,
  the Composite Physiologic Index and the FACED score.
- **Pleural disease** — Light's criteria for a pleural exudate.
- **Ventilation and gas exchange** — the arterial blood gas and
  compensation panel, the rapid shallow breathing index, the ROX index, the
  Berlin definition of ARDS and the DLCO severity grade.
- **Function** — the six-minute walk distance, the bronchodilator response
  (ERS/ATS 2022), the ERS/ATS 2022 spirometry pattern and severity, and the
  published reference values: the GLI-2017 transfer factor, the GLI-2021
  static lung volumes, the race-neutral GLI global (2022) spirometry and the
  Hankinson 1999 peak flow and FEF25-75.
- **Prognosis and cancer** — the Charlson index, ECOG performance status,
  the WHO functional class of pulmonary hypertension and the IASLC eighth
  edition lung cancer stage group.
- **Calculators that solve rather than score** — the acid-base solver
  (Winter's formula, the anion gap, the delta ratio and the A-a
  gradient), the smoking history with the Fagerström score and the
  pack-years, the Cockcroft-Gault creatinine clearance, the CKD-EPI 2021
  eGFR, the volume doubling time of a measured lesion, the RV/LV and
  pulmonary artery-to-aorta ratios of a CT, the eight-zone lung
  ultrasound B-line score, the MDR/XDR/PDR classification of an isolate
  and the PAP adherence criterion.

Each of the nine calculators carries the citation of the paper or the
standard it follows, in `python/clinical/toolkit.py`.

The toolkit is a calculator and an interpreter, not a procedure simulator.
It does not perform a bronchoscopy, an EBUS, a thoracentesis or a
cardiopulmonary exercise test, and it does not write a procedure note.

- Every score is a **rule that was published**, implemented once in
  `python/clinical/` together with its citation. The form the app draws is
  the description the sidecar sends, so a form and its rule cannot drift
  apart.
- The sidecar computes the result from the inputs. A caller cannot post a
  number: the endpoint recomputes it from the inputs it was given.
- A score is **derived, not measured**. It is kept in the record with its
  inputs and the whole result so the arithmetic can be checked later, and
  the FHIR bundle carries it as an `Observation` with a note that says so.
  The panel never suggests a treatment; the band is the one the authors
  published, and the clinician decides what to do with it.

### Exporting the record

The *Report* view exports the record of the patient, not only the window:

- **Longitudinal PDF** — the patient, every kept clinical score, every
  measurement with its unit and whether it was measured or estimated, the
  examinations, the care plan and a provenance page.
- **Measurements CSV** and **clinical scores CSV** — one row per value,
  with the source column that says where each value came from.
- **Record bundle (ZIP)** — the summary PDF, both CSVs, `patient.json`, the
  FHIR bundle and one report per examination, written into
  `<data dir>/exports/` and recorded in the audit trail with its SHA-256.
- **Printable visit note** — the note of the clinician on one sheet, exactly
  as it was written, with the patient, the author and the date on it. It is
  the only export that carries no number of a model and no value the
  clinician did not write: the sheet holds the note and nothing else.

### X-ray imaging

The **X-Ray Imaging** section of the rail is a radiograph viewer, and it
is separate from the chest X-ray **analysis** on purpose.

- It reads a DICOM, PNG, JPEG, TIFF or BMP file and shows the pixels of
  it. **No model runs**, so the viewer is not behind the research switch
  and the viewer produces no finding.
- The **window** is the pair of numbers of the DICOM standard: the
  centre and the width. The viewer opens with the window of the header
  when the file carries one, and the reader may move it. The sidecar
  applies it and sends the picture back, so the picture on the screen
  and the numbers under it always agree.
- The **3-D view** extrudes the single projection into a volume so that
  it can be turned around. That is a rendering of the pixels of the film
  and **not a reconstruction**: the depth of the body is not in a
  radiograph, and the viewer says so under the picture.
- The **header of the file** is shown with the modality, the study, the
  position, the kVp and the exposure. The identifiers of the patient are
  **not** shown: the workstation keeps its patients in a registry of its
  own, and a second identifier read from a file that may belong to
  another study is a way to mix two patients up.

The chest X-ray **analysis** — the 14-pathology classifier, the
segmenter, the cardiothoracic ratio and the lung meshes — is a different
panel, it runs two models that were trained on synthetic radiographs,
and it is behind the research switch. The viewer does not read the film;
the models do, and they are not clinically validated.

### The 3D viewer

- **quad MPR**: axial / sagittal / coronal / 3D volume
- **volume rendering**: 72 additive slices, window/level presets (lung, mediastinum, bone, soft tissue)
- **lung meshes**: built from the segmentation mask (distance transform → bulge heightfield → alpha-mapped surface). The meshes come from a segmenter trained on synthetic radiographs, so they appear only in the research panel
- **render modes**: surface, wireframe, points, volume, **lungs** (anatomical lobes)
- **measurements**: distance (mm), angle (°), ROI
- **colormaps**: radiograph, bone, thermal, hot-iron, mammography, inverted

The viewer works on a single radiograph, and a single projection carries
no depth: the volume the 3-D view builds is the projection extruded with
a small variation. It is a picture of the pixels and not an anatomy, and
the panel says so wherever the view is shown.

## Install

Open a terminal and paste **one command** for your operating system — there
is nothing to download, clone or unzip first. It detects your OS,
CPU architecture, GPU and (on Linux) package manager, downloads the
matching package from the latest [GitHub Release](https://github.com/RajdeepSaiPutta/stethos/releases)
(joining it first if GitHub split it into parts), verifies its SHA-256
checksum, and installs it. It then also downloads the Stethos test data (the
`test-data/` folder of this repository: sample breath sounds, radiographs,
spirometry traces, CT slices and clinical-score placeholders) into your
Downloads folder — `~/Downloads/stethos-test-data/` on Linux/macOS,
`%USERPROFILE%\Downloads\stethos-test-data\` on Windows — so every panel
can be exercised on a machine with no corpus and no patient. Start with
the `README.md` inside that folder.

### Linux & macOS

```bash
curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
```

(`wget -qO- https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash` works too.)

### Windows

Paste this into a terminal — it works in both `cmd.exe` and PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex"
```

(Already in PowerShell? The shorter `irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex` does the same.)

### What the one command picks for you

| your machine | installed |
|---|---|
| Linux x64 on Debian/Ubuntu and derivatives | `.deb` (with `sudo`, falls back to the AppImage without it) |
| Linux x64 on Fedora/RHEL/openSUSE | `.rpm` |
| Linux x64 anywhere else (Arch, …) | `.AppImage`, per-user under `~/.local/bin` |
| macOS on Apple Silicon (arm64) | `.dmg`, app copied to `/Applications` |
| Windows x64 with an NVIDIA card (driver 527.41+) | `-cuda` NSIS installer |
| any other Windows x64 | CPU NSIS installer (MSI if a release carries no `.exe`) |

There is no build for Linux ARM, Intel Macs or Windows ARM64; on those
machines the script says so instead of downloading the wrong thing, and
points at the releases page. Options follow the same one-command shape —
pin a version with `STETHOS_VERSION=v0.4.0` (`curl … | STETHOS_VERSION=v0.4.0 bash`,
`$env:STETHOS_VERSION='v0.4.0'; irm … | iex` on Windows), skip the test
data with `STETHOS_SKIP_TEST_DATA=1`, or re-fetch only the test data with
`STETHOS_TEST_DATA_ONLY=1`.

You can also download the package for your distribution manually from
[GitHub Releases](https://github.com/RajdeepSaiPutta/stethos/releases):

| platform | packages | GPU |
|---|---|---|
| Linux x64 | `.deb`, `.rpm`, `.AppImage` | CPU, NVIDIA CUDA 12, and AMD ROCm 6.1 in one package |
| Windows x64 | `.msi`, `-setup.exe` (NSIS) | CPU, and a separate `-cuda` package for CPU and NVIDIA CUDA |
| macOS arm64 | `.dmg` | CPU (Apple Silicon) |

That is why the Linux script only *reports* the GPU it found: every Linux
package is the one combined build (~2.5 GiB) holding the CPU runtime, the
NVIDIA CUDA 12 runtime and the AMD ROCm 6.1 runtime, and the sidecar
picks the device at run time. The models run on an NVIDIA GPU when the
machine has one and the driver supports CUDA 12.9 (575.51.03 or newer),
on an AMD GPU when the machine has one supported by ROCm 6.1 with the
amdgpu kernel driver, and on the CPU otherwise. The sidecar asks the
driver whether a GPU is really there before it asks ONNX Runtime for a GPU
provider, so the device it reports is the device that runs the models.

The Windows `-cuda` package carries the CPU runtime and the CUDA 12
runtime. The CUDA 12 runtime, cuBLAS and cuDNN 9 come from the
`nvidia-*-cu12` wheels inside the installer, and the sidecar asks
`nvcuda.dll` whether a card is there. The build carries the libraries the
provider links, and the release gate reads the frozen sidecar and refuses
a CUDA build that lost one of them. The GPU path of the Windows build has
**not** been run on Windows hardware in this release: the CPU fallback is
the path that every Windows machine takes today, and `/health` reports
`"device"` so the machine says which one it is on.

Windows ROCm is **not** built: AMD publishes no ROCm wheels for Windows.
macOS ships a CPU build only, with no Metal/MPS path.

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
   contains every modality of the session, not only the first three. The
   same view exports the **whole record** of the patient as a longitudinal
   PDF, a CSV of the measurements or a ZIP bundle. The longitudinal PDF
   prints the finding of every examination with the note of its modality
   beside it, and it names what each model was trained on — the chest
   X-ray and the spirometry pattern on **synthetic** data, the breath
   classifier on a corpus of **children**, the fusion head **not at
   all**.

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
# the survival model needs the clinical information and the structure set:
# without the gross tumour volume it refuses, and it says why
python scripts/stethos_batch.py \
    --input-dir /data/ct --output-dir runs/batch/prognosis \
    --modality prognostication \
    --options '{"age": 68, "gender": "male", "stage": "III", "rtstruct_path": "/data/ct/LUNG1-001/rtstruct.zip"}'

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

It starts the sidecar, creates a patient, runs every modality — on a
synthetic study of each file format, plus a real chest CT and a real
radiograph — exports the FHIR bundle and the PDF / DICOM SR / JSON reports,
and fails if anything in the stack tries to open a connection to the
outside world. The result is printed, one line per check.

Some of the checks need a corpus, and the corpora are 96 GB that are not in
the checkout. The repository therefore ships the **real slices** those
checks read — a labelled slice of the emphysema corpus, two hours of one
sleep recording, the planning CT and the structure set of one patient, and
a real chest CT as a NIfTI — cut from the public corpora by
`scripts/make_test_slices.py`. The tests resolve the corpus first and the
slice second. The few tests that genuinely need the whole cohort carry the
`corpus` marker, so the gate can **name** what it did not run instead of
counting a skip as a pass:

```bash
cd python && python3 -m pytest -q -m "not corpus" -rs
```

The app also carries its own typeface (`public/fonts/`, two Inter subsets):
the interface used to fetch Inter and JetBrains Mono from Google Fonts, a
request to a third party on every start that the content security policy
of the packaged app blocked anyway. Its SIL Open Font License ships with
it, as the licence requires. Six tests in
`src/lib/offlineAssets.test.ts` hold that: no font CDN, the declared file is
shipped, the policy needs none, the type is not a developer monospace, and
the licence travels with the font.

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
│   │   ├── ClinicalScoresPanel.tsx # the 58 published instruments, with citations
│   │   └── Xray3DViewer.tsx      # 3d mpr + volume + lung meshes
├── src-tauri/                 # rust backend + tauri config
├── python/                    # fastapi sidecar
│   ├── api/main.py            # /health, /inference, /fusion, /models, /export
│   ├── clinical/              # the published scores, one source of truth
│   ├── plugins/               # one package per modality
│   │   ├── base/              # checkpointing, trainer, memmap dataset, ONNX export
│   │   ├── ct_quant/  ct_emphysema/  sleep_staging/
│   │   └── adherence/  prognostication/
│   └── models/                # the shipped weights + metadata sidecars
├── scripts/                   # data acquisition, corpus builders, training, batch CLI
├── test-data/                 # real slices of the public corpora + sample inputs
├── docs/                      # the compliance map, the licences and the legal drafts
├── MODEL_CARDS.md             # generated from the shipped weights
├── IMPLEMENTATION_PLAN.md     # the plan and its progress
├── install.sh                 # one-command installer (Linux & macOS)
└── install.ps1                # one-command installer (Windows, PowerShell)
```

### The compliance map and the legal drafts

| Document | What it answers |
| --- | --- |
| [`docs/REGULATORY.md`](docs/REGULATORY.md) | What every feature is, in which jurisdiction, and that nine of them are cleared in no jurisdiction. Generated from the registry, so it cannot drift away from the code |
| [`docs/LICENSING.md`](docs/LICENSING.md) | The licence of every corpus, questionnaire and dependency, and what has to happen before a commercial release |
| [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) | What data the workstation holds, what the software does to protect it, and what a deployment has to add |
| [`docs/EULA.md`](docs/EULA.md) | The end user licence agreement, as a draft for a healthcare IP and regulatory lawyer |
| [`docs/DPA.md`](docs/DPA.md) | The data processing addendum, for the local deployment and for the support case |
| [`docs/BUSINESS.md`](docs/BUSINESS.md) | The entity, the insurance, the export control and the tax |

The four legal documents are **drafts**. They are a technical mapping of
what the software does, and they have to be read and signed by the
professionals who are qualified to advise on them.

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

### The training corpora

The corpora are **not** part of the checkout: they are downloaded into
`data/raw/` by `scripts/acquire_data.py`, verified against a SHA-256
manifest, and every file is recorded with its source URL, its byte count
and its checksum. That manifest is kept in the repository — it is the
provenance of every model — at
[`docs/data-manifest.json`](docs/data-manifest.json):

```bash
python scripts/acquire_data.py --list      # the corpora and their sources
python scripts/acquire_data.py --all       # fetch and verify them
python scripts/acquire_data.py --verify    # check what is on the disk
```

The models themselves do not need the corpora: they are shipped as ONNX
graphs in `python/models/`, and the checkpoints that produced them are in
`python/training_runs/`.
