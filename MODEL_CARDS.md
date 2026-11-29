# Model cards

Every model Stethos ships, with the data it was trained on, the licence of that data and the measured performance. The cards of the ONNX models are generated from their metadata sidecar by `scripts/generate_model_cards.py` — they cannot drift away from the shipped weights.

_Generated on 2026-11-29 from `python/models/`._

> **None of these models is a medical device.** Five of them were trained on synthetic data and carry no clinical validation at all; the six in-house models are validated on public cohorts and are documented as such. The limitations of each model are listed with its card.

| model | task | data | clinical validation |
| --- | --- | --- | --- |
| `adherence_technique_v1` | Estimates the peak inspiratory flow (L/min) of an inhalation from its sound | Inhaler audio and spirometry flow data, Taylor et al. (Zenodo 5016951) | yes (Taylor et al. (Zenodo 5016951), split by participant) |
| `adherence_v1` | Recognises inhaler actuation, inhalation and exhalation in a recording | DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786) | yes (DPI-Watch (Zenodo 15221786), split by subject) |
| `breath_v1` | Classifies a lung-sound recording as normal, crackle, wheeze or both | synthetic lung sounds (10 000 generated waveforms) | **no** (synthetic training data) |
| `ct_emphysema_v1` | emphysema subtype classification + severity regression | Computed Tomography Emphysema Database (University of Copenhagen) | yes (Computed Tomography Emphysema Database, patient-wise split) |
| `ct_quant_v2` | lung segmentation + parenchymal tissue quantification | TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292) | yes (TotalSegmentator v2.0.1, patient-wise split) |
| `cxr_classifier_v1` | Fourteen CheXNet-style pathology classes on a chest radiograph | synthetic radiographs (5 000 generated images) | **no** (synthetic training data) |
| `cxr_segmenter_v1` | Lung, heart and trachea segmentation of a chest radiograph | synthetic radiographs with generated masks | **no** (synthetic training data) |
| `fusion_v1` | One risk level from breath, chest X-ray, spirometry and clinical features | synthetic combinations of the three synthetic modalities | **no** (synthetic training data) |
| `prognostication_v1` | Risk stratification of non-small-cell lung cancer patients from the planning CT, the radiotherapy gross tumour volume and the clinical table | TCIA NSCLC-Radiomics (Lung1) | yes (TCIA NSCLC-Radiomics (Lung1), 5-fold cross-validation over 422 patients) |
| `sleep_staging_v1` | AASM five-stage sleep staging from a 30 s PSG epoch | Sleep-EDF Expanded (Sleep Cassette), PhysioNet | yes (Sleep-EDF Expanded (Sleep Cassette), subject-wise split) |
| `spirometry_v1` | Obstruction pattern and GOLD stage from a pulmonary function test | synthetic PFT traces (50 000 generated curves) | **no** (synthetic training data) |

## `adherence_technique_v1`

**Task.** Estimates the peak inspiratory flow (L/min) of an inhalation from its sound

**File.** `python/models/adherence_technique_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: Inhaler audio and spirometry flow data, Taylor et al. (Zenodo 5016951)
- licence: CC0 1.0
- split: by participant (14 train / 3 validation / 3 test participants)
- citation: Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of inhalation flow profile using audio-based methods to assess inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018.

**Clinical validation.**

- yes — Taylor et al. (Zenodo 5016951), split by participant

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 12.6416 |
| epochs completed | 59 |
| split | by participant (14 train / 3 validation / 3 test participants) |
| licence | CC0 1.0 |
| training data | Inhaler audio and spirometry flow data, Taylor et al. (Zenodo 5016951) |
| citation | Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of inhalation flow profile using audio-based methods to assess inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018. |

**Limitations.**

- The absolute flow estimate depends on the microphone gain of the device; a single reference inhalation on the patient's own device is needed to calibrate it (the plugin exposes that correction).
- Twenty healthy adults performed the reference inhalations, so the model has not seen patients with airflow limitation.
- Only one placebo Ellipta dry-powder inhaler was recorded.

## `adherence_v1`

**Task.** Recognises inhaler actuation, inhalation and exhalation in a recording

**File.** `python/models/adherence_v1.onnx`

**Resident VRAM.** 128 MB

**Training data.**

- dataset: DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786)
- licence: CC BY 4.0
- split: by subject (5 train / 1 validation / 1 test subject)
- citation: Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An Inhaler Sound Dataset. Zenodo; 2025. https://doi.org/10.5281/zenodo.15221786

**Clinical validation.**

- yes — DPI-Watch (Zenodo 15221786), split by subject

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.9249 |
| epochs completed | 30 |
| split | by subject (5 train / 1 validation / 1 test subject) |
| licence | CC BY 4.0 |
| training data | DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786) |
| citation | Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An Inhaler Sound Dataset. Zenodo; 2025. https://doi.org/10.5281/zenodo.15221786 |

**Limitations.**

- Seven healthy adults using one dry-powder inhaler (Symbicort Turbuhaler) recorded in a quiet room; other inhalers, pMDIs and noisy environments are out of distribution.
- A single 2 s window is classified at a time - a session report needs the model to be swept over the whole recording.
- The model detects the sounds of an inhaler session; it cannot tell whether the patient actually inhaled the drug.

## `breath_v1`

**Task.** Classifies a lung-sound recording as normal, crackle, wheeze or both

**File.** `python/models/breath_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: synthetic lung sounds (10 000 generated waveforms)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Clinical validation.**

- **no** — Trained on synthetic data generated in-house. There is no cohort of measured patients behind this model, so it carries no clinical validation at all.

**Measured performance.**

| measure | value |
| --- | --- |
| epochs completed | 1 |
| split | synthetic train/validation split |
| licence | n/a — generated in-house |
| training data | synthetic lung sounds (10 000 generated waveforms) |

**Limitations.**

- Trained on **synthetic** data that was generated in-house, not on measured patient data. The labels are the ones the generator drew, not the findings of a clinician.
- No clinical validation. The numbers in the training report are the performance on the synthetic validation set and say nothing about a real patient.
- The model cannot distinguish a real crackle from a synthetic one that looks like it.
- Use it to exercise the workstation; do not report its findings.

## `ct_emphysema_v1`

**Task.** emphysema subtype classification + severity regression

**File.** `python/models/ct_emphysema_v1.onnx`

**Resident VRAM.** 1536 MB

**Training data.**

- dataset: Computed Tomography Emphysema Database (University of Copenhagen)
- licence: research use, no redistribution
- split: —
- citation: Sorensen L, Shaker SB, de Bruijne M. Quantitative Analysis of Pulmonary Emphysema using Local Binary Patterns. IEEE TMI 2010.

**Clinical validation.**

- yes — Computed Tomography Emphysema Database, patient-wise split

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.7642 |
| epochs completed | 46 |
| licence | research use, no redistribution |
| training data | Computed Tomography Emphysema Database (University of Copenhagen) |
| citation | Sorensen L, Shaker SB, de Bruijne M. Quantitative Analysis of Pulmonary Emphysema using Local Binary Patterns. IEEE TMI 2010. |

**Limitations.**

- Trained on 39 subjects from a single centre with a GE scanner.
- Slice-level labels: the model classifies the dominant pattern of the slice, not the extent of emphysema in the whole lung.
- Not validated for contrast-enhanced or low-dose CT.

## `ct_quant_v2`

**Task.** lung segmentation + parenchymal tissue quantification

**File.** `python/models/ct_quant_v2.onnx`

**Resident VRAM.** 2048 MB

**Training data.**

- dataset: TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292)
- licence: CC BY 4.0
- split: —
- citation: Wasserthal S, et al. TotalSegmentator: robust lung and airway segmentation. Radiology: Artificial Intelligence 2023.

**Clinical validation.**

- yes — TotalSegmentator v2.0.1, patient-wise split
- at full resolution on 12 held-out scans: lung Dice 0.968 on average
- externally, on 10 volumes of COVID-19-CT-Seg (Zenodo 3757476), 10 of the 20 volumes carry Hounsfield units: lung Dice 0.932 on average
- 10 of the external volumes carry no attenuation and could not be scored at all

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.8692 |
| held-out scans validated at full resolution | 12 |
| volume-level lung Dice (mean) | 0.9680 |
| volume-level lung Dice (median) | 0.9800 |
| volume-level lung Dice (worst) | 0.9240 |
| volume-level lung Dice (best) | 0.9840 |
| volume-level lung volume error, mL (mean) | 19.7080 |
| volume-level lung volume error, mL (worst) | 265.8000 |
| volume-level false positive, mL (mean) | 138.3580 |
| volume-level false negative, mL (mean) | 118.6500 |
| volume-level LAV % error (mean) | 0.4080 |
| volume-level GG % error (mean) | 0.5800 |
| volume-level mean-HU error (mean) | -6.3580 |
| external validation cohort | COVID-19-CT-Seg (Zenodo 3757476), 10 of the 20 volumes carry Hounsfield units |
| external volumes scored | 10 |
| external volumes that carry no attenuation | 10 |
| why the other external volumes were skipped | the benchmark stores the other 10 volumes as 8-bit windowed images (values 0-255); the attenuation is not in the files, so no quantitative measurement can be made from them |
| external lung Dice (mean) | 0.9320 |
| external lung Dice (median) | 0.9500 |
| external lung Dice (worst) | 0.8290 |
| external lung Dice (best) | 0.9720 |
| external lung volume error, mL (mean) | 266.5500 |
| external false positive, mL (mean) | 347.9000 |
| external false negative, mL (mean) | 81.3400 |
| external dense-parenchyma vs expert infection Dice (mean) | 0.3150 |
| epochs completed | 39 |
| licence | CC BY 4.0 |
| training data | TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292) |
| citation | Wasserthal S, et al. TotalSegmentator: robust lung and airway segmentation. Radiology: Artificial Intelligence 2023. |

**Limitations.**

- Tissue labels are derived from HU bands inside the expert lung mask, not from an expert reading of the parenchyma - the model learns the quantitative CT conventions, not a radiologist's pattern judgement.
- Single-centre public CT cohort; not validated on contrast-enhanced, low-dose or reconstruction-kernel-different scanners.
- The lung mask is cleaned after the network: it is intersected with the patient envelope and small components are dropped. A scan with an unusual anatomy (a pneumothorax, a chest drain, a large pleural effusion) can lose lung that the envelope does not contain.
- On the external COVID-19 cohort the **lung segmentation holds** (Dice 0.932) but the **tissue quantification does not**: the dense parenchyma the model reports (723 ml on average) is 2.6 times the volume of the expert infection mask (283 ml). The model was never trained to tell infection from the surrounding ground glass, and on a COVID patient the two overlap. Do not read the ground-glass percentage of a COVID patient as the extent of the infection.
- The external validation covers only the 10 of the 20 COVID volumes that carry Hounsfield units; the other 10 are 8-bit windowed images and cannot be measured at all.
- Reports a voxel-level estimate; every result has to be reviewed against the original images before it enters a clinical report.

## `cxr_classifier_v1`

**Task.** Fourteen CheXNet-style pathology classes on a chest radiograph

**File.** `python/models/cxr_classifier_v1.onnx`

**Resident VRAM.** 512 MB

**Training data.**

- dataset: synthetic radiographs (5 000 generated images)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Clinical validation.**

- **no** — Trained on synthetic data generated in-house. There is no cohort of measured patients behind this model, so it carries no clinical validation at all.

**Measured performance.**

| measure | value |
| --- | --- |
| split | synthetic train/validation split |
| licence | n/a — generated in-house |
| training data | synthetic radiographs (5 000 generated images) |

**Limitations.**

- Trained on **synthetic** data that was generated in-house, not on measured patient data. The labels are the ones the generator drew, not the findings of a clinician.
- No clinical validation. The numbers in the training report are the performance on the synthetic validation set and say nothing about a real patient.
- The per-class AUROC of the synthetic validation set says nothing about the performance on a real chest X-ray.
- Use it to exercise the workstation; do not report its findings.

## `cxr_segmenter_v1`

**Task.** Lung, heart and trachea segmentation of a chest radiograph

**File.** `python/models/cxr_segmenter_v1.onnx`

**Resident VRAM.** 256 MB

**Training data.**

- dataset: synthetic radiographs with generated masks
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Clinical validation.**

- **no** — Trained on synthetic data generated in-house. There is no cohort of measured patients behind this model, so it carries no clinical validation at all.

**Measured performance.**

| measure | value |
| --- | --- |
| split | synthetic train/validation split |
| licence | n/a — generated in-house |
| training data | synthetic radiographs with generated masks |

**Limitations.**

- Trained on **synthetic** data that was generated in-house, not on measured patient data. The labels are the ones the generator drew, not the findings of a clinician.
- No clinical validation. The numbers in the training report are the performance on the synthetic validation set and say nothing about a real patient.
- The overlay is a visualisation of the synthetic training signal, not an anatomical delineation of a real chest X-ray.
- Use it to exercise the workstation; do not report its findings.

## `fusion_v1`

**Task.** One risk level from breath, chest X-ray, spirometry and clinical features

**File.** `python/models/fusion_v1.onnx`

**Resident VRAM.** 256 MB

**Training data.**

- dataset: synthetic combinations of the three synthetic modalities
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Clinical validation.**

- **no** — Trained on synthetic data generated in-house. There is no cohort of measured patients behind this model, so it carries no clinical validation at all.

**Measured performance.**

| measure | value |
| --- | --- |
| split | synthetic train/validation split |
| licence | n/a — generated in-house |
| training data | synthetic combinations of the three synthetic modalities |

**Limitations.**

- Trained on **synthetic** data that was generated in-house, not on measured patient data. The labels are the ones the generator drew, not the findings of a clinician.
- No clinical validation. The numbers in the training report are the performance on the synthetic validation set and say nothing about a real patient.
- **The shipped fusion head was never trained** - it carries the initial weights of the architecture. Its risk level carries no information at all.
- It only accepts the three modalities it was built for - breath, chest X-ray and spirometry. The clinical workstations are outside of it on purpose.
- Use it to exercise the workstation; do not report its findings.

## `prognostication_v1`

**Task.** Risk stratification of non-small-cell lung cancer patients from the planning CT, the radiotherapy gross tumour volume and the clinical table

**File.** `python/models/prognostication_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: TCIA NSCLC-Radiomics (Lung1)
- licence: CC BY-NC 3.0
- split: 5-fold cross-validation over 422 patients
- citation: Aerts HJWL et al. Data from the NCI/TCIA lung cancer collection (NSCLC-Radiomics). The Cancer Imaging Archive; 2014.

**Clinical validation.**

- yes — TCIA NSCLC-Radiomics (Lung1), 5-fold cross-validation over 422 patients

**Measured performance.**

| measure | value |
| --- | --- |
| cross-validated ensemble C-index | 0.5918 |
| … its standard deviation | 0.0422 |
| cross-validated DeepSurv C-index | 0.5801 |
| cross-validated Cox PH C-index | 0.5872 |
| selected ridge penalty | 100.0000 |
| weight of the Cox model in the ensemble | 0.5000 |
| in-sample C-index | 0.6429 |
| split | 5-fold cross-validation over 422 patients |
| licence | CC BY-NC 3.0 |
| training data | TCIA NSCLC-Radiomics (Lung1) |
| citation | Aerts HJWL et al. Data from the NCI/TCIA lung cancer collection (NSCLC-Radiomics). The Cancer Imaging Archive; 2014. |

**Limitations.**

- Only patients with non-small-cell lung cancer who were referred for radiotherapy are represented; the model does not apply to early-stage surgery or to other tumour types.
- The imaging features need the gross tumour volume, which comes from the radiotherapy structure set; without it the model falls back to the clinical and lung features only.
- The survival times come from the treatment date of the radiotherapy cohort, so the model is calibrated for that population and not for an arbitrary clinic.
- The cohort is retrospective and single-centre; the cross-validated concordance index is the only honest estimate of performance and it is not a regulatory validation.
- The cross-validated concordance index of the shipped ensemble is 0.59 +- 0.04 (the Cox model alone 0.59, the DeepSurv network alone 0.58). The published models on this cohort reach about 0.63, so this model ranks patients only moderately well and must not be used to make treatment decisions on its own.
- The model uses seven features - age, stage, and the size and attenuation of the gross tumour volume. The full 49-feature table was tried and is *worse* (0.55): with 422 patients the extra features only add variance.
- 22 of the 422 patients have no age in the source table. The missing value is imputed with the median of the training fold; it is never turned into a zero.
- The ridge penalty and the ensemble weight are chosen on the same five folds that produce the reported number, so the number carries the usual few-thousandths of optimism.

## `sleep_staging_v1`

**Task.** AASM five-stage sleep staging from a 30 s PSG epoch

**File.** `python/models/sleep_staging_v1.onnx`

**Resident VRAM.** 512 MB

**Training data.**

- dataset: Sleep-EDF Expanded (Sleep Cassette), PhysioNet
- licence: CC BY 4.0
- split: —
- citation: Kemp B, Ahonen K, et al. Sleep-EDF Expanded. PhysioNet (2018). https://physionet.org/content/sleep-edfx/1.0.0/

**Clinical validation.**

- yes — Sleep-EDF Expanded (Sleep Cassette), subject-wise split

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.7915 |
| epochs completed | 16 |
| licence | CC BY 4.0 |
| training data | Sleep-EDF Expanded (Sleep Cassette), PhysioNet |
| citation | Kemp B, Ahonen K, et al. Sleep-EDF Expanded. PhysioNet (2018). https://physionet.org/content/sleep-edfx/1.0.0/ |

**Limitations.**

- Trained on the Sleep Cassette subset (40 subjects, 80 nights) of Sleep-EDF, which is older equipment and a healthy volunteer cohort.
- Classifies a single 30 s epoch; a full-night hypnogram needs the model to be run over every epoch.
- The corpus carries no respiratory-event annotations, so AHI is not derivable from it and is not reported.

## `spirometry_v1`

**Task.** Obstruction pattern and GOLD stage from a pulmonary function test

**File.** `python/models/spirometry_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: synthetic PFT traces (50 000 generated curves)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Clinical validation.**

- **no** — Trained on synthetic data generated in-house. There is no cohort of measured patients behind this model, so it carries no clinical validation at all.

**Measured performance.**

| measure | value |
| --- | --- |
| epochs completed | 1 |
| split | synthetic train/validation split |
| licence | n/a — generated in-house |
| training data | synthetic PFT traces (50 000 generated curves) |

**Limitations.**

- Trained on **synthetic** data that was generated in-house, not on measured patient data. The labels are the ones the generator drew, not the findings of a clinician.
- No clinical validation. The numbers in the training report are the performance on the synthetic validation set and say nothing about a real patient.
- The GOLD stage is derived from the predicted FEV1/FVC ratio with reference values, so an error in the prediction becomes an error in the stage.
- Use it to exercise the workstation; do not report its findings.

