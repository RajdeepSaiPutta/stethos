# Model cards

Every model Stethos ships, with the data it was trained on, the licence of that data and the measured performance. The cards of the ONNX models are generated from their metadata sidecar by `scripts/generate_model_cards.py` — they cannot drift away from the shipped weights.

_Generated on 2026-11-29 from `python/models/`._

> **None of these models is a medical device.** Five of them were trained on synthetic data and carry no clinical validation at all; the six in-house models are validated on public cohorts and are documented as such. The limitations of each model are listed with its card.

| model | task | data | clinical validation |
| --- | --- | --- | --- |
| `adherence_technique_v1` | Estimates the peak inspiratory flow (L/min) of an inhalation from its sound | Inhaler audio and spirometry flow data, Taylor et al. (Zenodo 5016951) | yes |
| `adherence_v1` | Recognises inhaler actuation, inhalation and exhalation in a recording | DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786) | yes |
| `ct_emphysema_v1` | emphysema subtype classification + severity regression | Computed Tomography Emphysema Database (University of Copenhagen) | yes |
| `ct_quant_v1` | lung segmentation + parenchymal tissue quantification | TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292) | yes |
| `prognostication_v1` | Risk stratification of non-small-cell lung cancer patients from the planning CT, the radiotherapy gross tumour volume and the clinical table | TCIA NSCLC-Radiomics (Lung1) | yes |
| `sleep_staging_v1` | AASM five-stage sleep staging from a 30 s PSG epoch | Sleep-EDF Expanded (Sleep Cassette), PhysioNet | yes |
| `spirometry` | Flow-volume data → obstruction pattern and GOLD stage | synthetic PFT traces (50 000 generated curves) | **no** (synthetic training data) |
| `cxr_pathology` | Chest radiograph → 14 pathology classes | synthetic radiographs (5 000 generated images) | **no** (synthetic training data) |
| `cxr_segmentation` | Chest radiograph → 12 anatomical segmentation maps | synthetic radiographs with generated masks | **no** (synthetic training data) |
| `breath_sounds` | Lung sound recording → 12 classes (normal, crackle, wheeze, …) | synthetic lung sounds (10 000 generated waveforms) | **no** (synthetic training data) |
| `fusion` | Breath + X-ray + spirometry → one risk level | synthetic combinations of the three synthetic modalities | **no** (synthetic training data) |

## `adherence_technique_v1`

**Task.** Estimates the peak inspiratory flow (L/min) of an inhalation from its sound

**File.** `python/models/adherence_technique_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: Inhaler audio and spirometry flow data, Taylor et al. (Zenodo 5016951)
- licence: CC0 1.0
- split: by participant (14 train / 3 validation / 3 test participants)
- citation: Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of inhalation flow profile using audio-based methods to assess inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018.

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

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.9172 |
| epochs completed | 16 |
| split | by subject (5 train / 1 validation / 1 test subject) |
| licence | CC BY 4.0 |
| training data | DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786) |
| citation | Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An Inhaler Sound Dataset. Zenodo; 2025. https://doi.org/10.5281/zenodo.15221786 |

**Limitations.**

- Seven healthy adults using one dry-powder inhaler (Symbicort Turbuhaler) recorded in a quiet room; other inhalers, pMDIs and noisy environments are out of distribution.
- A single 2 s window is classified at a time - a session report needs the model to be swept over the whole recording.
- The model detects the sounds of an inhaler session; it cannot tell whether the patient actually inhaled the drug.

## `ct_emphysema_v1`

**Task.** emphysema subtype classification + severity regression

**File.** `python/models/ct_emphysema_v1.onnx`

**Resident VRAM.** 1536 MB

**Training data.**

- dataset: Computed Tomography Emphysema Database (University of Copenhagen)
- licence: research use, no redistribution
- split: —
- citation: Sorensen L, Shaker SB, de Bruijne M. Quantitative Analysis of Pulmonary Emphysema using Local Binary Patterns. IEEE TMI 2010.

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

## `ct_quant_v1`

**Task.** lung segmentation + parenchymal tissue quantification

**File.** `python/models/ct_quant_v1.onnx`

**Resident VRAM.** 2048 MB

**Training data.**

- dataset: TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292)
- licence: CC BY 4.0
- split: —
- citation: Wasserthal S, et al. TotalSegmentator: robust lung and airway segmentation. Radiology: Artificial Intelligence 2023.

**Measured performance.**

| measure | value |
| --- | --- |
| best validation metric | 0.8327 |
| epochs completed | 25 |
| licence | CC BY 4.0 |
| training data | TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292) |
| citation | Wasserthal S, et al. TotalSegmentator: robust lung and airway segmentation. Radiology: Artificial Intelligence 2023. |

**Limitations.**

- Tissue labels are derived from HU bands inside the expert lung mask, not from an expert reading of the parenchyma - the model learns the quantitative CT conventions, not a radiologist's pattern judgement.
- Single-centre public CT cohort; not validated on contrast-enhanced, low-dose or reconstruction-kernel-different scanners.
- Reports a voxel-level estimate; every result has to be reviewed against the original images before it enters a clinical report.

## `prognostication_v1`

**Task.** Risk stratification of non-small-cell lung cancer patients from the planning CT, the radiotherapy gross tumour volume and the clinical table

**File.** `python/models/prognostication_v1.onnx`

**Resident VRAM.** 64 MB

**Training data.**

- dataset: TCIA NSCLC-Radiomics (Lung1)
- licence: CC BY-NC 3.0
- split: 5-fold cross-validation over 422 patients
- citation: Aerts HJWL et al. Data from the NCI/TCIA lung cancer collection (NSCLC-Radiomics). The Cancer Imaging Archive; 2014.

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

## `spirometry`

**Task.** Flow-volume data → obstruction pattern and GOLD stage

**File.** `python/models/spirometry.pt`

**Training data.**

- dataset: synthetic PFT traces (50 000 generated curves)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Measured performance.**

| measure | value |
| --- | --- |
| — | — |

**Limitations.**

- Trained on **synthetic** spirometry curves, not on measured patient data. The pattern labels of a real test are not validated by this model.
- The GOLD stage is derived from the predicted FEV1/FVC ratio with reference values, so an error in the prediction becomes an error in the stage.
- Use it to exercise the workstation; do not use it to stage a patient until it has been retrained on measured PFT data.

## `cxr_pathology`

**Task.** Chest radiograph → 14 pathology classes

**File.** `python/models/cxr_classifier.pt`

**Training data.**

- dataset: synthetic radiographs (5 000 generated images)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Measured performance.**

| measure | value |
| --- | --- |
| — | — |

**Limitations.**

- Trained on **synthetic** radiographs. The pathology labels are the labels the generator drew, not the findings of a radiologist.
- The per-class AUROC of the synthetic validation set says nothing about the performance on a real chest X-ray.
- Use it to exercise the workstation; do not report its findings.

## `cxr_segmentation`

**Task.** Chest radiograph → 12 anatomical segmentation maps

**File.** `python/models/cxr_segmenter.pt`

**Training data.**

- dataset: synthetic radiographs with generated masks
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Measured performance.**

| measure | value |
| --- | --- |
| — | — |

**Limitations.**

- Trained on **synthetic** radiographs and synthetic masks.
- The overlay is a visualisation of the synthetic training signal, not an anatomical delineation of a real chest X-ray.

## `breath_sounds`

**Task.** Lung sound recording → 12 classes (normal, crackle, wheeze, …)

**File.** `python/models/breath_cnn.pt`

**Training data.**

- dataset: synthetic lung sounds (10 000 generated waveforms)
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Measured performance.**

| measure | value |
| --- | --- |
| — | — |

**Limitations.**

- Trained on **synthetic** lung sounds. The classes are the ones the generator produced, not auscultation findings of a patient.
- The model cannot distinguish a real crackle from a synthetic one that looks like it.
- Use it to exercise the workstation; do not report its findings.

## `fusion`

**Task.** Breath + X-ray + spirometry → one risk level

**File.** `python/models/fusion.pt`

**Training data.**

- dataset: synthetic combinations of the three synthetic modalities
- licence: n/a — generated in-house
- split: synthetic train/validation split

**Measured performance.**

| measure | value |
| --- | --- |
| — | — |

**Limitations.**

- Trained on **synthetic** modality combinations, so its risk level is not calibrated for any population.
- It only accepts the three modalities it was trained on — breath, chest X-ray and spirometry. The clinical workstations are outside of it on purpose.

