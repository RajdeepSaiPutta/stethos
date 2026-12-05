# The respiratory roadmap, and what of it is in the box

This document answers one question for every item of the respiratory
roadmap: **is it in the installer, and if it is, what exactly does it
do?**

The rules of the project decide the answer. Every clinical value has to
come from a rule somebody published, and every value that was not
measured stays absent. A model that was never trained cannot be
described as if it were, and a feature that needs the internet cannot
ship in a workstation whose whole promise is that nothing leaves the
machine.

So every item below is in exactly one of four states:

| state | what it means |
| --- | --- |
| **shipped** | it is in the installer, it computes a value, and the value comes from a published rule or a trained model that the repository holds. |
| **rule only** | the arithmetic is shipped as a published rule, and it takes values a clinician measured or reads out of an image. The model that would find the finding automatically is **not** shipped. |
| **needs a model** | it needs weights that do not exist. The item is not in the box, and nothing in the app pretends otherwise. |
| **blocked** | it cannot be built under the rules of the project. The reason is named. |

The last section says what it would take to move each item out of its
state. Nothing here is a promise of a date.

---

## 1. Advanced thoracic imaging

| item | state | what it does today |
| --- | --- | --- |
| CT emphysema quantification (LAV %, LAA % −950 HU, HU distribution) | **shipped** | `ct_emphysema` plugin, trained on the Copenhagen CT Emphysema Database, with the volume-level validation that found the over-segmentation (W3-16). |
| CT quantitative analysis (dense tissue, 3D nodule candidates, airway tree, PE clot burden) | **rule only** | `ct_quant` plugin. The dense-tissue head is trained; the nodule, airway and embolism analyses are **geometric rules over the CT**, each with its own tests on synthetic volumes with a known answer. The rules measure what is in the volume; they do not find a lesion a human would miss. |
| Volume doubling time of a measured lesion | **shipped** | `volume_doubling_time` calculator: the exponential doubling time between two examinations, with the Fleischner statement cited. The clinician supplies the two volumes. |
| RV/LV and pulmonary artery-to-aorta ratios | **shipped** | `ct_cardiac_ratios` calculator: both diameters are measured by the reader, and the ratio is reported against the ESC criterion and the CT study of Hansmann. |
| 3D nodule detection and segmentation | **needs a model** | no weights. The CT quantitative plugin reports candidates that are geometrically visible, which is a different claim. |
| ILD texture classification (UIP vs NSIP) | **needs a model** | no weights, and no corpus in the repository. |
| PE clot detection (automatic) | **needs a model** | the `ct_quant` plugin reports a clot-burden *measurement* over a region the reader marked. Automatic detection needs weights. |
| Airway tree Pi10 (mean airway diameter) | **needs a model** | the segmentation is a published rule over the CT; the airway *tree* needs a segmentation model. |
| Pleural effusion volume | **needs a model** | the volume is not estimated today. |
| ETT, central line and tube-tip verification | **needs a model** | not in the box. |

## 2. Pulmonary function and the ICU

| item | state | what it does today |
| --- | --- | --- |
| Spirometry pattern and severity (ERS/ATS 2022) | **shipped** | the z-score rule and the severity grade, with the GLI-2012 reference table shipped inside the installer. |
| Bronchodilator response | **shipped** | the published rule, on the measured values. |
| DLCO severity | **shipped** | the published grade, on the measured value. |
| Six-minute walk test | **shipped** | the distance against the predicted value, and the desaturation rule. |
| Arterial blood gas and the compensation panel | **shipped** | the acid-base rules with the compensation checks. |
| Acid-base solver | **shipped** | Winter's formula, the anion gap with the albumin correction, the delta ratio and the A-a gradient, with the citation. |
| Rapid shallow breathing index, ROX index, Berlin ARDS severity | **shipped** | three published rules on the measured values. |
| Creatinine clearance (Cockcroft-Gault) and eGFR (CKD-EPI 2021) | **shipped** | two calculators, because the drugs of respiratory practice are dosed by them. |
| Flow–volume and volume–time loop morphology | **needs a model** | the spirometry plugin reports the measured values and the rules; it does not classify the shape of the loop. |
| Ventilator waveform analysis | **needs a model** | not in the box. |
| Ventilator and CPAP audio models | **needs a model** | not in the box. |
| Cardiopulmonary exercise testing | **needs a model** | not in the box. |
| ICU scores beyond qSOFA (SOFA, APACHE II, ventilator-free days) | **rule only** | qSOFA is shipped. SOFA and APACHE II are deterministic rules that take measured values, so they are one session of work away, but they are not in the box today and this document does not pretend they are. |

## 3. Acoustic findings and wearables

| item | state | what it does today |
| --- | --- | --- |
| Breath-sound classification (crackle, wheeze, normal) | **shipped** | `breath` plugin, trained on the **SPRSound** corpus of children, with the corrected `adherence` front end and the uncertainty estimate. |
| Inhaler-use technique from audio | **shipped, with the limit stated** | the `adherence` plugin. **It counts sounds, not doses.** The model was trained on a synthetic signal and the panel says so. |
| Sleep staging | **shipped** | `sleep_staging` plugin on the Sleep-EDF cohort. |
| Obstructive sleep apnoea severity | **shipped** | the AHI rule of the AASM. |
| PAP adherence | **shipped** | the four-hour and seventy-per-cent criterion, with the nights in the denominator. |
| Cough classification | **needs a model** | no weights. |
| Snore and positional apnoea | **needs a model** | no weights. |
| Wearable acoustic lung imaging | **needs a model** | no weights, and the sensor is not part of the workstation. |
| Peak inspiratory flow rate for inhaler selection | **rule only** | the flow–inhaler table is a published table, and the spirometry plugin measures the peak flow; the tool that puts the two together is not in the box. |

## 4. Interventional pulmonology

| item | state | what it does today |
| --- | --- | --- |
| Procedure support for bronchoscopy, EBUS and thoracentesis | **needs a model** | not in the box, and deliberately so. The app does not simulate a procedure and does not write a procedure note; the clinician writes every note, and the *Print the note* button prints it unchanged. |

## 5. Infectious disease

| item | state | what it does today |
| --- | --- | --- |
| CURB-65, CRB-65, PSI, qSOFA | **shipped** | four published rules with their citations. |
| Multidrug resistance classification (MDR, XDR, PDR) | **shipped** | the Magiorakos definitions: the count of the antimicrobial categories, the carbapenem, cephalosporin and fluoroquinolone flags, and the refusal to answer when a category was not tested. |
| Antibiogram of the local laboratory | **needs a model** | not in the box. The MDR calculator classifies an isolate; it does not read a susceptibility table and choose an agent. |
| Tuberculosis screening (TST and IGRA interpretation) | **rule only** | the interpretation is a published threshold table. It is not in the box today. |
| Sepsis bundles and the hour-1 bundle | **rule only** | qSOFA is shipped; the bundle checklist is not. |

## 6. Clinical decision support

| item | state | what it does today |
| --- | --- | --- |
| The 58 published instruments | **shipped** | every one of them is in the `Clinical Scores` view, with the citation shown, and each one reaches the record, the PDF, the CSV and the FHIR export through one code path. |
| Risk communication and the provenance page | **shipped** | every model states what it was trained on, and the record export carries it. |
| The visit note | **shipped, clinician-written** | the clinician writes it; the app prints it unchanged and never drafts or rewrites a sentence of it. |
| The care plan | **shipped, clinician-written** | the same rule: the clinician writes the plan. |
| Inhaler technique guidance | **shipped** | the `adherence` plugin with its limits stated. |
| Oxygen prescribing (target saturation, Venturi device) | **rule only** | the rules are published; the tool is not in the box. |
| Vaccination and prevention checks | **rule only** | published schedules; not in the box. |
| Drug interaction checking | **needs a model** and a database that is not in the repository. |
| Guideline retrieval from the internet | **blocked** | see section 8. |

## 7. Environmental exposure and triggers

| item | state | what it does today |
| --- | --- | --- |
| Live AQI, PM2.5 and pollen | **blocked** | the request needs an external API, and the workstation makes no external network call. The client would have to fetch it, and the client is the app. |
| Local exposure log with a pasted value | **rule only** | a clinician can write the AQI of the day into the record, and the app can carry it as a measurement with its source. That is not implemented today. |

---

## 8. Why the environmental API is blocked

Every other item on this list is either a rule, a model or a database.
The environmental API is none of those: it is a **network call to somebody
else's server**, on every visit, to fetch a number that changes by the
hour.

The app's central promise is that **nothing leaves the machine**. That is
not a slogan in the README; it is the reason the models are ONNX graphs
inside the installer, the reason the record is a local SQLite file, and
the reason there is no telemetry. A live AQI call would break it in the
most ordinary way imaginable: the app would start talking to the internet
without the clinician knowing, on a hospital network that may not allow
it, and the value would arrive from a source the app cannot vouch for.

There are two honest ways forward, and both are the user's to choose:

1. **A local import.** The app reads an AQI value the clinician enters,
   or a file the clinic's own system exports, and keeps it with its
   source and its time. Nothing leaves the machine, and the value can be
   traced. This is the way the app handles everything else.
2. **An explicit, opt-in connector.** A settings switch that is off by
   default, that names the server it will talk to, that shows the request
   in the audit trail, and that is documented as the one place where the
   "nothing leaves the machine" rule does not hold. This is a product
   decision with privacy consequences, and it is not one this repository
   makes on its own.

Until one of those is chosen, the item stays blocked, and nothing in the
app pretends to know the air quality outside.

---

## 9. What it would take

| state | what moves an item out of it |
| --- | --- |
| **rule only** → shipped | the rule is written with its citation, a form is added to the registry, a test holds the arithmetic, and the placeholder generator grows an entry. One session of work per rule. The 58 instruments were built this way. |
| **needs a model** → shipped | a corpus with a licence that allows it, a training run, an exported ONNX graph, a parity check against the PyTorch model, an uncertainty estimate, and a statement of what the model was trained on. The repository holds the training code for every model it ships; the missing part is always the **data**, and data cannot be invented. |
| **blocked** → shipped | a decision from the user about the network rule, and the work that follows it. |

## 10. The rules that hold all of this together

- Every clinical value is a **published rule with its citation**, or a
  value a model was trained to produce, with the training set named.
- A value that was **not measured is absent**, never zero.
- A model number is never printed without the condition it was measured
  under.
- The app **never claims a validation the repository does not hold**.
- The printable visit note is **written by the clinician**. The app
  prints it and does not touch it.
- **Nothing leaves the machine**, with the one open question of section 8
  named rather than hidden.
