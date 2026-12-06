# The compliance handbook of the workstation

> **Draft for review.** This document is a technical map of what the
> software does and what a deployment still has to do. It is not legal
> advice, and it is not a compliance certification. A healthcare IP and
> regulatory lawyer, and the privacy officer of the clinic, have to read
> it before the first patient is entered.

This handbook answers three questions:

1. **What data does the workstation hold, and where does it sit?**
2. **What does the software already do to protect that data?**
3. **What does the deployment have to do that the software cannot?**

The third question is the important one. Stethos is a local application on
a clinic machine. It can protect the record on that machine. It cannot
turn the machine into a compliant medical device, and it cannot replace
the policies of a clinic.

---

## 1. The data the workstation holds

| Class | Examples | Where it sits | Encrypted at rest |
| --- | --- | --- | --- |
| Identifiers | Patient id, display name, date of birth, sex, operator name | SQLite store | No, by design (see below) |
| Clinical narrative | Medicines, allergies, comorbidities, study summary and result, observation interpretation, report path, care-plan intent, title and author, visit-note title, body and author, score inputs and result, provenance | SQLite store | **Yes**, AES-256-GCM |
| Numeric measurements | Height, weight, FEV1, FVC, oxygen saturation, every measured value and its unit | SQLite store | No, by design |
| Images and recordings | DICOM files, NIfTI volumes, spirometry traces, audio | The file the clinician selected, read at the moment of inference | No, the file stays where it is |
| Credentials | The PIN of every operator | `operators.json` next to the store, mode 0600 | The PIN is stretched with scrypt, never stored |
| The trail | Who wrote what, when, and the hash of every row | The `audit_log` table of the same store | Hash-chained; the detail of every row is encrypted |
| The build | The fingerprint of the weights and the rules | The binary, and the provenance block of every score | n/a |

**The identifiers are in the clear on purpose.** They are the keys of the
joins and the axes of the queries: a database that cannot join its own
tables is not a database. The clinical narrative is the part that carries
the story of the patient, and that part is encrypted. A deployment that
needs the numbers hidden as well has to put the whole store on an
encrypted volume, and it has to say so in its own risk assessment.

---

## 2. What the software does

### 2.1 Nothing leaves the machine

Every model ships in the installer. `POST /models/download` answers 410
and says why. `/federated/info` answers that federated learning needs a
server and that there is none. The sidecar binds to the loopback
interface, and the application talks to it over the loopback.

There is one exception to configure, and it is deliberate: the licence
check of the build reads no network either. The application is usable on
a machine with no route to the internet, and that is a requirement of the
product, not a happy accident.

### 2.2 The sidecar answers the app and nobody else

The sidecar listens on `127.0.0.1` and requires a session token on
**every** route, including `/health`. The token is a random 43-character
URL-safe secret, created once, in
`~/.local/share/com.rajdeepputta.stethos/session-token`, with mode 0600.
It travels in the header `x-stethos-session`. The app and the sidecar
share it through the environment or through a file.

Two things follow:

* another program on the machine cannot call the sidecar without reading
  the token out of the file of the user;
* a request from a page in a browser is refused when its `Origin` is not
  the application itself, so a web page cannot drive the workstation.
  The preflight request (`OPTIONS`) is exempt, because a browser sends it
  before the real request.

**This is not a login.** It does not identify a person and it does not
authenticate a user. It is the lock of a door that opens onto a local
process. The lock of the workstation itself is the operator PIN below.

### 2.3 The operator lock

A workstation that has never been unlocked is usable, and it says so: the
health answer reports `workstation_locked: false`, the interface says
"unattended", and every row of the trail records an empty operator. That
is the honest state of a fresh machine in a research setting.

The moment an operator exists, the machine is locked:

* the first operator is created through `POST /session/setup`, and only
  once; a workstation that anybody may lock is not locked at all;
* a PIN is stretched with scrypt (N = 2^15, r = 8, p = 1, 32-byte key,
  with an explicit 64 MiB ceiling, because the default ceiling of OpenSSL
  is exactly what this parameter needs and a hash that sits on the limit
  fails on another machine);
* an unlock returns a session token that is signed with HMAC and that
  carries the name of the operator and the time of the unlock;
* every write of patient data requires that token in the header
  `x-stethos-operator`. A write without a valid operator session is
  refused.

**The export of a patient is a write of patient data.** It carries the
record out of the app and onto the disk, in a file that the encryption
of the record does not cover, and it writes a row into the trail. It
asks for the operator, and so does the removal of a score. The report
of the current session and the FHIR bundle ask for it as well.

**What the operator lock does not do.** It does not stop a person who
has the session token of another person from using it. The trail says
which operator session was open. It does not say which human hand was on
the keyboard. In a clinic where several people share one account, the
trail is only as good as the discipline of the people who share it.

### 2.4 Encryption of the record at rest

The clinical narrative is encrypted before it is written, with
**AES-256-GCM** and a per-value nonce. The key is 32 bytes and comes
from one of three places, in this order:

1. `STETHOS_RECORD_KEY`, which holds either 64 hexadecimal characters
   (the key itself) or a passphrase (stretched with scrypt);
2. the file `stethos.key` next to the store, readable by its owner only;
3. a new key, when the store is new, or when the store was written
   before the encryption was turned on.

**The upgrade of a store written before the encryption.** The release
before this one shipped without encryption at rest, so every
installation that upgrades has a store whose clinical narrative is in
the clear and whose key file is not there. The app tells that store
from one whose key is lost: it looks for the marker that every
ciphertext carries.

* A store that holds **no encrypted value** was written before the
  encryption was turned on. The app writes a key for it and encrypts
  what is already in it, so the store is encrypted at rest from the
  moment of the upgrade and not only from the next write. The work runs
  once, and the store records in `store_crypto` that it has run.
* A store that holds an **encrypted value** needs the key that wrote it.
  The app refuses to open it rather than write over it. A lost key is a
  lost record, and the only honest answer is to say so.

**The limits of this control, stated plainly:**

* the encryption is **field level**. The identifiers and the numeric
  measurements stay in the clear;
* the key file sits next to the store. An attacker who can read the
  directory can read both. The control protects against a stolen disk, a
  stolen laptop and a backup that leaves the building. It does not
  protect against an attacker who is already on the machine as the user;
* a passphrase in an environment variable is in the environment of every
  process of that user, and in the shell history if it was typed there;
* there is no key rotation. A deployment that rotates its key has to
  re-encrypt the store outside the application.

### 2.5 The trail is append-only and hash-chained

Every write of the record writes a row in `audit_log`. The schema
refuses `UPDATE` and `DELETE` with a trigger, so a row cannot be edited
or removed through the database. Each row carries the SHA-256 of its own
content together with the hash of the row before it, so a removed row
breaks the chain at the next row.

The detail of every row is encrypted with the key of the store, like the
rest of the clinical narrative. The hash covers the plain text, so the
chain can be recomputed and checked without writing anything, and the
reader of the file sees the action, the entity and the time but not the
detail.

`GET /health` walks the chain and recomputes every hash on every answer.
A deployment knows that its trail is whole without having to ask for it.
The export of a patient carries the fingerprint of the build that wrote
the records.

The rows that were written before the chain existed carry no hash. The
upgrade gives them one: it recomputes the chain of the whole trail from
its first row to its last one, so that the trail of an installation that
upgrades is whole from the beginning and the health answer does not
report a break that nobody made. The triggers are put away for the
length of that work and put back straight after it, and the trail is
append-only again as soon as it is done.

### 2.6 Every result says where it came from

Every clinical score carries a provenance block: the hash of the source
of the rule, the citation, the converted inputs and the time. The PDF
and the JSON export print it. The evidence level of every feature is on
screen and in the export. The app does not claim validation it does not
have, and the export cannot claim it either.

### 2.7 The commercial build is a different build

The commercial distribution refuses the panels whose weights carry a
licence that forbids it, at run time and at package time. The refusal is
a 403 with a reason, not a silent blank.

### 2.8 The third-party runtime inside the installer

The installer carries the runtime the app needs, so that a machine does
not need Python, a package index or a network connection. ONNX Runtime
(MIT), the Python runtime (PSF), NumPy (BSD) and the reference tables
transcribed from `pyspiro` (MIT) travel in every build, and the CUDA
builds add the NVIDIA CUDA 12 runtime, cuBLAS, cuFFT, cuRAND, NVRTC and
cuDNN 9. The NVIDIA libraries are redistributed unmodified, as the CUDA
Toolkit EULA permits for the files in its Attachment A, and the app links
against them without patching them. The sidecar also carries the model
weights; their licences are separate and are recorded in
`python/compliance/licences.py` and in `docs/LICENSING.md`.

The GPU is optional in every build. A machine without an NVIDIA card, or
with a driver older than CUDA 12, runs the same models on the CPU.

---

## 3. What the software cannot do

These are the controls a deployment has to add. None of them can live in
the application, because the application does not own the machine.

| Control | Why the software cannot do it |
| --- | --- |
| Encryption of the whole volume | The application does not own the disk and cannot force the operating system to encrypt it |
| Access control of the operating system | The application does not own the accounts of the machine |
| Screen lock and session timeout of the desktop | The same |
| Backups, and the encryption of the backups | The application does not own the backup |
| Key management in an HSM, and key rotation | The application reads a key; it does not manage one |
| Patch management and endpoint protection | The same |
| Physical security of the machine and of the room | The same |
| The network perimeter and the firewall | The application binds to the loopback and does not configure a network |
| The incident response plan and the notification to the regulator | That is the job of the clinic |
| The business associate agreement with a vendor | Stethos sells to the clinic, and the clinic is the one with the patients |
| Consent, and the lawful basis of the processing | The clinic decides it, with the patient |

---

## 4. The checklist before the first patient

The clinic, not the software, signs this. The software can only report
its own state, and it does: `GET /health` answers with the encryption
state, the state of the chain of the trail, whether the machine is
locked and who the operators are.

1. The machine has a full-disk encryption turned on.
2. The machine has no shared account, and the account that runs the
   workstation is not an administrator.
3. The screen locks itself, and the workstation lock is configured.
4. The operator accounts exist and every person who uses the machine has
   their own operator and their own PIN.
5. `STETHOS_RECORD_KEY` is set from the secret store of the clinic, or
   the key file is on a volume that is backed up with the store.
6. The backups are encrypted, and a restore has been tested.
7. The machine is inside the network of the clinic, and nothing but the
   loopback is exposed.
8. The export directory is a controlled location, because an export is
   a plaintext copy of the record.
9. The retention period is written down and the deletion is a procedure,
   not a hope.
10. The incident response plan names who is told, and within which clock.

---

## 5. The rights of the person whose data it is

The store is a local SQLite file. The clinic holds it, and the clinic
answers to the patient.

| Right | How the deployment answers it |
| --- | --- |
| Access | The export of a patient produces the summary PDF, the two CSVs, the FHIR bundle, the JSON and the reports |
| Rectification | The records are edited through the application, and every edit writes a row of the trail |
| Erasure | There is no endpoint that deletes a patient. Deletion is an operation on the store by the clinic, and it has to be done with the trail in mind: deleting the patient without a record of the deletion leaves a gap |
| Portability | The FHIR bundle and the JSON are the portable formats |
| Restriction | The machine is locked, and the writes need an operator session |

**The deletion gap is real and it is named here.** The trail is
append-only, and the patient record is deletable. The two together mean
that a deletion leaves the trail rows that mention the patient. A clinic
that has to honour an erasure has to decide, with its lawyer, what it
does with the trail rows: keep them with the identifiers stripped, or
destroy the trail of that patient as well and record that it was done.

---

## 6. The clocks of a breach

The software does not report a breach, because the software cannot detect
one. What it gives the incident team is the evidence: the chain of the
trail, the fingerprint of the build, the provenance of every score, and
the operator session that was open when the record was written.

| Regime | The clock that runs |
| --- | --- |
| HIPAA (United States) | Notification to the individual without unreasonable delay and no later than 60 days after the discovery; notification to the Secretary in the same window for a breach of unsecured PHI of 500 or more individuals, and an annual log for a smaller one |
| GDPR (European Union) | Notification to the supervisory authority within 72 hours of becoming aware; notification to the person without undue delay where the breach is likely to result in a high risk to them |
| DPDP Act (India) | Notification to the Data Protection Board and to the affected persons as prescribed, with the personal data breach provisions of the Act |

The order of the clocks differs, and the shortest one governs the
response. The 72-hour clock is the one a clinic cannot recover from by
starting to investigate on Monday.

---

## 7. What the software keeps about its own work

Three records are about the software, not about a patient, and they are
worth knowing about because they are what makes a claim checkable.

* **The provenance of a result.** The hash of the source of the rule, the
  citation, the converted inputs and the time. It is written into the
  export of the patient.
* **The registry of licences.** `python/compliance/licences.py` is the
  single source of truth for the licence of every corpus, form and
  dependency, and `docs/LICENSING.md` is generated from it. The package
  carries a notice that names the corpus of every weight it carries.
* **The registry of the regulatory classification.**
  `python/compliance/regulatory.py` says what every feature is, in which
  jurisdiction, and `docs/REGULATORY.md` is generated from it. It names
  the nine features that are cleared in no jurisdiction.

---

## 8. The words that may not be used

The marketing of a medical workstation is a regulated act. The following
claims are not supported by anything in this repository, and they may not
appear on a page, in a brochure, in a demo, in an invoice or in a
tender response:

* **"FDA-grade", "FDA approved", "FDA cleared".** Nothing in this
  repository is cleared in any jurisdiction. The nine readers are not.
* **"Clinically proven".** No feature of this repository has a clinical
  study behind it. The calculators have a verification against their
  published sources, which is a different claim and is the one that may
  be made.
* **"Validated", "validated accuracy", "state of the art".** The
  evidence level of every feature is in `python/clinical/evidence.py` and
  on the screen. A feature whose level is `experimental_model` may not be
  described as validated, whatever the number it produces.
* **"Diagnostic", "screening", "detects".** The reader panels produce
  findings about a record. They are not diagnoses, and the app does not
  call them diagnoses.

The claims that **are** supported:

* the arithmetic of every calculator is checked against the source it
  cites, and the check is in the test suite;
* every result carries the hash of the rule that produced it;
* every model states the corpus it was trained on and the licence of
  that corpus;
* the workstation makes no network call at run time.

---

## 9. The record of this document

| | |
| --- | --- |
| Status | Draft, for review by a healthcare IP and regulatory lawyer, and by the privacy officer of the first deployment |
| Scope | The software in this repository. It says nothing about the practices of a clinic |
| Companions | `docs/EULA.md`, `docs/DPA.md`, `docs/BUSINESS.md`, `docs/REGULATORY.md`, `docs/LICENSING.md` |
| Review | Whenever the operator layer, the encryption, the trail or the distribution switch changes |

The line between this document and legal advice is the line between
"the software does this" and "the law requires this". This document
answers the first kind of question, and it says plainly where the second
kind of question begins.
