# Data Processing Addendum

> **Draft for review.** This is a template, not a contract. It has to be
> read and completed by a privacy lawyer and the data protection officer
> of the Customer, and it has to be reconciled with the end user licence
> agreement (`docs/EULA.md`). Bracketed text marks the parts that only
> the parties can fill in.

**Stethos Data Processing Addendum**

**Version:** 0.3, draft
**Date of the draft:** 6 December 2026
**Parties:** [VENDOR LEGAL NAME] (the **Vendor**) and [CUSTOMER LEGAL
NAME] (the **Customer**), each a **Party**.

This addendum is made under the end user licence agreement between the
Parties (the **Agreement**) and forms part of it.

---

## Part A. The local deployment

### A1. The architecture, and what it means for the roles

A1.1 The Software runs entirely on the Customer's own equipment. The
record of a patient is stored in a SQLite database on the Customer's
machine, and the inference runs on that machine. The Vendor hosts no
service, holds no copy of the record, and makes no request to the
Software that would carry the record off the machine.

A1.2 In that deployment the **Customer is the sole controller** of the
Personal Data, and the **Vendor is not a processor** of it. The
Software is a tool that the Customer uses to process Personal Data for
its own purposes.

A1.3 Part A of this addendum is therefore a description of the software
that the Customer's privacy officer needs for their own record of
processing activities, and a set of commitments about what the software
does and does not do. It is not an Article 28 processor agreement,
because there is no processing for the Vendor to do.

A1.4 Part B applies when the Vendor receives Personal Data. That
happens when the Customer gives the Vendor remote access to a machine
for support, when the Customer sends a record to the Vendor for
diagnosis, or in any other circumstance in which the Vendor processes
Personal Data on behalf of the Customer. Part B applies to those
circumstances alone, and it applies even when the Customer did not
expect it.

### A2. What the software does with the Personal Data

| Purpose | Data | Lawful basis to be established by the Customer |
| --- | --- | --- |
| Storage of the clinical record of a patient | Identifiers, clinical narrative, numeric measurements | The basis the Customer holds for the care it gives |
| Computation of a clinical score | The values the clinician entered, and the result | The same basis |
| Local inference | The image, the waveform or the recording the clinician selected, read at the moment of inference | The same basis |
| The audit trail | Who wrote what, when, and the hash of every row | The obligation to keep records, and the obligation to be able to show what happened |
| The provenance of a result | The inputs, the citation and the hash of the rule | The obligation to be able to show the basis of a decision |

A2.1 The Customer is the one who decides the purposes and the means. The
Software applies no purpose of its own, sends nothing anywhere, and
carries no third-party analytics, no telemetry and no advertising.

A2.2 **The Vendor does not know who the patients are.** The Vendor sees
no patient record unless the Customer sends it, and the Customer does
not have to send it.

### A3. The protections the software provides

The technical measures are set out in Annex 2. In summary:

* the clinical narrative of the record is encrypted at rest with
  AES-256-GCM;
* the sidecar answers only the application, through a session token that
  is held with the permissions of the operating system, and it refuses a
  request from a foreign origin;
* a workstation that has an operator is locked, and every write of
  patient data needs a valid operator session;
* the audit trail is append-only and hash-chained, the detail of every
  row is encrypted with the key of the record, and the integrity of the
  chain is checked on every health answer;
* the software makes no network call at run time.

### A4. The protections the Customer has to provide

The Customer provides the controls that surround the machine, and
`docs/COMPLIANCE.md` lists them in full: full-disk encryption, a named
operating system account per user, a screen that locks itself, the
backup of the store together with its key, the control of the export
directory, the patch and endpoint protection, and the incident response
plan with the notification clocks of the Applicable Law.

### A5. The rights of the data subject

A5.1 The data subject exercises their rights against the Customer, as
controller. The Software gives the Customer the means to answer them:
the export produces the summary PDF, the two CSV files, the FHIR bundle,
the JSON record and the reports, and every write of the record writes a
row of the trail.

A5.2 **The trail and erasure.** The trail is append-only, and the
patient record can be erased. A deletion of a patient therefore leaves
the rows of the trail that mention that patient. The Customer shall
decide, with its own counsel, what it does with those rows: keep them
with the identifiers stripped, or destroy them and record the
destruction. The Vendor's advice is in `docs/COMPLIANCE.md`, and it is
the same in every deployment: decide the rule **before** the first
patient, and write it into the retention policy.

A5.3 The software does not send Personal Data to the Vendor, and it
cannot answer a request of a data subject by itself. The Customer
answers it.

### A6. The security incident

A6.1 The Vendor shall report to the Customer any security incident
affecting the Software that comes to its attention without undue delay,
and in any event within [SEVENTY-TWO] hours, and shall say what it
knows: what happened, which data may be affected, what the Vendor has
done, and what the Vendor recommends.

A6.2 The Vendor shall not notify a regulator or a data subject of an
incident that concerns the Customer's data, unless the law requires it
or the Customer has authorised it in writing.

A6.3 The Customer shall notify its supervisory authority and its data
subjects within the window its own Applicable Law gives it. The Vendor
shall provide the material it needs: the state of the chain of the
audit trail, the fingerprint of the build, the provenance of each
result, and the operator session that was open when the record was
written.

A6.4 The Vendor shall preserve the evidence of an incident, shall not
modify the audit trail of the affected machine, and shall give the
Customer a copy of everything it holds that concerns the incident.

### A7. Deletion and return

A7.1 When the Agreement ends, the Vendor shall delete or return the
Personal Data it holds, if it holds any, within [THIRTY] days, and shall
confirm it in writing.

A7.2 The Vendor holds the record of the Customer only in the case of
Part B. In the local deployment of Part A, there is nothing for the
Vendor to delete, because nothing was sent.

---

## Part B. The Vendor as a processor

Part B applies to every situation in which the Vendor processes Personal
Data on behalf of the Customer. It is drafted to satisfy Article 28 of
Regulation (EU) 2016/679, and the corresponding provisions of the
Digital Personal Data Protection Act 2023 and the rules made under it.

### B1. The subject matter, the duration, the nature and the purpose

B1.1 **Subject matter.** The support and diagnosis of the Software and,
where the Parties agree it in writing, the analysis of a record that the
Customer sends for that purpose.

B1.2 **Duration.** The term of the Agreement, and any longer period
that the Parties agree in writing for the analysis of a record.

B1.3 **Nature and purpose.** The processing that is necessary to give
the support or to perform the agreed analysis, and nothing else.

### B2. The instructions of the controller

B2.1 The Vendor shall process the Personal Data only on the documented
instructions of the Customer, including with regard to the transfer of
the data to a third country, unless the law requires otherwise. If the
law requires it, the Vendor shall inform the Customer before the
processing, unless that law forbids the information.

B2.2 The Customer's instructions for the support case are: the Vendor
may read the machine's configuration, the logs of the application and
the health answer; the Vendor may not read the clinical content of a
record without a written instruction that names the record and the
purpose.

### B3. The obligations of the processor

B3.1 **Confidentiality.** The Vendor shall ensure that every person who
processes the Personal Data is bound by an obligation of confidentiality
that is at least as strict as clause 8 of the Agreement, shall ensure
that they process it only on the instructions of the Customer, and shall
ensure that they are subject to the duty of confidentiality after the
end of their employment or engagement.

B3.2 **Security.** The Vendor shall implement the measures of Annex 2,
and shall implement any additional measure that the Customer instructs
in writing, where the instruction is reasonable in the light of the risk.

B3.3 **Sub-processors.** The Vendor shall not engage a sub-processor
without the specific or general written authorisation of the Customer.
The sub-processors of the Vendor at the date of this addendum are in
Annex 3. The Vendor shall give the Customer thirty days' notice of a
new sub-processor, and the Customer may object on reasonable grounds
relating to data protection. If the objection cannot be resolved, the
Customer may terminate the affected part of the Agreement and the Vendor
shall refund the fees paid for it.

B3.4 **The rights of the data subject.** The Vendor shall assist the
Customer, taking into account the nature of the processing, by
appropriate technical and organisational measures, in responding to a
request of a data subject under Articles 12 to 22 of the GDPR, and in
the equivalent provisions of the Applicable Law. The Vendor shall not
answer such a request itself, unless the Customer has instructed it to
and the law allows it.

B3.5 **The obligation of Article 32.** The Vendor shall implement the
measures of Annex 2, and shall not reduce them during the term. The
Vendor shall notify the Customer without undue delay if it becomes aware
that the Personal Data has been breached, and shall state what it knows
under clause A6.

B3.6 **The assistance with the obligations of Chapters III and V.** The
Vendor shall assist the Customer, taking into account the nature of the
processing and the information it holds, with:

   a. the security obligations of Article 32;
   b. the breach notification of Article 33;
   c. the data protection impact assessment of Article 35;
   d. the prior consultation of Article 36;
   e. the demonstration of compliance of Article 28(3)(h).

B3.7 **Deletion or return.** The Vendor shall delete or return the
Personal Data under clause A7, and shall delete the working copies
unless the law requires them to be kept.

B3.8 **Audit.** The Vendor shall make available the information needed
for the audit of clause 14.2 of the Agreement, and shall allow an audit
by the Customer or by an auditor that the Customer mandates, on
reasonable notice and under an obligation of confidentiality.

B3.9 **The information about the processing.** The Vendor shall make
available to the Customer the information of Article 28(3)(a) to (f),
and the Vendor's information is in Annex 1 and Annex 2.

### B4. International transfers

B4.1 The Vendor shall not transfer the Personal Data outside the
jurisdiction in which it is processed, and in particular outside the
European Economic Area, unless the transfer is covered by an adequacy
decision of the European Commission, or by the standard contractual
clauses of the European Commission, or by another mechanism the
Applicable Law accepts.

B4.2 Where the transfer is covered by the standard contractual clauses,
the Vendor shall complete the module that applies and shall not change
them.

B4.3 The Vendor shall conduct and document a transfer impact assessment
for every transfer outside the European Economic Area, and shall give
the Customer a summary of it on request.

B4.4 Where the Vendor is established outside the United States and the
Personal Data is protected by the Health Insurance Portability and
Accountability Act, the Vendor shall not transfer the data to a country
that is not covered by the applicable adequacy determination, and shall
tell the Customer whether the Vendor is covered by it.

### B5. HIPAA, where it applies

B5.1 **Where the Customer is a covered entity or a business associate
under the Health Insurance Portability and Accountability Act, and the
Vendor receives protected health information on behalf of the Customer,
the Parties shall execute the business associate agreement that the
Vendor provides on request, and that agreement is incorporated into
this addendum.**

B5.2 The obligations of that agreement are those of Article 164.308 and
164.314 of the rules, and the Vendor shall report a breach of
unsecured protected health information without unreasonable delay and no
later than sixty days after its discovery.

B5.3 The Vendor shall not use protected health information for any
purpose other than the support or the analysis agreed in clause B1, and
shall not sell it, and shall not use it for any marketing.

B5.4 Where the Customer is not a covered entity or a business
associate, HIPAA does not apply to the relationship, and clause B5.1
does not apply.

---

## Annex 1. The details of the processing

| | |
| --- | --- |
| **Subject matter** | Support and diagnosis of the Software; where agreed in writing, the analysis of a record sent by the Customer |
| **Duration** | The term of the Agreement |
| **Nature** | Collection, receipt, examination, analysis, consultation, return and deletion, in each case only of what the Customer sends |
| **Purpose** | To give the support or to perform the agreed analysis, and to keep the Vendor's own record of what it did |
| **Categories of data subjects** | The patients whose data the Customer sends, and the users of the Software |
| **Categories of personal data** | Health data, and the identifiers that accompany it in the record |
| **Special categories** | Health data, and any other special category the Customer sends |
| **Frequency** | On demand, at the request of the Customer |
| **Retention** | The Customer's record of the support case, for [SEVEN] years, and no longer than the law of the Vendor's jurisdiction requires |
| **Sub-processors** | Annex 3 |
| **International transfers** | None, unless clause B4 is agreed in writing for a specific case |

---

## Annex 2. The technical and organisational measures

The measures below are the ones the software implements. They are read
with `docs/COMPLIANCE.md`, which says in full what each of them does and
what it does not do.

| Control | Implementation |
| --- | --- |
| Encryption at rest of the clinical narrative | AES-256-GCM with a per-value nonce; the key from `STETHOS_RECORD_KEY` or from a key file of mode 0600 next to the store |
| Access control of the application | A session token on every route of the sidecar, held with the permissions of the operating system, and a refusal of a request from a foreign origin |
| Authentication of the user | An operator store with a scrypt-stretched PIN, an HMAC-signed operator session, and a refusal of every write of patient data without a valid operator session |
| Integrity of the record of the events | An append-only audit trail, refused at the database level by triggers, and hash-chained with SHA-256; the detail of every row is encrypted, and the chain is checked on every health answer |
| Separation of the environments | No network call at run time; the sidecar binds to the loopback interface; the download of a model is refused with a 410 |
| Recovery | The Customer's own backup, kept with the key, and its restore tested |
| Vulnerability management | The security defects of the software are reported without undue delay and fixed in a release or in a documented mitigation |
| Accountability of the changes | Every rule carries the hash of its source and its citation, and every export carries the fingerprint of the build |

**The measures the software does not provide** are named in
`docs/COMPLIANCE.md`, section 3. The Customer has to provide them, and
its own record of processing activities has to say so.

---

## Annex 3. The sub-processors

The Vendor processes the Personal Data of the Customer **on the
Customer's own equipment** and sends it nowhere. The only persons who
may process it are the Vendor's staff, and they are bound by the
confidentiality duty of clause B3.1.

The following vendors are engaged by the Vendor, and the Customer may
object to any of them on reasonable grounds relating to data
protection:

| Vendor | What it does | Where the data goes |
| --- | --- | --- |
| [HOSTING VENDOR] | [BUILD AND RELEASE PIPELINE] | [NONE / THE BUILDER'S REGION] |
| [PAYMENT PROCESSOR] | [BILLING] | [NONE / THE PROCESSOR'S REGION] |
| [EMAIL VENDOR] | [NOTICES UNDER THE AGREEMENT] | [NONE / THE VENDOR'S REGION] |

A sub-processor that receives the Personal Data of the Customer is
listed here with the region it works in. A vendor that receives nothing
is listed to say that it receives nothing.

---

### The document record

| | |
| --- | --- |
| Status | Draft, for review by a privacy lawyer and by the data protection officer of the first deployment |
| Companions | `docs/EULA.md`, `docs/COMPLIANCE.md` |
| Review | With the first order form, and whenever a technical measure of Annex 2 changes |
