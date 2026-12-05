# End User Licence Agreement

> **Draft for review.** This is a template, not a contract. It has to be
> read, changed and signed by a lawyer who is qualified in the
> jurisdiction of the vendor and of the customer, and it has to be
> reconciled with the data processing addendum (`docs/DPA.md`). Bracketed
> text marks the parts that only the parties can fill in.

**Stethos End User Licence Agreement**

**Version:** 0.3, draft
**Date of the draft:** 6 December 2026
**Parties:** [VENDOR LEGAL NAME], a [ENTITY TYPE] incorporated in
[JURISDICTION], with its registered office at [ADDRESS] (the **Vendor**),
and [CUSTOMER LEGAL NAME], a [ENTITY TYPE] organised under the laws of
[JURISDICTION], with its registered office at [ADDRESS] (the
**Customer**).

The Vendor and the Customer are each a **Party** and together the
**Parties**.

---

## 1. What this agreement covers

1.1 This agreement governs the Customer's use of the software called
Stethos: the desktop application, the local sidecar service, the
published clinical calculators and the model readers that the chosen
distribution carries (the **Software**).

1.2 This agreement does not cover the clinical content the Customer
enters into the Software, the patients whose data it holds, or the
clinical decisions the Customer takes with it. Those are the
Customer's, and they stay the Customer's.

1.3 The Vendor's obligations in respect of the processing of personal
data are set out in the data processing addendum (`docs/DPA.md`), which
forms part of this agreement. Where this agreement and the addendum
speak differently about the processing of personal data, the addendum
prevails.

---

## 2. Definitions

2.1 **Applicable Law** means the laws, regulations and regulatory
guidance that apply to the Customer's use of the Software in its
jurisdiction, including, where applicable, the Medical Devices
Regulations 2017 (United Kingdom), Regulation (EU) 2017/745 on medical
devices, the Medical Devices Rules 2017 and the guidance of the Central
Drugs Standard Control Organisation (India), the Federal Food, Drug, and
Cosmetic Act and the guidance of the Food and Drug Administration
(United States), the Health Insurance Portability and Accountability Act
and the rules made under it (United States), Regulation (EU) 2016/679
(General Data Protection Regulation), and the Digital Personal Data
Protection Act 2023 (India).

2.2 **Clearance** means a marketing authorisation, a registration, a
510(k) clearance, a De Novo grant, a CE marking, or any other permission
of a regulator that allows the Software, or a part of it, to be placed
on the market or put into service.

2.3 **Commercial Distribution** means a build of the Software that is
licensed for use in the delivery of clinical care, and that excludes the
features whose licence forbids a commercial use.

2.4 **Personal Data** has the meaning given in the Applicable Law, and
includes health data and any other special category of data.

2.5 **Research Distribution** means a build of the Software that is
licensed for research, teaching and evaluation, and that may carry
features which are not cleared in any jurisdiction.

2.6 **Software** has the meaning given in clause 1.1.

---

## 3. The licence

3.1 Subject to the payment of the fees and to the terms of this
agreement, the Vendor grants the Customer a **non-exclusive,
non-transferable, non-sublicensable licence** to install and use the
Software, for the number of workstations stated in the order form, for
the term of this agreement.

3.2 The licence is granted for use by the Customer's employees and by
its contractors who work under the Customer's control and who are bound
by obligations of confidentiality at least as strict as those in clause
8. The Customer may not make the Software available to any other person.

3.3 The licence covers the Software in the form the Vendor supplies. The
Customer may not reverse engineer, decompile, disassemble or otherwise
attempt to derive the source code of the Software, except to the extent
that this restriction is prohibited by Applicable Law, in which case the
Vendor shall disclose the source code of the relevant part at the
Customer's request and cost.

3.4 No intellectual property in the Software passes to the Customer. The
Vendor retains all rights in the Software, in the clinical calculators,
in the model weights and in the documentation.

3.5 The Customer owns the clinical content it enters into the Software.
The Vendor claims no ownership of it. Nothing in this agreement grants
the Vendor any right to use that content, except as set out in the data
processing addendum.

---

## 4. The two distributions, and what each one is

4.1 The Software is supplied in two forms, and the order form states
which one the Customer has licensed.

4.2 **The Commercial Distribution** carries the published clinical
calculators. Each of them applies a published formula to values the
clinician measured, shows the formula and its citation, and lets the
clinician check the arithmetic. On the basis of the regulatory map in
`docs/REGULATORY.md`, these calculators are classified as non-device
clinical decision support in the United States under section 520(o)(1)(E)
of the Federal Food, Drug, and Cosmetic Act. That classification has
**not** been confirmed by any regulator, and the classification of each
calculator still has to be argued case by case in each jurisdiction
where the Customer uses the Software.

4.3 The Commercial Distribution does **not** carry the model readers.
Every one of them analyses an image, a waveform or a recording and
produces a finding about a patient, and every one of them is a medical
device in the jurisdictions this product is sold into. None of them has
been cleared in any jurisdiction.

4.4 The **Research Distribution** carries the calculators and the model
readers. It is licensed for research, teaching and evaluation. It is
not licensed for the diagnosis or the treatment of patients, and the
Vendor does not warrant it for that purpose.

4.5 The Vendor may change what each distribution carries between
versions, and shall tell the Customer in writing before a change that
removes a feature the Customer uses.

---

## 5. The status of the software, and the responsibility of the clinician

5.1 The Vendor does not warrant, and nothing in this agreement may be
read as a warranty, that the Software is cleared by any regulator, that
it is "FDA approved", "FDA cleared", "FDA-grade", "clinically proven" or
"validated". **No feature of the Software has been cleared in any
jurisdiction.**

5.2 The Software is an **aid** to a qualified clinician and not a
substitute for one. Every output of it is a calculation or a finding
that the clinician reviews, and the clinician remains responsible for
every decision taken with it.

5.3 The Customer shall ensure that:

   a. every person who uses the Software is a qualified health care
      professional acting within their scope of practice and within the
      instructions of the manufacturer;
   b. no output of the Software is used as the sole basis of a decision
      about a patient, and every output is reviewed by a clinician;
   c. the intended use of the Software in the Customer's setting is
      assessed and recorded before the Software is used with patients;
   d. the Software is not used to make a decision about a patient that
      the Software was not intended to support.

5.4 The Vendor's software may be updated. The Vendor may also withdraw
a feature, where a regulator requires it, where a licence of the
underlying data requires it, or where a safety issue is found. Where the
Vendor withdraws a feature, the Vendor shall give the Customer written
notice and a refund of the unused part of the fees.

---

## 6. Acceptable use

6.1 The Customer shall not, and shall not permit any person to:

   a. use the Software for the diagnosis or the treatment of a patient
      with the Research Distribution;
   b. reverse engineer, decompile or attempt to derive the source code,
      except as clause 3.3 allows;
   c. remove, obscure or alter any notice of the licence, the evidence
      level, the citation or the provenance of a result;
   d. use the Software to store or process Personal Data that the
      Customer is not entitled to process, or to upload any Personal Data
      to any service outside the Customer's own controlled environment;
   e. use the Software on a machine that is connected to a public
      network, without the controls of clause 9;
   f. represent, to any person, that the Software has been cleared,
      validated or proven in a way that clause 5.1 forbids.

6.2 The Customer is responsible for the licences of the forms it uses.
The Software ships the arithmetic of a published instrument and not the
form. The Customer that reproduces a form, distributes it to its staff
or embeds it in its own workflow needs its own licence from the rights
holder. The Vendor names the rights holders of the forms it knows in
`docs/LICENSING.md`.

---

## 7. Availability, support and updates

7.1 The Vendor shall make the Software available for the term, and shall
maintain it against the version of the software the Customer licensed.

7.2 Support is provided during the hours and by the channels stated in
the order form. The Vendor shall report a security defect of the
Software that affects the protection of Personal Data without undue
delay after it becomes aware of it, and shall provide a fixed release or
a documented mitigation.

7.3 The Software runs entirely on the Customer's own equipment. The
Vendor provides no hosting of the record, and the record never leaves
the Customer's machine through the Software.

---

## 8. Confidentiality of the Customer's data

8.1 The Vendor holds no Personal Data of the Customer's patients except
where the Vendor acts as a processor under the data processing addendum.
The Vendor shall keep confidential all Personal Data and all information
about the Customer's business that it receives, shall use it only for the
purposes of the agreement, and shall apply to it at least the same
security measures as it applies to its own information of the same
importance, and in no case less than the measures described in
`docs/COMPLIANCE.md`.

8.2 The obligations of this clause survive the termination of the
agreement for five years, and indefinitely for personal data for so long
as it is held.

---

## 9. The security obligations of the Customer

9.1 The Software protects the record on the machine it runs on. The
Customer is responsible for everything around it. The Customer shall, at
a minimum:

   a. run the Software on a machine with full-disk encryption turned on,
      with a screen that locks itself, and with a named account per user;
   b. give every person who uses the workstation their own operator
      account and their own PIN, and shall not share a PIN;
   c. keep the key of the record store (`STETHOS_RECORD_KEY`, or the key
      file next to the store) in the secret store of the Customer, and
      shall back the key up together with the store;
   d. keep the export directory under the control of the Customer,
      because an export is a plaintext copy of the record;
   e. apply the patch, backup and endpoint protection of the Customer;
   f. report to the Vendor any suspected compromise of the machine
      without undue delay, and in any event within the window the
      Customer's own incident response plan sets.

9.2 The controls of clause 9.1 are the minimum. `docs/COMPLIANCE.md`
describes them in full and says which of them the software provides and
which of them the Customer provides.

---

## 10. Warranties

10.1 The Vendor warrants that it has the right to license the Software
to the Customer, that the Software will perform substantially as
described in the documentation, and that it will comply with the
Applicable Law that binds the Vendor.

10.2 The Customer warrants that it will use the Software in accordance
with clause 5 and clause 6, and that it holds the licences and consents
that its use of the Software requires.

10.3 **Except as stated in clause 10.1, the Software is provided "as is"
and "as available".** To the fullest extent permitted by Applicable
Law, the Vendor disclaims every other warranty, express or implied,
including any warranty of merchantability, fitness for a particular
purpose, non-infringement, accuracy of any output, and any warranty that
the Software will be error-free or uninterrupted.

10.4 Nothing in this clause excludes or limits a warranty that cannot be
excluded or limited under the Applicable Law of the jurisdiction where
the Customer uses the Software, including the warranties that apply to a
consumer contract.

10.5 The Vendor does not warrant the accuracy of the output of any model
reader, and does not warrant that any output of the Software is suitable
for any particular clinical purpose. The clinical calculators are
verified against the sources they cite, and the sources are named with
every result.

---

## 11. Limitation of liability

11.1 Subject to clause 11.4, the total liability of each Party for all
the claims that arise out of or in connection with this agreement, in
any twelve-month period, is limited to the greater of:

   a. the fees that the Customer paid for the Software in that period; and
   b. [USD 50,000 / EUR 50,000 / INR [AMOUNT]].

11.2 Neither Party is liable for any indirect or consequential loss, loss
of profit, loss of business, loss of anticipated savings, loss of data
(other than the cost of restoring the Customer's data from a backup that
the Customer maintains under clause 9.1) or loss of goodwill, in each
case whether direct or indirect, and whether in contract, tort
(including negligence), breach of statutory duty or otherwise.

11.3 The Customer remains responsible for the clinical decisions taken
with the Software. The Vendor is not liable for the consequences of a
clinical decision, for the consequences of a failure to follow the
instructions of clause 5, or for the consequences of an input that was
wrong. The Software refuses an input that is outside the range a
published rule covers, and it reports the values it read, but it cannot
know the truth of an input.

11.4 Nothing in this agreement limits or excludes the liability of
either Party for death or personal injury caused by its negligence, for
fraud or fraudulent misrepresentation, for any liability that cannot
lawfully be limited or excluded, or for the obligations of a Party as a
processor of Personal Data under the data processing addendum.

---

## 12. Indemnities

12.1 The Vendor shall indemnify the Customer against any claim that the
Software, as supplied and used in accordance with this agreement,
infringes the intellectual property rights of a third party, and shall
pay the damages finally awarded or agreed in settlement of that claim,
provided that the Customer:

   a. gives the Vendor notice of the claim promptly;
   b. gives the Vendor the conduct of the defence and the settlement,
      with counsel of the Vendor's choosing, and the cooperation of the
      Customer; and
   c. does not settle the claim or admit liability without the consent
      of the Vendor, which shall not be unreasonably withheld.

12.2 The Vendor may, at its own cost and at its choice, procure the
right for the Customer to continue using the affected part of the
Software, replace it with a part that is not infringing, or terminate the
affected licence and refund the fees paid for the unused part of the
term.

12.3 The Customer shall indemnify the Vendor against any claim that
arises from the use of the Software in breach of clause 5 or clause 6,
from the clinical content the Customer entered into the Software, and
from any claim by a patient or a data subject that arises from the
Customer's breach of the data processing addendum or of the Applicable
Law.

---

## 13. Regulatory matters

13.1 The Vendor shall cooperate with the Customer in any regulatory
enquiry, conformity assessment, clinical evaluation or post-market
activity that concerns the Software, and shall give the Customer the
documentation it needs to meet its own obligations.

13.2 The Vendor shall maintain a risk management system for the
Software, shall keep the technical documentation of the Commercial
Distribution, and shall keep the classification of every feature up to
date in `docs/REGULATORY.md`.

13.3 Where a regulator, in any jurisdiction, requires a change to the
Software, the Vendor shall make that change in the next release, unless
the requirement is urgent, in which case the Vendor shall issue an
out-of-cycle release.

13.4 The Customer shall report to the Vendor, as soon as it becomes
aware of it, any serious incident, any complaint and any malfunction
that is likely to lead to a serious incident, and shall keep a record of
the reports it makes.

13.5 The Vendor may withhold a feature, or withdraw the Software from a
jurisdiction, where it reasonably believes that continued use would
expose a patient, the Customer or the Vendor to a breach of the
Applicable Law. The Vendor shall tell the Customer in writing and shall
refund the unused fees.

---

## 14. Audit and records

14.1 The Customer shall keep the records that the Applicable Law
requires it to keep, including the records of the Software it uses, the
inputs it enters and the outputs it keeps.

14.2 The Vendor may audit the use of the Software once a year, and after
an incident, on reasonable notice, during business hours, in a way that
does not interrupt the clinical work. The audit looks at the use of the
Software and at the state of its protection. It does not read the
clinical content of the records of the patients, unless the Customer has
asked for it in writing for a stated purpose and has the authority to
give that access.

14.3 The audit trail of the Software is append-only and hash-chained.
The Vendor shall not ask the Customer to disable it, and the Customer
shall not disable it.

---

## 15. Export control

15.1 The Customer shall comply with the export control laws that apply
to it, and shall not use the Software in a way that breaches them.

15.2 The Customer shall not export, re-export or transfer the Software,
or any part of it, to a destination, an end user or an end use that is
restricted under the control of the jurisdiction of the Vendor, under
the United States Export Administration Regulations, or under the
strategic trade control list of the Government of India, without the
authorisation the law requires.

15.3 The Vendor shall provide the classification information and the
documents a customs broker needs, on reasonable request. The
classification advice is given for the Customer's own use and is not a
legal opinion.

15.4 The Vendor may suspend the licence of a Customer that breaches this
clause, and shall tell the Customer why, unless the law forbids it.

---

## 16. Third-party components

16.1 The Software contains third-party components, each under its own
licence. The Vendor shall ship the notices that those licences require,
and the notices are in the package and in `docs/LICENSING.md`.

16.2 The components that are not distributed under a permissive licence
are described in `docs/LICENSING.md`, together with the action that has
to be taken before a commercial release. The Customer's use of the
Software does not place any further restriction on it.

---

## 17. Term and termination

17.1 This agreement begins on the date of the order form and runs for the
term stated in it.

17.2 Either Party may terminate this agreement for material breach that
is not remedied within thirty days of written notice, or immediately if
the other Party becomes insolvent.

17.3 The Customer may terminate this agreement for convenience on
[THIRTY / NINETY] days' written notice, and the Vendor shall refund the
fees paid for the unused part of the term.

17.4 On termination:

   a. the licence ends and the Customer shall stop using the Software
      and remove it from every machine;
   b. the Clinical Content stays on the Customer's machines. The
      Software does not delete the record of a patient, and the Vendor
      has no copy of it;
   c. the clauses about confidentiality, liability, indemnity, the
      Applicable Law and the record of the audit trail survive.

17.5 The termination of a Commercial Distribution does not remove a
feature that the Customer has already used lawfully. The record of a
patient that was created with a feature the Customer is no longer
licensed to use stays, and the Customer may keep and export it.

---

## 18. General

18.1 **Notices.** A notice under this agreement is in writing and is
delivered by hand, by recorded post, or by email to the address of the
recipient in the order form. A notice by email is received on the next
working day, unless the recipient says that it was not received.

18.2 **Assignment.** The Customer may not assign this agreement without
the consent of the Vendor. The Vendor may assign it to a successor of
the business.

18.3 **Entire agreement.** This agreement, the data processing addendum
and the order form are the whole agreement between the Parties, and they
replace every earlier discussion of the same subject.

18.4 **Severability.** A clause that is held to be unenforceable is
severed, and the rest of the agreement stands.

18.5 **No waiver.** A failure to enforce a clause is not a waiver of it.

18.6 **Force majeure.** A Party is not liable for a failure caused by an
event beyond its reasonable control, and the obligation is suspended for
the duration of the event.

18.7 **Third parties.** A person who is not a Party has no right to
enforce any clause, except where the Applicable Law says otherwise.

18.8 **Governing law and jurisdiction.** This agreement is governed by
the laws of [JURISDICTION], and the courts of [JURISDICTION] have
exclusive jurisdiction. [ALTERNATIVE: This agreement is governed by the
laws of [JURISDICTION], and the courts of [CITY] have exclusive
jurisdiction.]

18.9 **Counterparts.** The agreement may be signed in counterparts, and
a signature delivered as a scanned copy or as a PDF has the same effect
as an original.

18.10 **Language.** This agreement is made in [LANGUAGE], and a
translation is for convenience only.

---

## 19. Signatures

| | The Vendor | The Customer |
| --- | --- | --- |
| Name | [ ] | [ ] |
| Title | [ ] | [ ] |
| Date | [ ] | [ ] |
| Signature | [ ] | [ ] |

---

### The document record

| | |
| --- | --- |
| Status | Draft, for review by a healthcare IP and regulatory lawyer |
| Companions | `docs/DPA.md`, `docs/COMPLIANCE.md`, `docs/BUSINESS.md` |
| Review | With the first order form, and whenever the classification of a feature changes |
