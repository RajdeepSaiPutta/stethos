# The business and the compliance guidance

> **Draft for review.** This document is a technical map of the
> commercial questions, not legal, tax or insurance advice. Every
> section names the professional who has to confirm it: a corporate
> lawyer in the jurisdiction of the entity, a customs broker for the
> classification of the product, a tax adviser for the rates and the
> place of supply, and an insurance broker for the cover. Nothing here
> is a conclusion on any of those questions.

---

## 1. What may be sold today, and what may not

This is the first question, because everything else follows from it.

| What | Position today | Why |
| --- | --- | --- |
| The 58 published clinical calculators | **Sellable as non-device clinical decision support in the United States**, subject to a documented analysis of each calculator against the four conditions of section 520(o)(1)(E) | They apply a published formula to values the clinician measured, show the formula and the citation, and let the clinician check the basis of the recommendation. The condition that the basis of each recommendation is shown to the health care professional has to hold in the shipped product, and it does |
| The same calculators in the European Union | **Not yet sellable for clinical use.** The analysis says Rule 11 of Annex VIII of Regulation (EU) 2017/745 probably captures them, and that puts them in class IIa at least | There is no exemption of the kind the United States has. A Notified Body is involved and a CE mark is needed. The commercial work is a conformity assessment, not a licence |
| The same calculators in India | **Sellable only after the position is confirmed with the regulator** | The Medical Devices Rules, 2017 and the CDSCO guidance on software as a medical device put a published-formula calculator on the list of software that is **not** a medical device, and the list is not a general clearance |
| The 9 model readers (breath, chest radiograph, spirometry, CT emphysema, CT quantification, sleep staging, inhaler adherence, prognosis, the classical CT measurements) | **Not sellable as clinical products anywhere.** Research and evaluation only | Each of them analyses an image, a waveform or a recording and produces a finding about a patient. Every one of them is a medical device in every jurisdiction this product is sold into, and none of them is cleared |
| The fusion head | **Not sellable at all.** It was never trained | A model that was never trained cannot produce a finding. The panel is hidden and refused at run time |
| The ACT, CAT, Epworth and CCQ forms | **Blocked.** The forms belong to somebody else | The arithmetic of a published scale is not copyrightable, and the app ships the arithmetic and not the form. A commercial deployment that reproduces a form needs a licence from the rights holder |
| The CT emphysema and the NSCLC weights | **Excluded from the commercial build** | The corpora are research-use-no-redistribution and non-commercial. The files are left out of the package and the panels are refused at run time |

**The conclusion.** The commercial product today is the deterministic
clinical decision support: the calculators, the toolkit and the record.
The model readers are a research build. That is not a marketing
position, it is what the licences and the regulatory map allow, and the
map is in `docs/REGULATORY.md` and generated from
`python/compliance/regulatory.py`.

---

## 2. The entity

### 2.1 The two candidates

| | **Private Limited Company (India)** | **Limited Liability Company (United States)** |
| --- | --- | --- |
| Why | The developers are here. An Indian licence holder is needed for the Indian market, the Indian regulatory work is done with Indian regulators, and the professional advice is cheaper | The customers are there. A US entity invoicing US clinics avoids a cross-border payment, a withholding question and a US state's franchise and sales tax analysis |
| Cost of the first year | Roughly [INR 15,000 to 60,000] of filing and professional fees, a registered office, a company secretary, and the annual filings with the Registrar of Companies | Roughly [USD 500 to 2,500] of state fees, a registered agent, an EIN, and the annual report |
| Ongoing | The annual return and the financial statements, the tax filings, the transfer pricing documentation if the two entities are related, the shops and establishment registration for the office, and the professional tax | The annual franchise tax, the state income tax filings where there is a nexus, the sales and use tax registration where the state requires it, and the forms a foreign-owned LLC has to file with the IRS |
| The trap | A company that invoices a foreign affiliate has to price the service on arm's length terms and to keep the transfer pricing file, and the tax adviser has to be told about it from the first invoice | A foreign-owned single-member LLC has to file the information returns of a foreign-owned US LLC, and the penalty for not filing them is severe and is assessed per owner, per year |

### 2.2 The usual answer, and the reason for it

**The operating and regulatory entity should be an Indian Private
Limited Company, and the United States LLC should be added only when
United States revenue justifies it.** The reasons are concrete:

* the Indian regulatory path (a CDSCO import or manufacturing licence
  and registration) is run by an Indian entity, and it is the path that
  has to be walked for an Indian hospital to buy;
* the research, the clinical collaborators and the support work are
  here, and the entity that employs the people who write the rules is
  the entity that carries the liability of them;
* the insurance market for a first-time medical software company is
  easier to enter through an Indian broker with an international
  carrier, and it is much harder to place cover for a United States
  entity that has no revenue and no validation file;
* a cross-border structure with two related entities needs a transfer
  pricing study from the first year. A single entity does not.

The counsel has to confirm the tax consequences of that answer in the
year it is taken, because the choice of entity changes with the revenue
mix and the place of the customer.

### 2.3 What has to be set up, in order

1. The name and the incorporation, with the objects clause wide enough
   to cover the software, the licensing and the support, and not so wide
   that it invites questions.
2. The registered office, and the place of the business, and the
   agreement of the founder about which one is the real place of business.
3. The bank account, and the mandate that no payment leaves the company
   without two signatures.
4. The IP assignment: the code, the model weights, the documentation,
   the domain name and the accounts are the property of the company and
   not of a person. Every founder, employee and contractor signs an
   assignment. This is the step that is skipped and regretted.
5. The accounting, and the separation of the money of the company from
   the money of the people.
6. The insurance, before the first sale and not after the first claim.

---

## 3. The insurance

### 3.1 The four policies, and what each one is for

| Policy | What it covers | Why this product needs it |
| --- | --- | --- |
| **Technology errors and omissions** | A claim that the software failed to perform as promised, or that a defect in the software caused harm to a third party. The defence costs are usually inside the limit | The buyer of a clinical workstation asks for it in every tender. It is the first policy a hospital procurement office asks for |
| **Product liability** | Harm caused by the product itself, including harm to a patient who was treated on the basis of an output | Needed for anything that reaches a patient. For software that a clinician reviews before acting, the boundary with the technology E&O policy is a matter for the broker |
| **Cyber liability** | The cost of a breach: the forensics, the notification, the credit monitoring, the business interruption, and the extortion | The record of a patient is on the machine, and the machine is in a clinic |
| **Directors and officers** | The entity's own management, against claims about the management itself | Not a product question. It comes with the entity |

### 3.2 What the insurer will ask, and the honest answer

An underwriter asks for the evidence of the product: what it does, how
it was tested, what the failure modes are, and what the vendor does
about them. The answers in this repository are unusually good for the
calculators and unusually bad for the readers:

* the calculators have a verification against their published sources,
  a citation with every result, the hash of the source of every rule,
  and an explicit refusal of an input that is outside the range a
  published rule covers. That is a risk-control story an underwriter
  can read;
* the readers have no clinical study, no clearance and no validated
  performance. The answer is that they are not for clinical use and
  ship in a research build only.

**The practical consequence.** The insurance strategy and the commercial
strategy are the same strategy: sell the deterministic calculators,
where the risk is low and the evidence is in the repository, and keep
the readers in the research build until there is a study and a
clearance to insure against.

### 3.3 The limits, and the people

The limits have to be set by the broker against the revenue and the
number of covered machines. The realistic place to start for a company
with no revenue is [USD 1,000,000] of technology E&O and product
liability, and to raise it as the revenue and the installed base grow.

Two points that the broker will raise and that the entity has to answer:

* **The clinicians who write the rules** carry a professional
  responsibility of their own. They need their own cover as
  consultants, or they need to be employees of the entity under its
  cover, and the difference has to be decided before the next rule is
  written.
* **The excluded acts.** Every policy excludes what the law calls
  criminal or intentional conduct, and almost every one excludes
  liability that arises from an unauthorised use of the product. The
  EULA, the training and the intended-use statement are not paperwork:
  they are the controls that keep the cover.

---

## 4. The export control

### 4.1 What is being exported

The export is of software: the desktop application, the local sidecar,
the ONNX weights, the CUDA and ROCm runtime libraries that the installer
carries, and the reference tables. It is delivered to a customer on the
customer's own machine, which is still an export of software under
every control regime.

**The question is whether any part of that package is on a control
list.** The honest answer is that nobody in this repository has answered
it, and it has to be answered by a customs broker and export control
counsel, in writing, before the first export to a destination outside
India.

### 4.2 The Indian instruments

* The **SCOMET** list under the Weapons of Mass Destruction Act, 2005,
  administered by the Directorate of Revenue Intelligence and the Office
  of the Controller of Exports, and updated by the notification of the
  Department for Promotion of Industry and Internal Trade of 2 March
  2023.
* The **dual-use items** under the Database on Export and Import
  (Goods and Technologies) Order, 2004, administered by the Directorate
  General of Foreign Trade under a General Order. This is where the
  encryption and the software categories live, including the category
  of software that is specially designed or modified for the
  development, the production or the use of controlled goods.
* A destination-based control on certain encryption items, which
  requires a licence for some destinations and some end users.

**The analysis that has to be done.** Whether any part of the package
falls in the encryption or the software categories, whether any part of
it is a technology for the development, production or use of a
controlled item, and whether the "publicly available" reasoning of the
European and United States regimes has a counterpart in the Indian
rules. The classification has to be recorded, because the answer is
different for the ONNX weights, for the CUDA runtime, and for the
source code, and it is different for each destination.

### 4.3 The United States instruments

* The **Export Administration Regulations** at 15 CFR Parts 730 to 774.
* The encryption items of **Category 5, Part 2**, and the software and
  technology categories of Part 2.
* The exemptions of 734.20, including the exemptions for material that
  is publicly available and the mass market exemption, together with the
  conditions that each of them carries.
* The **reporting requirement for encryption source code** at 742.15(b),
  which can apply even where the export itself is exempt, and the
  **deemed export** rules for foreign nationals.
* The sanctions programmes of OFAC, which are separate from the control
  lists and apply to the customer and to the end use as well as to the
  product.

**The analysis that has to be done.** Whether the package as shipped is
"publicly available" within the meaning of the regulations, whether the
delivery of an installer with a compiled binary is a different export
from the delivery of a source repository, and whether the source code of
the encryption routines, the model weights and the installer are each
within the scope of a different rule. The question is not academic:
the answer determines whether a licence is needed for a sale to a
hospital in a given country.

### 4.4 The record that has to exist

Before the first export:

1. A written classification of the package, with the classifier's name
   and the date.
2. The list of the countries the package may be shipped to, and the
   list of the countries it may not, and the licence that is needed for
   the rest.
3. The end-user statement that the Customer has to give, including the
   end use and the end user, and the statement that the Customer does
   not intend to re-export.
4. A screen of the customer against the sanctions lists, and a record of
   the screen.
5. The clause in the EULA that puts the same obligation on the
   Customer, which is clause 15 of `docs/EULA.md`.

---

## 5. The tax

**Everything in this section is a question to put to a tax adviser, and
none of it is an answer.** The rates and the thresholds change, and the
treatment of a software licence that is delivered electronically has
changed more than once.

### 5.1 India

* **The rate.** Software supplied as an intangible, which is what an
  installer is, is taxed at the higher goods and services tax rate,
  while software supplied on a physical medium is taxed at the lower
  rate. The classification of a medical workstation licence, and of a
  subscription that is delivered electronically, has to be confirmed.
* **The input tax credit.** The recipient of the higher-rate software
  usually cannot take the credit, and that changes the total cost of the
  purchase for a hospital. It changes the price a hospital will accept.
* **The place of supply.** A service supplied to a business customer
  outside India is supplied where the customer is established. An
  export is zero-rated when the exporter has filed the letter of
  undertaking, and is refunded otherwise.
* **The permanent establishment.** A foreign entity that carries on
  business in India through a fixed place of business is taxed on the
  profits attributable to it, and the existence of a development and
  support relationship is a question the tax adviser has to answer
  before the first contract is signed.
* **The corporate tax.** The rate that applies to a domestic company
  depends on the option it elects and on the conditions of that option,
  and the option cannot be changed every year.

### 5.2 The United States

* **Sales and use tax.** Software that is delivered electronically is
  generally not taxed in the states that tax tangible personal property,
  but a state that taxes the use of software may still apply, and the
  states differ. The analysis is a nexus question: where the company
  has an employee, an office or a server.
* **Income tax.** A limited liability company that is taxed as a
  corporation is taxed as one. A company that is not taxed as a
  corporation is a pass-through, and the members are taxed on their
  share, and a foreign member may be subject to withholding.
* **The information returns.** A foreign-owned United States limited
  liability company has its own filing obligations with the Internal
  Revenue Service, and the penalty for missing them is severe and is
  assessed per owner, per year. This is the single most expensive
  mistake in a first cross-border structure, and it is prevented by a
  calendar and a professional.

### 5.3 The European Union and the United Kingdom

* **The place of supply.** A service supplied to a business customer in
  another member state is supplied where the customer is established,
  and the customer accounts for the tax through the reverse charge. A
  supplier that is established outside the European Union and sells to
  a business customer inside it usually still needs a registration and
  a fiscal representative in the member state of the customer.
* **A sale to an individual.** The rules for electronically supplied
  services sold to a consumer are different, and they changed for
  cross-border sales. A sale to an individual clinician in the European
  Union is a sale to a consumer, and it is taxed where that clinician
  is, with no threshold for cross-border sales of services.
* **The United Kingdom.** The same framework after the exit, with the
  thresholds and the rates of the United Kingdom, and a sale to a
  consumer in the United Kingdom is taxed where the consumer is.

### 5.4 The questions to put to the tax adviser, in one list

1. What is the classification of a licence of a medical workstation
   delivered as an installer, and what is the rate in each jurisdiction?
2. Where is the place of supply of a support and maintenance fee in
   each jurisdiction?
3. Does the development and support relationship create a permanent
   establishment in India, and when does it start?
4. If there are two related entities, what is the arm's length price of
   the service between them, and what has to be documented?
5. What is the registration and the filing obligation of each entity in
   each state and each member state where a customer is?
6. What is the withholding on a payment from a customer in each
   jurisdiction, and who bears it?

---

## 6. The intellectual property of the people who build it

6.1 The repository, the weights, the documentation, the domain names and
the accounts are the property of the entity. Every person who has
contributed to them has to have assigned their rights to it in writing.
An assignment that is not signed is a dispute waiting for the first
fundraising, the first departure or the first acquisition.

6.2 The contract with a contractor has to say that the work is a work
made for hire where that concept applies, and has to assign the rights
where it does not, and has to say that the moral rights are waived to
the extent the law allows.

6.3 The third-party material has to be checked before the first
commercial release, and the check is already written down: the registry
in `python/compliance/licences.py` and the document it generates,
`docs/LICENSING.md`. The release checklist reads that registry, and a
commercial release fails while a licence is missing.

---

## 7. The clinical responsibility

7.1 A published rule with a citation is a much safer thing to sell than
an output without one, and the repository is built on that difference.
It does not remove the responsibility: a formula can be transcribed
wrongly, a value can be entered wrongly, and the app refuses an input
outside the range a rule covers, but it cannot know the truth of an
input.

7.2 Three things reduce that risk, and all three are in the repository
already: the citation is printed with every result, the hash of the
source of the rule is printed with every result, and the clinician
reviews the output before it reaches a patient.

7.3 The people who write the rules should be named in the model cards
and in the documentation, and should be covered by professional
insurance. The alternative, a rule nobody is accountable for, is worse
than no rule.

---

## 8. Before the first invoice

| | Question | Answered by |
| --- | --- | --- |
| 1 | Is the entity incorporated, and does it own the code? | Corporate lawyer |
| 2 | Which distribution is the customer buying, and is the invoice for the calculators or for the research build? | The regulatory map and the order form |
| 3 | Do the forms the customer uses have their licences? | `docs/LICENSING.md` and the rights holders |
| 4 | Has the package been classified for export control, for the destinations in question? | Customs broker and export control counsel |
| 5 | Is the product insured, and is the limit right for the number of covered machines? | Insurance broker |
| 6 | Where is the place of supply, and what is the rate? | Tax adviser |
| 7 | Has the customer signed the EULA and the DPA, and has the deployment been configured against the checklist of `docs/COMPLIANCE.md`? | The Customer, with the Vendor's support |
| 8 | Does any claim in the sales material break the rules of section 8 of `docs/COMPLIANCE.md`? | The Vendor, every time |

---

### The document record

| | |
| --- | --- |
| Status | Draft, for review by a corporate lawyer, a customs broker, a tax adviser and an insurance broker |
| Companions | `docs/EULA.md`, `docs/DPA.md`, `docs/COMPLIANCE.md`, `docs/REGULATORY.md`, `docs/LICENSING.md` |
| Review | With the incorporation, with the first order form, and whenever a distribution changes what it carries |
