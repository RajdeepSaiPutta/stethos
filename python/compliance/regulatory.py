"""What each feature of Stethos is, in the eyes of a regulator.

The workstation holds two different kinds of thing, and the law
treats them differently:

* a **calculator** takes values a clinician has measured and applies a
  published formula.  Cockcroft-Gault, the GLI-2012 equations, the
  Berlin definition of ARDS, the Fleischner table: these are
  arithmetic with a citation.
* a **reader** takes an image, a waveform or a recording and produces
  a finding about a patient.  A chest radiograph classified into
  fourteen pathologies, a sleep recording staged into five stages, a
  CT segmented and quantified: these are software that reads a medical
  image or a physiological signal.

The second kind is a medical device in every jurisdiction this project
sells into.  The first kind is usually not a device in the United
States, and it is very often a device in the European Union.  A
disclaimer does not change either fact, and the honest answer is
different in each place.

This module writes the answer down per feature and per jurisdiction so
that the app, the documents and the release checklist cannot disagree.

The three jurisdictions
-----------------------

**United States.**  Section 520(o)(1)(E) of the Federal Food, Drug,
and Cosmetic Act, added by the 21st Century Cures Act and read with
the FDA guidance *Clinical Decision Support Software* (September
2022), keeps software out of the device definition when all four of
its conditions hold: the software does not acquire, process or analyse
a medical image or a signal from a signal acquisition system; it is
intended only to display, store or transfer medical information, or
to support or provide recommendations to a health care professional
about prevention, diagnosis or treatment; it does not acquire, process
or analyse a medical image or a signal from a signal acquisition
system; and it does not rely on the core function of a medical
device.  A calculator that shows the formula and the values it read
meets those conditions.  A reader of a radiograph does not.

**European Union.**  Regulation (EU) 2017/745 on medical devices,
read with the guidance MDCG 2019-11 on the qualification and
classification of software.  There is no exemption of the kind the
United States has.  Rule 11 of Annex VIII puts software that provides
information used to take decisions with diagnostic or therapeutic
purposes into class IIa, and into IIb or III where its wrong answer
may cause a serious injury or a death.  A Notified Body is involved,
and a CE mark is needed.

**India.**  The Medical Devices Rules, 2017 and the guidance of the
Central Drugs Standard Control Organisation on software as a medical
device.  A calculator that applies a published formula may sit on the
list of software that is **not** a medical device; a reader of a
medical image does not, and it needs a licence and an import or
manufacture licence of its own.

The European Union also has the Artificial Intelligence Act.  Software
that is a medical device and needs a Notified Body conformity
assessment is a **high-risk AI system** under Article 6(1), because
Annex I of that Act lists the medical-device legislation.  The
obligations of Article 9 onwards follow: a risk management system
that runs for the life of the product, data governance, technical
documentation, automatic logging, transparency to the user, human
oversight, accuracy and robustness, cybersecurity, a quality
management system, registration in the EU database, post-market
monitoring and incident reporting.

None of this is legal advice.  It is the map of the work, written
down so that nobody has to guess which door to knock on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

__all__ = [
    "RegulatoryRecord",
    "FEATURES",
    "records",
    "record",
    "non_device_features",
    "device_features",
    "summary",
    "calculator_count",
]


def calculator_count() -> int:
    """How many published calculators the app ships.

    The number is read from the registry of the instruments instead of
    being written down, so that a new rule cannot leave the regulatory
    documents and the release checklist behind.
    """
    from clinical.scores import SCORE_IDS

    return len(SCORE_IDS)


@dataclass(frozen=True)
class RegulatoryRecord:
    """The regulatory position of one feature."""

    id: str
    feature: str
    kind: str
    #: "non_device_cdss", "samd" or "research_only".
    classification: str
    #: Why the classification is what it is.
    basis: str
    #: The path in the United States.
    fda: str = ""
    #: The path in the European Union.
    eu: str = ""
    #: The path in India.
    cdsco: str = ""
    #: The evidence a submission would need.
    evidence: str = ""
    #: Where this project stands today.
    status: str = ""
    #: The panels of the evidence registry this record is about.
    panels: Tuple[str, ...] = field(default=())

    def as_dict(self) -> Dict[str, object]:
        """The record as the API and the documents read it."""
        return {
            "id": self.id,
            "feature": self.feature,
            "kind": self.kind,
            "classification": self.classification,
            "basis": self.basis,
            "fda": self.fda,
            "eu": self.eu,
            "cdsco": self.cdsco,
            "evidence": self.evidence,
            "status": self.status,
            "panels": list(self.panels),
        }


#: The status of a feature that is not cleared yet.
_NOT_CLEARED = (
    "Not cleared in any jurisdiction. The feature carries its evidence level "
    "on screen and the export prints it, so no output of it may be described "
    "as a clinical finding."
)

#: The status of a deterministic calculator.
_CDSS_STATUS = (
    "Ships as a calculator. The formula, the citation and the values it read "
    "are shown with the result, so the clinician can check the arithmetic."
)


FEATURES: Dict[str, RegulatoryRecord] = {
    "clinical_instruments": RegulatoryRecord(
        id="clinical_instruments",
        feature=f"The {calculator_count()} published clinical calculators",
        kind="calculator",
        classification="non_device_cdss",
        basis=(
            "Each instrument applies a published formula to values the "
            "clinician measured, shows the formula and the citation, and "
            "lets the clinician review the basis of the recommendation. It "
            "does not acquire, process or analyse a medical image or a "
            "signal, and it does not rely on the core function of a device."
        ),
        fda=(
            "Non-device clinical decision support under section 520(o)(1)(E) "
            "of the FD&C Act, read with the FDA guidance of September 2022. "
            "The conditions hold only while the basis of each recommendation "
            "is shown to the health care professional, which this app does."
        ),
        eu=(
            "Rule 11 of Annex VIII of Regulation (EU) 2017/745. Software "
            "that provides information used to take decisions with diagnostic "
            "or therapeutic purposes is class IIa unless a wrong answer may "
            "cause a serious injury or a death, which is class IIb or III. "
            "The class of each calculator has to be argued case by case with "
            "the Notified Body, and a CE mark is needed before it is placed "
            "on the market in the European Union."
        ),
        cdsco=(
            "The Medical Devices Rules, 2017 and the CDSCO guidance on "
            "software as a medical device. A calculator that applies a "
            "published formula may sit on the list of software that is not a "
            "medical device; the position of each calculator has to be "
            "confirmed with the regulator before a sale in India."
        ),
        evidence=(
            "A verification of the arithmetic against the source, which the "
            "repository already holds: every instrument has a placeholder, an "
            "expected result and a citation, and the feature matrix reports "
            "the result of every one of them."
        ),
        status=_CDSS_STATUS,
    ),
    "workflow": RegulatoryRecord(
        id="workflow",
        feature="The record, the note, the export and the worklist",
        kind="workflow",
        classification="non_device_cdss",
        basis=(
            "The workflow stores, displays and exports information that a "
            "clinician entered or that a device measured. It does not "
            "interpret anything."
        ),
        fda="Non-device software under section 520(o)(1)(E).",
        eu=(
            "Not a medical device while it only stores and transfers "
            "information. A module that interprets the information would be "
            "one, and MDCG 2019-11 has to be read before it is added."
        ),
        cdsco=(
            "Not a medical device while it only stores and transfers "
            "information."
        ),
        evidence=(
            "The printable note is written by the clinician. The app does "
            "not draft it and does not rewrite it, which is what keeps the "
            "record out of the position of a device that authors a clinical "
            "document."
        ),
        status=(
            "Ships. The record is encrypted at rest, the audit trail is "
            "append-only and chained, and the sidecar answers only the app."
        ),
    ),
    "breath": RegulatoryRecord(
        id="breath",
        feature="The lung-sound classifier",
        kind="model",
        classification="samd",
        basis=(
            "It analyses a recording of a physiological signal and "
            "produces a finding about a patient. The disclaimer on the "
            "panel does not change what the software does."
        ),
        fda=(
            "A device. It is not clinical decision support under section "
            "520(o)(1)(E), because it acquires and analyses a signal from a "
            "signal acquisition system. A 510(k) or a De Novo would be the "
            "route, and neither has been started."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. Rule 11 of Annex "
            "VIII, class IIa at least and class IIb where a wrong answer may "
            "cause a serious injury. A Notified Body and a CE mark are "
            "needed, and the Artificial Intelligence Act applies as a "
            "high-risk system under Article 6(1)."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A prospective clinical study on adults with an auscultation "
            "reference standard. The corpus is paediatric, so the present "
            "evidence says nothing about the population the workstation is "
            "used in."
        ),
        status=_NOT_CLEARED,
        panels=("breath",),
    ),
    "cxr": RegulatoryRecord(
        id="cxr",
        feature="The chest radiograph segmenter and classifier",
        kind="model",
        classification="samd",
        basis=(
            "It acquires and analyses a medical image and produces a finding "
            "about a patient."
        ),
        fda=(
            "A device. It is excluded from the clinical decision support "
            "exemption by the first and third conditions of section "
            "520(o)(1)(E), because it processes a medical image. A 510(k) "
            "would be the route."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745, class IIa or IIb under "
            "Rule 11 of Annex VIII. The Artificial Intelligence Act applies as "
            "a high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A study on a cohort of real radiographs with a reference "
            "standard read by radiologists. The weights were trained on "
            "radiographs this project drew, and nothing in the repository "
            "shows that they read a real one."
        ),
        status=_NOT_CLEARED,
        panels=("cxr",),
    ),
    "spirometry": RegulatoryRecord(
        id="spirometry",
        feature="The spirometry pattern classifier",
        kind="model",
        classification="samd",
        basis=(
            "The learned part analyses a physiological signal and produces a "
            "pattern. The reference values of the GLI are a calculator and "
            "are not."
        ),
        fda=(
            "A device for the learned pattern. The reference values of the "
            "GLI-2012 and the GOLD grade computed from the measured FEV1 are "
            "clinical decision support and are not."
        ),
        eu=(
            "A device for the learned pattern under Regulation (EU) 2017/745. "
            "The reference values are not."
        ),
        cdsco=(
            "A medical device for the learned pattern. The reference values "
            "may sit on the list of software that is not a medical device."
        ),
        evidence=(
            "A study on real spirometry traces with a reference standard. The "
            "weights were trained on synthetic traces."
        ),
        status=_NOT_CLEARED,
        panels=("spirometry",),
    ),
    "ct_emphysema": RegulatoryRecord(
        id="ct_emphysema",
        feature="The emphysema classifier and severity regressor",
        kind="model",
        classification="samd",
        basis=(
            "It analyses a medical image and produces a finding about a "
            "patient."
        ),
        fda=(
            "A device. A 510(k) would be the route, and the licence of the "
            "training corpus does not allow the weights to be shipped in a "
            "commercial package in the meantime."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. The Artificial "
            "Intelligence Act applies as a high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A clinical study. The model was tested against a public "
            "archive, which is a cohort comparison and not a clearance."
        ),
        status=_NOT_CLEARED,
        panels=("ct_emphysema",),
    ),
    "ct_quant": RegulatoryRecord(
        id="ct_quant",
        feature="The CT quantitative analysis",
        kind="model",
        classification="samd",
        basis=(
            "It analyses a medical image and produces a measurement about a "
            "patient."
        ),
        fda=(
            "A device. A 510(k) would be the route. A public-cohort "
            "comparison is not a clearance in any jurisdiction."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. The Artificial "
            "Intelligence Act applies as a high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A clinical study. The tissue quantification does not transfer to "
            "infection and the model card says so."
        ),
        status=_NOT_CLEARED,
        panels=("ct_quant",),
    ),
    "sleep_staging": RegulatoryRecord(
        id="sleep_staging",
        feature="The sleep staging model",
        kind="model",
        classification="samd",
        basis=(
            "It analyses an electroencephalogram and produces a finding about "
            "a patient."
        ),
        fda=(
            "A device. A 510(k) or a De Novo would be the route, depending on "
            "the predicate."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. The Artificial "
            "Intelligence Act applies as a high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A clinical study against polysomnography read by a technician. "
            "The present evidence is a subject-wise split of a public archive."
        ),
        status=_NOT_CLEARED,
        panels=("sleep_staging",),
    ),
    "adherence": RegulatoryRecord(
        id="adherence",
        feature="The inhaler technique and adherence models",
        kind="model",
        classification="samd",
        basis=(
            "They analyse a recording and produce a finding about the use of "
            "a medicine."
        ),
        fda=(
            "A device. The measured technique is a finding about a patient, "
            "not a display of information that the clinician entered."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. The Artificial "
            "Intelligence Act applies as a high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A clinical study against a device that measures the same thing. "
            "The present evidence is a held-out split of two small public "
            "corpora."
        ),
        status=_NOT_CLEARED,
        panels=("adherence",),
    ),
    "prognostication": RegulatoryRecord(
        id="prognostication",
        feature="The survival model",
        kind="model",
        classification="samd",
        basis=(
            "It produces a prognostic output about a patient from images and "
            "from the clinical table."
        ),
        fda=(
            "A device, and a high-risk one: a wrong answer may affect the "
            "treatment of a cancer. A 510(k) with a clinical predicate or a "
            "De Novo would be the route."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745, and class III is the "
            "class to argue for, because the output may change the treatment "
            "of a cancer. The Artificial Intelligence Act applies as a "
            "high-risk system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A prospective clinical study with an outcome endpoint. The "
            "present evidence is a cross-validated C-index of 0.610, whose "
            "confidence interval crosses chance, and the licence of the "
            "corpus does not allow the weights in a commercial package."
        ),
        status=_NOT_CLEARED,
        panels=("prognostication",),
    ),
    "classical_cv": RegulatoryRecord(
        id="classical_cv",
        feature="The classical CT measurements",
        kind="algorithm",
        classification="samd",
        basis=(
            "It measures a medical image and produces a measurement about a "
            "patient. It has no learned parameters, and that does not take "
            "it out of the device definition."
        ),
        fda=(
            "A device. A classical algorithm is a device in the same way a "
            "learned one is."
        ),
        eu=(
            "A device under Regulation (EU) 2017/745. The Artificial "
            "Intelligence Act does not apply to it, because it is not an "
            "artificial intelligence system."
        ),
        cdsco=(
            "A medical device under the Medical Devices Rules, 2017. It needs "
            "an import or manufacture licence and registration."
        ),
        evidence=(
            "A comparison against a reference segmentation on a cohort, and a "
            "tolerance analysis across scanners and protocols."
        ),
        status=_NOT_CLEARED,
        panels=("classical_cv",),
    ),
    "fusion": RegulatoryRecord(
        id="fusion",
        feature="The fusion head",
        kind="model",
        classification="research_only",
        basis=(
            "It was never trained, so it cannot produce a finding. There is "
            "nothing to clear and nothing to ship."
        ),
        fda="Nothing. It produces no output.",
        eu="Nothing. It produces no output.",
        cdsco="Nothing. It produces no output.",
        evidence=(
            "A training corpus, a training run, a validation cohort and a "
            "clinical study, in that order. None of them has happened."
        ),
        status=(
            "Hidden behind the research switch, refused in a commercial "
            "build, and shipped with an empty weight file."
        ),
        panels=("fusion",),
    ),
}


def records() -> List[RegulatoryRecord]:
    """Every regulatory record, in a stable order."""
    return [FEATURES[key] for key in sorted(FEATURES)]


def record(identifier: str) -> RegulatoryRecord:
    """One record, or a neutral one when it is unknown."""
    return FEATURES.get(
        identifier,
        RegulatoryRecord(
            id=identifier,
            feature=identifier,
            kind="unknown",
            classification="research_only",
            basis="No regulatory position is recorded for this feature.",
            status="It may not ship until one is.",
        ),
    )


def non_device_features() -> List[str]:
    """The features that are not medical devices."""
    return [
        item.id
        for item in records()
        if item.classification == "non_device_cdss"
    ]


def device_features() -> List[str]:
    """The features that are medical devices."""
    return [
        item.id
        for item in records()
        if item.classification == "samd"
    ]


def summary() -> Dict[str, object]:
    """The counts, for the health answer and the documents."""
    records_ = records()
    return {
        "features": len(records_),
        "non_device": len(non_device_features()),
        "device": len(device_features()),
        "research_only": len(
            [item for item in records_ if item.classification == "research_only"]
        ),
        "cleared_nowhere": len([item for item in records_ if item.status == _NOT_CLEARED]),
        "disclaimer": (
            "This is a technical map of the work, not legal advice. The "
            "classification of each feature has to be confirmed with a "
            "regulatory counsel, and the European Union path has to be walked "
            "with a Notified Body."
        ),
    }
