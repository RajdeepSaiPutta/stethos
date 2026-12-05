"""What each feature of the workstation is, what it was tested on, and what may be done with it.

Two different things travel under one name in this project, and the law
treats them differently:

* a **published rule** is arithmetic. Cockcroft-Gault, the GLI-2012
  equations and the Berlin definition of ARDS are formulas that a
  clinician can read, check and reproduce. They are the calculator on
  the desk.
* a **model** reads a medical image, a waveform or a recording and
  produces a finding. Under the medical device rules of India, the
  European Union and the United States, software that analyses a
  medical image or a physiological signal and produces a diagnostic or
  prognostic output is a medical device, whatever the disclaimer says.
  Selling one without the clearance it needs is a statutory offence.

This module is the single place where the app says which is which. The
front end reads it to keep the two apart on screen, the API reads it to
refuse a model whose licence does not allow the distribution the build
was made for, and the export reads it to print the evidence next to the
number.

The levels
----------

``published_rule``
    Deterministic arithmetic from a published source. The app shows the
    citation and the points of every component.

``validated_model``
    A model that was tested against a public cohort and that the model
    card reports with its metric.

``experimental_model``
    A model with **no** clinical validation. It may be interesting and it
    may be wrong; it is not a finding about a patient.

``untrained``
    An architecture that shipped without trained weights. It cannot
    produce a finding, and the app must not imply that it did.

``deterministic_algorithm``
    Classical image processing with no training data at all.

The licence of the **training data** decides whether the weights may be
redistributed at all. A weight file trained on a non-commercial
corpus carries that restriction into the binary that ships it, and this
module records it so that the restriction is enforced by the code and
not only remembered by the author.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

__all__ = [
    "Evidence",
    "PANELS",
    "INSTRUMENT_RIGHTS",
    "DISTRIBUTIONS",
    "panel_evidence",
    "commercial_blocked_panels",
    "in_distribution",
]


#: The evidence levels, with the meaning of each.
LEVELS: Dict[str, str] = {
    "published_rule": (
        "Deterministic arithmetic from a published source. The citation and the "
        "points of every component are shown."
    ),
    "validated_model": (
        "A model tested against a public cohort. The metric and the cohort are in "
        "the model card."
    ),
    "experimental_model": (
        "A model without clinical validation. Its output is not a finding about a "
        "patient."
    ),
    "untrained": (
        "An architecture that shipped without trained weights. It cannot produce a "
        "finding."
    ),
    "deterministic_algorithm": (
        "Classical processing with no training data and no learned parameters."
    ),
}


@dataclass(frozen=True)
class Evidence:
    """What is known about one feature of the workstation."""

    level: str
    summary: str
    #: The cohort the feature was tested on, or an empty string.
    validation: str = ""
    #: The licence of the training data, or an empty string.
    licence: str = ""
    #: "permitted", "research_only" or "not_applicable".
    commercial_use: str = "not_applicable"
    #: What the feature may not be used for, in one sentence each.
    limitations: Tuple[str, ...] = field(default=())
    #: The model card that holds the full statement.
    model_card: str = ""
    #: The citation of the published source, for a rule.
    citation: str = ""

    def as_dict(self) -> Dict[str, object]:
        """The evidence as the API and the front end read it."""
        return {
            "level": self.level,
            "level_meaning": LEVELS.get(self.level, ""),
            "summary": self.summary,
            "validation": self.validation,
            "licence": self.licence,
            "commercial_use": self.commercial_use,
            "limitations": list(self.limitations),
            "model_card": self.model_card,
            "citation": self.citation,
        }


#: The evidence of every panel that reads an image, a waveform or a recording.
PANELS: Dict[str, Evidence] = {
    "breath": Evidence(
        level="experimental_model",
        summary=(
            "Classifies a lung-sound recording as normal, crackle, wheeze or both, "
            "from the architecture of the SPRSound challenge."
        ),
        validation=(
            "Held-out macro-F1 0.561 on the SPRSound corpus. The corpus is a "
            "paediatric one."
        ),
        licence="SPRSound: CC BY 4.0",
        commercial_use="permitted",
        limitations=(
            "The corpus is paediatric. The model was not trained or validated on "
            "adult chest acoustics, and the app refuses an adult record for that "
            "reason.",
            "A macro-F1 of 0.561 is a modest score. The output is a suggestion to "
            "listen again, not a finding.",
            "There is no clinical validation: no patient outcome was measured.",
        ),
        model_card="MODEL_CARDS.md#breath_v1",
    ),
    "cxr": Evidence(
        level="experimental_model",
        summary=(
            "Segments the lungs, the heart and the trachea of a chest radiograph and "
            "classifies fourteen pathology classes."
        ),
        validation=(
            "None. Both the segmentation and the classifier were trained on "
            "synthetic radiographs generated in-house."
        ),
        licence="n/a — generated in-house (synthetic radiographs)",
        commercial_use="permitted",
        limitations=(
            "The weights were trained on synthetic images. Nothing in the "
            "repository shows that they read a real radiograph.",
            "There is no clinical validation and no metric on a human cohort.",
            "The output is research material and must not appear in a report as a "
            "finding.",
        ),
        model_card="MODEL_CARDS.md#cxr_classifier_v1",
    ),
    "spirometry": Evidence(
        level="experimental_model",
        summary=(
            "Learns a pattern from a spirometry trace: normal, obstructive, "
            "restrictive or mixed."
        ),
        validation=(
            "None. The model was trained on synthetic PFT traces generated in "
            "house."
        ),
        licence="n/a — generated in-house (synthetic PFT traces)",
        commercial_use="permitted",
        limitations=(
            "The weights were trained on synthetic traces. The reference values "
            "and the z-scores of the GLI are the part of this view that a clinician "
            "can rely on; the learned pattern is research material.",
            "There is no clinical validation on human traces.",
        ),
        model_card="MODEL_CARDS.md#spirometry_v1",
    ),
    "ct_emphysema": Evidence(
        level="validated_model",
        summary=(
            "Classifies the emphysema subtype and regresses its severity from a "
            "thoracic CT."
        ),
        validation=(
            "Tested against the Computed Tomography Emphysema Database of the "
            "University of Copenhagen."
        ),
        licence=(
            "Computed Tomography Emphysema Database: research use, no "
            "redistribution"
        ),
        commercial_use="research_only",
        limitations=(
            "The licence of the training corpus does not allow redistribution. The "
            "weights may not be shipped in a commercially distributed build.",
            "The quantification depends on the CT protocol. A low-dose and a "
            "standard-dose study do not give the same numbers for the same lung.",
        ),
        model_card="MODEL_CARDS.md#ct_emphysema_v1",
    ),
    "ct_quant": Evidence(
        level="validated_model",
        summary=(
            "Segments the lung and the parenchymal tissue of a thoracic CT and "
            "quantifies them."
        ),
        validation="Tested against TotalSegmentator v2.0.1.",
        licence="TotalSegmentator: CC BY 4.0",
        commercial_use="permitted",
        limitations=(
            "The result depends on the DICOM metadata being normalised: the "
            "rescale slope and intercept, the slice spacing and the reconstruction "
            "kernel change the volumes.",
            "A clinical validation on a public cohort is not a clearance in any "
            "jurisdiction.",
        ),
        model_card="MODEL_CARDS.md#ct_quant_v2",
    ),
    "sleep_staging": Evidence(
        level="validated_model",
        summary="Stages a sleep recording from an EEG signal.",
        validation="Tested against the Sleep-EDF Expanded (Sleep Cassette) dataset.",
        licence="Sleep-EDF: CC BY 4.0",
        commercial_use="permitted",
        limitations=(
            "The validation cohort is mostly healthy and mild sleep apnoea, on the "
            "older montages of the cassette set. A clinical polysomnogram with "
            "severe apnoea, periodic limb movements or COPD overlap is a "
            "different distribution.",
            "A public-cohort validation is not a clearance in any jurisdiction.",
        ),
        model_card="MODEL_CARDS.md#sleep_staging_v1",
    ),
    "adherence": Evidence(
        level="validated_model",
        summary=(
            "Recognises inhaler actuation, inhalation and exhalation in a recording, "
            "and estimates the peak inspiratory flow of the inhalation."
        ),
        validation=(
            "Tested against the DPI-Watch inhaler sound dataset and against the "
            "Taylor et al. inhaler audio and spirometry flow data."
        ),
        licence="DPI-Watch: CC BY 4.0; Taylor et al.: CC0 1.0",
        commercial_use="permitted",
        limitations=(
            "The number is a technique measure, not a dose. It does not say how "
            "much drug reached the lung.",
        ),
        model_card="MODEL_CARDS.md#adherence_v1",
    ),
    "prognostication": Evidence(
        level="validated_model",
        summary=(
            "Stratifies the risk of death of patients with non-small-cell lung "
            "cancer from the planning CT, the radiotherapy gross tumour volume and "
            "the clinical table."
        ),
        validation=(
            "5-fold cross-validation over 422 patients of the TCIA NSCLC-Radiomics "
            "collection, cross-validated C-index 0.610 ± 0.045."
        ),
        licence="TCIA NSCLC-Radiomics (Lung1): CC BY-NC 3.0",
        commercial_use="research_only",
        limitations=(
            "The licence of the training collection is non-commercial. The weights "
            "may not be shipped in a commercially distributed build.",
            "A C-index of 0.610 is close to chance and the confidence interval "
            "crosses it. The result discriminates poorly.",
            "The radiomics features depend on the scanner, the slice thickness and "
            "the reconstruction kernel, and the validation cohort is one archive.",
        ),
        model_card="MODEL_CARDS.md#prognostication_v1",
    ),
    "classical_cv": Evidence(
        level="deterministic_algorithm",
        summary=(
            "Measures the lung volume and the airway dimensions of a CT volume with "
            "classical image processing. No learned parameters."
        ),
        validation=(
            "Checked against a reference segmentation on the slices in the "
            "repository."
        ),
        licence="not applicable: no training data",
        commercial_use="not_applicable",
        limitations=(
            "The measurement is only as good as the input volume. A CT that was "
            "not normalised gives a number that cannot be compared with anything.",
        ),
        model_card="",
    ),
    "fusion": Evidence(
        level="untrained",
        summary=(
            "A multimodal head that would combine breath sounds, a chest X-ray and "
            "spirometry. It shipped without trained weights."
        ),
        validation="None. No training run ever happened.",
        licence="n/a - no training data was ever used",
        commercial_use="research_only",
        limitations=(
            "The head was never trained, so it cannot produce a finding. The app "
            "keeps it behind the research switch and says so on the panel.",
            "A panel that can only ever say 'no finding' invites false reassurance "
            "in a diagnostic tool, so it is not part of a commercial build.",
        ),
        model_card="MODEL_CARDS.md#fusion_v1",
    ),
}


#: The instruments whose **questionnaire** is owned by somebody else.
#:
#: The arithmetic of a score is not copyrightable, and the app does not
#: ship the questionnaire: the clinician enters the answers of a form
#: they hold a licence for. The rights holder is named here so that the
#: limitation travels with the instrument and not only with this file.
INSTRUMENT_RIGHTS: Dict[str, Dict[str, str]] = {
    "epworth": {
        "rights_holder": "The Epworth Sleepiness Scale is owned by the University "
        "of Melbourne (Dr Murray Johns) and is distributed by Mapi Research Trust.",
        "note": (
            "The app ships the arithmetic of the scale and not the form. The "
            "licence of the form is the licence of the instrument, and a "
            "commercial deployment needs one."
        ),
    },
    "cat": {
        "rights_holder": "The COPD Assessment Test is owned by GlaxoSmithKline and "
        "is administered by Mapi Research Trust.",
        "note": (
            "The app ships the arithmetic of the test and not the form. A "
            "commercial deployment needs a licence from the rights holder."
        ),
    },
    "act": {
        "rights_holder": "The Asthma Control Test is owned by its developers and "
        "distributed by Mapi Research Trust.",
        "note": (
            "The app ships the arithmetic of the test and not the form. A "
            "commercial deployment needs a licence from the rights holder."
        ),
    },
}


#: The distributions a build can be made for, and what each one allows.
DISTRIBUTIONS: Dict[str, Dict[str, object]] = {
    "research": {
        "meaning": (
            "A research and education distribution. Every panel is available, "
            "including the ones whose training data may not be redistributed "
            "commercially."
        ),
        "allows_non_commercial_models": True,
    },
    "commercial": {
        "meaning": (
            "A commercial distribution. A panel whose training data carries a "
            "non-commercial or a no-redistribution licence is refused at run "
            "time, because the weights of that panel may not be shipped in it."
        ),
        "allows_non_commercial_models": False,
    },
}


def panel_evidence(panel: str) -> Evidence:
    """The evidence of a panel, or a neutral one when it is unknown."""
    return PANELS.get(
        panel,
        Evidence(
            level="published_rule",
            summary="No model evidence is recorded for this feature.",
        ),
    )


def commercial_blocked_panels(distribution: str) -> List[str]:
    """The panels a distribution may not run.

    A build for commercial distribution may not carry the weights of a
    panel whose training data may not be redistributed. The block is on
    the **panel**, because the weights are what the licence covers.
    """
    allows = DISTRIBUTIONS.get(distribution, DISTRIBUTIONS["research"])
    if allows.get("allows_non_commercial_models"):
        return []
    return [
        name
        for name, evidence in PANELS.items()
        if evidence.commercial_use == "research_only"
    ]


def in_distribution(panel: str, distribution: str) -> bool:
    """Whether a panel may run in a distribution."""
    return panel not in commercial_blocked_panels(distribution)
