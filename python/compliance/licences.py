"""The licence of every corpus, questionnaire and dependency Stethos uses.

The licence of the **training data** decides whether the weights may be
redistributed at all.  A weight trained on a corpus that carries a
non-commercial or a no-redistribution term carries that restriction
into the binary that ships it, and a binary that ships it is a
licence question in the package rather than a note in a file.

This module is the one place where those terms are written down as
data.  The front end reads it, the build reads it, the export prints
it, and a test reads it against the model cards and against the
registry of the evidence, so that the three cannot drift apart.

The kinds of record
-------------------

``dataset``
    A corpus of images, waveforms or traces.  The licence of the
    corpus travels into the weights trained on it.

``questionnaire``
    An instrument whose **form** belongs to somebody else.  The
    arithmetic of a score is not copyrightable, and the app ships the
    arithmetic and not the form.  A commercial deployment needs a
    licence for the form from the rights holder.

``software`` and ``font``
    A dependency of the build, with its own licence and attribution.

The three answers that matter
-----------------------------

``redistribution``
    May the artefact be **shipped** in a package?  ``permitted``,
    ``research_only`` (it may travel in a research build and not in a
    commercial one) or ``not_permitted``.

``commercial_use``
    May it be **sold**?  ``permitted``, ``research_only``,
    ``requires_permission`` (a licence from the rights holder has to
    be in place before the first payment) or ``not_applicable``.

``action``
    What has to happen, in one sentence, before money changes hands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

__all__ = [
    "LicenceRecord",
    "LICENCES",
    "records",
    "record",
    "datasets",
    "questionnaires",
    "attribution_required",
    "redistribution_blocked",
    "permission_required",
    "commercial_release_blockers",
    "notice_text",
]


@dataclass(frozen=True)
class LicenceRecord:
    """The licence of one corpus, form or dependency."""

    id: str
    name: str
    kind: str
    source: str
    #: The canonical licence.  The model cards and the registry of the
    #: evidence name the same string, so the three cannot drift apart.
    licence: str
    #: The licence as it is written out for a reader, with the name of
    #: the corpus in front of it.
    licence_text: str
    #: "permitted", "research_only", "not_permitted" or "not_applicable".
    redistribution: str
    #: "permitted", "research_only", "requires_permission" or
    #: "not_applicable".
    commercial_use: str
    #: Does a package that carries this have to name it?
    attribution: bool
    #: The panels whose weights carry this licence.
    panels: Tuple[str, ...] = field(default=())
    #: The shipped weights that were trained on this corpus.
    models: Tuple[str, ...] = field(default=())
    #: The instruments whose **form** this covers.
    instruments: Tuple[str, ...] = field(default=())
    #: What has to happen before money changes hands.
    action: str = ""
    #: Anything else the reader has to know.
    notes: str = ""

    def as_dict(self) -> Dict[str, object]:
        """The record as the API and the documents read it."""
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "licence": self.licence,
            "licence_text": self.licence_text,
            "redistribution": self.redistribution,
            "commercial_use": self.commercial_use,
            "attribution": self.attribution,
            "panels": list(self.panels),
            "models": list(self.models),
            "instruments": list(self.instruments),
            "action": self.action,
            "notes": self.notes,
        }


#: Every licence Stethos has to answer for.
LICENCES: Dict[str, LicenceRecord] = {
    "sprsound": LicenceRecord(
        id="sprsound",
        name="SPRSound (IEEE BioCAS Respiratory Sound Track Challenge)",
        kind="dataset",
        source="https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound",
        licence="CC BY 4.0",
        licence_text="SPRSound: CC BY 4.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        panels=("breath",),
        models=("breath_v1",),
        action=(
            "Nothing is owed for the licence. The corpus is paediatric, so the "
            "model is refused an adult record, and the package carries the "
            "attribution."
        ),
        notes=(
            "The corpus is a paediatric one: 12 007 of the 12 016 windows come "
            "from patients under 18 and the median age is 4. The licence does "
            "not say anything about the population and the performance on "
            "adults is unknown."
        ),
    ),
    "covid_ct": LicenceRecord(
        id="covid_ct",
        name="COVID-19 CT Lung and Infection Segmentation Benchmark",
        kind="dataset",
        source="https://zenodo.org/records/3757476",
        licence="CC BY 4.0",
        licence_text="COVID-19 CT Lung and Infection Segmentation Benchmark: CC BY 4.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        panels=(),
        action=(
            "Nothing is owed. The corpus was used to check the lung "
            "segmentation on scanners it was not trained on, and no weights "
            "are derived from it."
        ),
        notes=(
            "Only 10 of the 20 volumes carry Hounsfield units. The tissue "
            "quantification does not transfer to infection, so the ground-glass "
            "percentage must not be read as the extent of the infection."
        ),
    ),
    "emphysema_db": LicenceRecord(
        id="emphysema_db",
        name="Computed Tomography Emphysema Database (University of Copenhagen)",
        kind="dataset",
        source="https://sid.erda.dk/share_redirect/DZhUS7zj0a",
        licence="research use, no redistribution",
        licence_text="Research use. Redistribution of the corpus is not permitted.",
        redistribution="not_permitted",
        commercial_use="research_only",
        attribution=True,
        panels=("ct_emphysema",),
        models=("ct_emphysema_v1",),
        action=(
            "The weights of the emphysema model may not be shipped in a "
            "commercial package. The file is left out of the commercial build "
            "and the panel is refused at run time. A commercial build ships the "
            "deterministic calculators only, or a model trained on a corpus "
            "whose licence allows it."
        ),
        notes=(
            "The corpus stays in the research build and the repository of the "
            "training run. A release that ships the weights would be a breach "
            "of the term."
        ),
    ),
    "nsclc_radiomics": LicenceRecord(
        id="nsclc_radiomics",
        name="TCIA NSCLC-Radiomics (Lung1)",
        kind="dataset",
        source="https://www.cancerimagingarchive.net/collection/nsclc-radiomics/",
        licence="CC BY-NC 3.0",
        licence_text="TCIA NSCLC-Radiomics (Lung1): CC BY-NC 3.0",
        redistribution="research_only",
        commercial_use="research_only",
        attribution=True,
        panels=("prognostication",),
        models=("prognostication_v1",),
        action=(
            "The weights of the survival model may not be shipped in a "
            "commercial package, because the corpus is non-commercial. The file "
            "is left out of the commercial build and the panel is refused at "
            "run time."
        ),
        notes=(
            "CC BY-NC 3.0 permits the redistribution of the corpus itself with "
            "the non-commercial term, and it permits a package to carry the "
            "weights only while that package is non-commercial. A commercial "
            "sale needs a different corpus or a permission."
        ),
    ),
    "sleep_edfx": LicenceRecord(
        id="sleep_edfx",
        name="Sleep-EDF Expanded (Sleep Cassette), PhysioNet",
        kind="dataset",
        source="https://physionet.org/content/sleep-edfx/1.0.0/",
        licence="CC BY 4.0",
        licence_text="Sleep-EDF: CC BY 4.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        panels=("sleep_staging",),
        models=("sleep_staging_v1",),
        action="Nothing is owed for the licence. The package carries the attribution.",
        notes=(
            "The corpus carries no respiratory or arousal annotation, so the "
            "apnoea-hypopnoea index has no number and the app reports no "
            "number for it."
        ),
    ),
    "dpi_watch": LicenceRecord(
        id="dpi_watch",
        name="DPI-Watch: An Inhaler Sound Dataset",
        kind="dataset",
        source="https://zenodo.org/records/15221786",
        licence="CC BY 4.0",
        licence_text="DPI-Watch: CC BY 4.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        panels=("adherence",),
        models=("adherence_v1",),
        action="Nothing is owed for the licence. The package carries the attribution.",
        notes=(
            "Seven healthy adults using one dry-powder inhaler. Other inhalers, "
            "pressurised metered-dose inhalers and noisy rooms are out of "
            "distribution."
        ),
    ),
    "inhaler_flow": LicenceRecord(
        id="inhaler_flow",
        name="Inhaler audio and spirometry flow data, Taylor et al.",
        kind="dataset",
        source="https://zenodo.org/records/5016951",
        licence="CC0 1.0",
        licence_text="Taylor et al.: CC0 1.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=False,
        panels=("adherence",),
        models=("adherence_technique_v1",),
        action="Nothing is owed. The dedication is optional and is made anyway.",
        notes=(
            "The absolute flow depends on the gain of the recording device, so "
            "the estimate is reported only for a calibrated recording and is "
            "absent otherwise."
        ),
    ),
    "totalsegmentator": LicenceRecord(
        id="totalsegmentator",
        name="TotalSegmentator (large and small), Zenodo 10047292 / 10047263",
        kind="dataset",
        source="https://zenodo.org/records/10047292",
        licence="CC BY 4.0",
        licence_text="TotalSegmentator: CC BY 4.0",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        panels=("ct_quant",),
        models=("ct_quant_v2",),
        action="Nothing is owed for the licence. The package carries the attribution.",
        notes=(
            "The quantification depends on the protocol of the scan. The "
            "rescale slope, the intercept, the slice spacing and the "
            "reconstruction kernel change the volumes."
        ),
    ),
    "synthetic_cxr": LicenceRecord(
        id="synthetic_cxr",
        name="Synthetic chest radiographs generated in-house",
        kind="dataset",
        source="generated in this repository",
        licence="n/a — generated in-house",
        licence_text="n/a — generated in-house",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=False,
        panels=("cxr",),
        models=("cxr_classifier_v1", "cxr_segmenter_v1"),
        action=(
            "The licence is not the obstacle: the absence of any clinical "
            "validation is. The panel stays behind the research switch until "
            "it has been validated on a cohort of real radiographs."
        ),
        notes=(
            "Nothing in the repository shows that the weights read a real "
            "radiograph. They were trained on radiographs this project drew."
        ),
    ),
    "synthetic_pft": LicenceRecord(
        id="synthetic_pft",
        name="Synthetic pulmonary function traces generated in-house",
        kind="dataset",
        source="generated in this repository",
        licence="n/a — generated in-house",
        licence_text="n/a — generated in-house",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=False,
        panels=("spirometry",),
        models=("spirometry_v1",),
        action=(
            "The licence is not the obstacle: the absence of any clinical "
            "validation is. The learned pattern stays behind the research "
            "switch. The reference values of the GLI are published rules and "
            "they are not behind it."
        ),
    ),
    "synthetic_audio": LicenceRecord(
        id="synthetic_audio",
        name="Synthetic audio generated in-house",
        kind="dataset",
        source="generated in this repository",
        licence="n/a — generated in-house",
        licence_text="n/a — generated in-house",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=False,
        panels=(),
        action="Nothing is owed.",
        notes=(
            "The synthetic audio is used to test the audio pipeline end to end. "
            "No shipped weight is trained on it."
        ),
    ),
    "fusion_head": LicenceRecord(
        id="fusion_head",
        name="The fusion head (never trained)",
        kind="model",
        source="this repository",
        licence="n/a - no training data was ever used",
        licence_text="n/a - no training data was ever used",
        redistribution="permitted",
        commercial_use="not_applicable",
        attribution=False,
        panels=("fusion",),
        models=("fusion_v1",),
        action=(
            "Nothing is owed, because nothing was trained. The head stays "
            "behind the research switch and is refused in a commercial build."
        ),
        notes=(
            "The head was never trained, so it has no training data, no "
            "corpus and no licence question. It cannot produce a finding."
        ),
    ),
    "classical_cv_rules": LicenceRecord(
        id="classical_cv_rules",
        name="The classical CT measurement rules",
        kind="algorithm",
        source="this repository",
        licence="not applicable: no training data",
        licence_text="not applicable: no training data",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=False,
        panels=("classical_cv",),
        models=(),
        action=(
            "Nothing is owed. The rules have no learned parameters and no "
            "training data. They are still a medical device, and the "
            "regulatory path is in docs/REGULATORY.md."
        ),
    ),
    "epworth_form": LicenceRecord(
        id="epworth_form",
        name="Epworth Sleepiness Scale (the form)",
        kind="questionnaire",
        source="University of Melbourne, distributed by Mapi Research Trust",
        licence="proprietary form",
        licence_text="Proprietary. The form is not in the public domain.",
        redistribution="not_permitted",
        commercial_use="requires_permission",
        attribution=True,
        instruments=("epworth",),
        action=(
            "A licence from the rights holder is needed before a commercial "
            "deployment. The app ships the arithmetic of the scale and not the "
            "form, and the form is entered by the clinician."
        ),
        notes=(
            "The arithmetic of a published scale is not copyrightable. The "
            "wording and the layout of the form are."
        ),
    ),
    "cat_form": LicenceRecord(
        id="cat_form",
        name="COPD Assessment Test (the form)",
        kind="questionnaire",
        source="GlaxoSmithKline, administered by Mapi Research Trust",
        licence="proprietary form",
        licence_text="Proprietary. The form is not in the public domain.",
        redistribution="not_permitted",
        commercial_use="requires_permission",
        attribution=True,
        instruments=("cat",),
        action=(
            "A licence from the rights holder is needed before a commercial "
            "deployment. The app ships the arithmetic of the test and not the "
            "form."
        ),
    ),
    "act_form": LicenceRecord(
        id="act_form",
        name="Asthma Control Test (the form)",
        kind="questionnaire",
        source="The developers of the test, distributed by Mapi Research Trust",
        licence="proprietary form",
        licence_text="Proprietary. The form is not in the public domain.",
        redistribution="not_permitted",
        commercial_use="requires_permission",
        attribution=True,
        instruments=("act",),
        action=(
            "A licence from the rights holder is needed before a commercial "
            "deployment. The app ships the arithmetic of the test and not the "
            "form."
        ),
    ),
    "ccq_form": LicenceRecord(
        id="ccq_form",
        name="COPD Control Questionnaire (the form)",
        kind="questionnaire",
        source="The developers of the questionnaire, distributed by Mapi Research Trust",
        licence="proprietary form",
        licence_text="Proprietary. The form is not in the public domain.",
        redistribution="not_permitted",
        commercial_use="requires_permission",
        attribution=True,
        instruments=(),
        action=(
            "A licence from the rights holder is needed before a commercial "
            "deployment. The app ships the arithmetic of the questionnaire and "
            "not the form."
        ),
        notes=(
            "The instrument is **not shipped yet**: there is no CCQ calculator "
            "in the registry of the instruments. The record is here so that "
            "the licence is settled before the calculator is written, not "
            "after."
        ),
    ),
    "nvidia_cuda_runtime": LicenceRecord(
        id="nvidia_cuda_runtime",
        name="The NVIDIA CUDA runtime of the GPU builds",
        kind="software",
        source=(
            "the nvidia-*-cu12 wheels: the CUDA 12 runtime, cuBLAS, cuFFT, "
            "cuRAND, NVRTC and cuDNN 9"
        ),
        licence="NVIDIA CUDA Toolkit EULA",
        licence_text=(
            "NVIDIA CUDA Toolkit EULA, Attachment A (the redistributable files)"
        ),
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        action=(
            "Nothing is owed for the bundled files beyond shipping them "
            "unmodified and keeping this notice. The app does not patch them, "
            "does not ship the toolkit, and the GPU is optional: every build "
            "runs on the CPU without them."
        ),
        notes=(
            "The Linux and the Windows CUDA installers carry these libraries "
            "in the sidecar. The CPU and ROCm builds do not. The grant is "
            "section 1.2 of the EULA: the application has functionality "
            "beyond the bundled files, and only that application accesses "
            "them."
        ),
    ),
    "sil_font": LicenceRecord(
        id="sil_font",
        name="Inter (SIL Open Font License) and the fonts of the interface",
        kind="font",
        source="the SIL Open Font License, version 1.1",
        licence="OFL-1.1",
        licence_text="SIL Open Font License 1.1",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        action=(
            "Nothing is owed beyond shipping the licence of the font, which "
            "the package does."
        ),
    ),
    "pyspiro_tables": LicenceRecord(
        id="pyspiro_tables",
        name=(
            "The GLI and the NHANES look-up tables of the lung function "
            "reference equations, transcribed from pyspiro"
        ),
        kind="reference_tables",
        source=(
            "the pyspiro package (Pott H, Schmeck B, Heider D, Martin R), "
            "version 1.0.0"
        ),
        licence="MIT",
        licence_text="MIT Licence, Copyright (c) 2024 OnlineArts",
        redistribution="permitted",
        commercial_use="permitted",
        attribution=True,
        action=(
            "Nothing is owed beyond shipping the notice of the licence. The "
            "package carries it in python/clinical/data/pft/LICENSE-pyspiro."
        ),
        notes=(
            "The files are the published look-up tables of the Global Lung "
            "Function Initiative (the transfer factor of 2017, the static lung "
            "volumes of 2021 and the race-neutral spirometry of 2022) and of "
            "the Third National Health and Nutrition Examination Survey (the "
            "peak flow and the FEF25-75 of 1999). The equations themselves are "
            "published rules with their own citations, and the app prints "
            "those citations with every value."
        ),
    ),
}


def records() -> List[LicenceRecord]:
    """Every licence record, in a stable order."""
    return [LICENCES[key] for key in sorted(LICENCES)]


def record(identifier: str) -> LicenceRecord:
    """One record, or a neutral one when it is unknown."""
    return LICENCES.get(
        identifier,
        LicenceRecord(
            id=identifier,
            name=identifier,
            kind="unknown",
            source="",
            licence="unknown",
            licence_text="unknown",
            redistribution="not_permitted",
            commercial_use="requires_permission",
            attribution=True,
            action="The licence of this item is not recorded. It may not ship.",
        ),
    )


def datasets() -> List[LicenceRecord]:
    """The corpora."""
    return [item for item in records() if item.kind == "dataset"]


def questionnaires() -> List[LicenceRecord]:
    """The forms whose rights belong to somebody else."""
    return [item for item in records() if item.kind == "questionnaire"]


def attribution_required() -> List[LicenceRecord]:
    """The records that a package has to name."""
    return [item for item in records() if item.attribution]


def redistribution_blocked(distribution: str) -> List[str]:
    """The identifiers a distribution may not carry.

    A **research** build may carry a corpus whose licence forbids
    redistribution, because the research build is not the thing that is
    distributed.  A **commercial** build may not: the weights of a
    corpus that forbids redistribution travel into the package, and the
    package is the distribution.
    """
    if distribution != "commercial":
        return []
    return [
        item.id
        for item in records()
        if item.redistribution in ("not_permitted", "research_only")
        and item.kind in ("dataset", "questionnaire")
    ]


def permission_required() -> List[str]:
    """The identifiers a licence has to be obtained for."""
    return [
        item.id
        for item in records()
        if item.commercial_use == "requires_permission"
    ]


def commercial_release_blockers() -> List[Dict[str, str]]:
    """What stands between the repository and a commercial sale.

    The list is empty only when every corpus may be redistributed
    commercially and every form has its licence.  It is the checklist
    the release script reads.
    """
    blockers: List[Dict[str, str]] = []
    for item in records():
        if item.commercial_use == "requires_permission":
            blockers.append({
                "id": item.id,
                "kind": item.kind,
                "reason": "a licence from the rights holder has to be in place",
                "action": item.action,
            })
        elif item.commercial_use == "research_only":
            blockers.append({
                "id": item.id,
                "kind": item.kind,
                "reason": "the artefact may not be sold",
                "action": item.action,
            })
        elif item.redistribution in ("not_permitted", "research_only"):
            blockers.append({
                "id": item.id,
                "kind": item.kind,
                "reason": "the artefact may not be redistributed in a commercial package",
                "action": item.action,
            })
    return blockers


def notice_text() -> str:
    """The third-party notice that a package has to carry.

    It names every corpus the weights of the package were trained on,
    its licence and where it came from, and every form whose rights
    belong to somebody else.  A package that ships a weight carries
    the notice of the corpus it was trained on.
    """
    lines = [
        "Stethos — third-party notices",
        "================================",
        "",
        "This package contains the following third-party material.",
        "",
        "Datasets used to train the models that this package carries",
        "------------------------------------------------------------",
        "",
    ]
    for item in datasets():
        panels = ", ".join(item.panels) if item.panels else "no shipped weight"
        lines.append(f"- {item.name}")
        lines.append(f"  licence: {item.licence_text}")
        lines.append(f"  source: {item.source}")
        lines.append(f"  used for: {panels}")
        if item.notes:
            lines.append(f"  note: {item.notes}")
        lines.append("")

    lines.extend([
        "Instruments whose form is owned by somebody else",
        "------------------------------------------------",
        "",
    ])
    for item in questionnaires():
        lines.append(f"- {item.name}")
        lines.append(f"  rights holder: {item.source}")
        lines.append(f"  licence: {item.licence}")
        lines.append(
            "  the app ships the arithmetic of this instrument and not the "
            "form; the form is entered by the clinician"
        )
        lines.append("")

    lines.extend([
        "Software, fonts and look-up tables",
        "----------------------------------",
        "",
    ])
    for item in records():
        if item.kind not in ("software", "font", "reference_tables"):
            continue
        lines.append(f"- {item.name}")
        lines.append(f"  licence: {item.licence}")
        lines.append(f"  source: {item.source}")
        lines.append("")

    lines.extend([
        "The full licence audit is in docs/LICENSING.md and is generated from",
        "python/compliance/licences.py, so it cannot drift away from the build.",
    ])
    return "\n".join(lines) + "\n"
