"""Exports of the whole record of a patient.

A session report answers *what did this examination find*. A clinician
also needs the other question: *what is the story of this patient*. This
module builds the three artefacts that answer it, from the record store
and from nothing else:

* a **longitudinal PDF** — the patient, every examination, every
  measurement and the care plan, in the order they happened,
* a **CSV of the measurements** (and one of the clinical scores), for a
  spreadsheet or a statistician,
* a **ZIP** that carries all of the above together with the FHIR bundle
  and one PDF per examination.

The distinction the whole project is about is kept in every artefact:
a value is marked *measured* or *estimate*, and a clinical score is
marked *derived* and carries the citation of its rule. The exports are
written on the machine and never leave it.
"""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

__all__ = [
    "clinical_scores_csv",
    "export_patient_pdf",
    "export_patient_zip",
    "export_visit_note_pdf",
    "observations_csv",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _date(value: Any) -> str:
    text = str(value or "")
    return text[:10] if len(text) >= 10 else (text or "—")


def _text(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return str(value)


def _wrap(value: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(_text(value)), style)


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "StethosTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=colors.HexColor("#1a1a1a"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "StethosSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#666666"),
            spaceAfter=14,
        ),
        "h2": ParagraphStyle(
            "StethosH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#1a1a1a"),
            spaceBefore=14,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "StethosBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#222222"),
        ),
        "cell": ParagraphStyle(
            "StethosCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=9.4,
            textColor=colors.HexColor("#222222"),
        ),
        "cell_bold": ParagraphStyle(
            "StethosCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=9.4,
            textColor=colors.HexColor("#111111"),
        ),
        "small": ParagraphStyle(
            "StethosSmall",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9,
            textColor=colors.HexColor("#666666"),
        ),
    }


def _table(rows: List[List[Any]], widths: List[float], styles) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111111")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cfcfcf")),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return table


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(
        0.6 * inch,
        0.42 * inch,
        "Stethos — research tool, not a medical device. Confirm every finding with a clinician.",
    )
    canvas.drawRightString(letter[0] - 0.6 * inch, 0.42 * inch, f"page {doc.page}")
    canvas.restoreState()


def _value(value: Any, unit: Optional[str]) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        text = f"{value:.2f}".rstrip("0").rstrip(".")
    else:
        text = str(value)
    return f"{text} {unit}".strip() if unit else text


def _finding(study: Dict[str, Any], styles) -> Paragraph:
    """The finding of one examination, with the note of its modality.

    The note is written by the modality and stored with the result of
    the examination. A record that carries the finding and drops the
    note says that a network read a patient — which is not what
    happened, and the sentence costs one line.
    """
    summary = str(study.get("summary") or "—")
    result = study.get("result")
    note = ""
    if isinstance(result, dict):
        note = str(result.get("clinical_note") or "").strip()
    if not note:
        return Paragraph(escape(summary), styles["cell"])
    return Paragraph(
        f"{escape(summary)}<br/><font size=6.6 color='#777777'>{escape(note)}</font>",
        styles["cell"],
    )


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


OBSERVATION_COLUMNS = [
    "patient_id",
    "observed_at",
    "code",
    "display",
    "value",
    "unit",
    "source",
    "interpretation",
    "study_id",
]

SCORE_COLUMNS = [
    "patient_id",
    "computed_at",
    "score_id",
    "name",
    "score",
    "max_score",
    "band",
    "detail",
    "inputs",
    "citation",
    "author",
]


def observations_csv(observations: Iterable[Dict[str, Any]]) -> str:
    """Every measurement of the record, one row each.

    ``source`` says *measured* or *estimate*. The column exists so that a
    spreadsheet cannot quietly add a model estimate to the measurements.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(OBSERVATION_COLUMNS)
    for observation in observations:
        writer.writerow(
            [
                observation.get("patient_id", ""),
                observation.get("observed_at", ""),
                observation.get("code", ""),
                observation.get("display", ""),
                "" if observation.get("value") is None else observation.get("value"),
                observation.get("unit", ""),
                "measured" if observation.get("measured") else "estimate",
                observation.get("interpretation", ""),
                observation.get("study_id", ""),
            ]
        )
    return buffer.getvalue()


def clinical_scores_csv(scores: Iterable[Dict[str, Any]]) -> str:
    """Every stored clinical score, with its inputs and its citation."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(SCORE_COLUMNS)
    for record in scores:
        result = record.get("result") or {}
        writer.writerow(
            [
                record.get("patient_id", ""),
                record.get("computed_at", ""),
                record.get("score_id", ""),
                record.get("name", ""),
                result.get("score", ""),
                result.get("max_score", ""),
                result.get("band", record.get("band", "")),
                result.get("detail", ""),
                json.dumps(record.get("inputs") or {}, ensure_ascii=False, sort_keys=True),
                result.get("citation", ""),
                record.get("author", ""),
            ]
        )
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# the longitudinal PDF
# ---------------------------------------------------------------------------


def _pdf_story(
    patient: Dict[str, Any],
    studies: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
    care_plans: List[Dict[str, Any]],
    clinical_scores: List[Dict[str, Any]],
    styles,
    visit_notes: Optional[List[Dict[str, Any]]] = None,
) -> list:
    story: list = []
    story.append(Paragraph("Stethos — Patient Record Summary", styles["title"]))
    story.append(
        Paragraph(
            f"Generated {_now()} · the record of one patient, oldest first",
            styles["subtitle"],
        )
    )

    # -- patient ----------------------------------------------------------
    story.append(Paragraph("Patient", styles["h2"]))
    rows: List[List[Any]] = [
        [
            _wrap("Identifier", styles["cell_bold"]),
            _wrap(patient.get("patient_id"), styles["cell"]),
            _wrap("Age", styles["cell_bold"]),
            _wrap(_text(patient.get("age")), styles["cell"]),
        ],
        [
            _wrap("Sex", styles["cell_bold"]),
            _wrap(_text(patient.get("sex")), styles["cell"]),
            _wrap("BMI", styles["cell_bold"]),
            _wrap(_text(patient.get("bmi")), styles["cell"]),
        ],
        [
            _wrap("Height (cm)", styles["cell_bold"]),
            _wrap(_text(patient.get("height_cm")), styles["cell"]),
            _wrap("Weight (kg)", styles["cell_bold"]),
            _wrap(_text(patient.get("weight_kg")), styles["cell"]),
        ],
    ]
    story.append(_table(rows, [1.1 * inch, 2.55 * inch, 1.0 * inch, 2.55 * inch], styles))

    list_fields = [
        ("Medications", patient.get("medications")),
        ("Allergies", patient.get("allergies")),
        ("Comorbidities", patient.get("comorbidities")),
    ]
    for label, values in list_fields:
        if values:
            joined = ", ".join(str(value) for value in values)
            story.append(
                Paragraph(f"<b>{escape(label)}:</b> {escape(joined)}", styles["body"])
            )

    # -- clinical scores --------------------------------------------------
    if clinical_scores:
        story.append(Paragraph("Clinical scores", styles["h2"]))
        rows = [[
            _wrap("Date", styles["cell_bold"]),
            _wrap("Score", styles["cell_bold"]),
            _wrap("Result", styles["cell_bold"]),
            _wrap("Band", styles["cell_bold"]),
            _wrap("Interpretation", styles["cell_bold"]),
        ]]
        for record in clinical_scores:
            result = record.get("result") or {}
            rows.append([
                _wrap(_date(record.get("computed_at")), styles["cell"]),
                _wrap(record.get("name") or record.get("score_id"), styles["cell"]),
                _wrap(result.get("score_display", "—"), styles["cell"]),
                _wrap(result.get("band", "—"), styles["cell"]),
                _wrap(result.get("detail", "—"), styles["cell"]),
            ])
        story.append(_table(rows, [0.8 * inch, 1.55 * inch, 0.8 * inch, 0.95 * inch, 3.1 * inch], styles))
        story.append(
            Paragraph(
                "A clinical score is <b>derived</b> from a published rule applied to the "
                "inputs of the patient. It is not a measurement and it is not a treatment "
                "decision. The inputs and the citation of every score are in the CSV.",
                styles["small"],
            )
        )

    # -- measurements -----------------------------------------------------
    if observations:
        story.append(Paragraph("Measurements", styles["h2"]))
        rows = [[
            _wrap("Date", styles["cell_bold"]),
            _wrap("Measurement", styles["cell_bold"]),
            _wrap("Value", styles["cell_bold"]),
            _wrap("Source", styles["cell_bold"]),
            _wrap("Note", styles["cell_bold"]),
        ]]
        for observation in observations[-500:]:
            rows.append([
                _wrap(_date(observation.get("observed_at")), styles["cell"]),
                _wrap(observation.get("display") or observation.get("code"), styles["cell"]),
                _wrap(_value(observation.get("value"), observation.get("unit")), styles["cell"]),
                _wrap("measured" if observation.get("measured") else "model estimate", styles["cell"]),
                _wrap(observation.get("interpretation") or "", styles["cell"]),
            ])
        story.append(_table(rows, [0.85 * inch, 1.8 * inch, 0.95 * inch, 1.0 * inch, 2.6 * inch], styles))
        if len(observations) > 500:
            story.append(
                Paragraph(
                    f"The table shows the most recent 500 of {len(observations)} "
                    "measurements; the CSV carries every row.",
                    styles["small"],
                )
            )

    # -- examinations -----------------------------------------------------
    if studies:
        story.append(Paragraph("Examinations", styles["h2"]))
        rows = [[
            _wrap("Date", styles["cell_bold"]),
            _wrap("Modality", styles["cell_bold"]),
            _wrap("Finding", styles["cell_bold"]),
            _wrap("Source file", styles["cell_bold"]),
        ]]
        for study in studies:
            rows.append([
                _wrap(_date(study.get("performed_at")), styles["cell"]),
                _wrap(str(study.get("modality") or "").replace("_", " "), styles["cell"]),
                _finding(study, styles),
                _wrap(study.get("source") or "—", styles["cell"]),
            ])
        story.append(_table(rows, [0.75 * inch, 1.15 * inch, 3.3 * inch, 2.0 * inch], styles))
        story.append(
            Paragraph(
                "The finding of an examination carries the sentence that says where it "
                "came from: a model that was trained on synthetic data does not read a "
                "film, and a model that was trained on children says so.",
                styles["small"],
            )
        )

    # -- visit notes --------------------------------------------------------
    # The notes the clinician wrote. They come before the care plan: a
    # note says what happened at the visit, and the plan says what is
    # going to happen next.
    if visit_notes:
        story.append(Paragraph("Visit notes", styles["h2"]))
        for note in visit_notes:
            block = [
                Paragraph(
                    f"<b>{escape(_text(note.get('title') or 'Visit note'))}</b> · "
                    f"{escape(_date(note.get('signed_at') or note.get('updated_at')))}"
                    + (f" · written by {escape(str(note.get('author')))}" if note.get("author") else ""),
                    styles["body"],
                ),
                Spacer(1, 3),
            ]
            # The text of the note, as it was written: one paragraph per
            # line the clinician typed, so the structure of the note
            # survives the printing.
            for line in str(note.get("body") or "").split("\n"):
                text = line.strip()
                if text:
                    block.append(Paragraph(escape(text), styles["body"]))
                    block.append(Spacer(1, 3))
            block.append(Spacer(1, 4))
            story.append(KeepTogether(block))

    # -- care plan --------------------------------------------------------
    if care_plans:
        story.append(Paragraph("Care plan", styles["h2"]))
        for plan in care_plans:
            block = [
                Paragraph(
                    f"<b>{escape(_text(plan.get('title') or 'Care plan'))}</b> · "
                    f"status {escape(_text(plan.get('status')))} · "
                    f"updated {escape(_date(plan.get('updated_at') or plan.get('created_at')))}"
                    + (f" · written by {escape(str(plan.get('author')))}" if plan.get("author") else ""),
                    styles["body"],
                ),
                Spacer(1, 3),
                Paragraph(escape(_text(plan.get("intent"))), styles["body"]),
                Spacer(1, 4),
            ]
            story.append(KeepTogether(block))

    # -- provenance -------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("How this report was made", styles["h2"]))
    story.append(
        Paragraph(
            "Every value in this report came from one of three places, and the report "
            "never blurs them:",
            styles["body"],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Measured</b> — the value came from a device (a spirometer, a CT "
            "scanner, an audio recording) or from the clinician.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Model estimate</b> — the value came from a model, and every model "
            "says where it was trained. The CT, the sleep and the inhaler models "
            "were trained on public cohorts of measured patients; the chest X-ray "
            "models and the spirometry pattern head were trained on <b>synthetic</b> "
            "data generated in-house, so their findings are not readings of a "
            "patient; the breath classifier was trained on a corpus of "
            "<b>paediatric</b> recordings, so its performance on adults is unknown; "
            "and the multimodal fusion head was never trained, so it reports no "
            "finding. The model card of every model carries the number.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Derived</b> — a clinical score computed from a published rule applied "
            "to the inputs above. The citation is in the score and in the CSV.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Stethos is a research tool. It is not a medical device, it does not "
            "diagnose, and it does not decide treatment. Confirm every finding, every "
            "measurement and every score with a clinician.",
            styles["small"],
        )
    )
    return story


def export_patient_pdf(
    patient: Dict[str, Any],
    studies: Iterable[Dict[str, Any]],
    observations: Iterable[Dict[str, Any]],
    care_plans: Iterable[Dict[str, Any]],
    clinical_scores: Iterable[Dict[str, Any]],
    output_path: str,
    visit_notes: Optional[Iterable[Dict[str, Any]]] = None,
) -> str:
    """Write the longitudinal PDF of one patient and return its path."""
    output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    styles = _styles()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title=f"Stethos record — {patient.get('patient_id', 'patient')}",
        author="Stethos",
        subject="Longitudinal patient record summary",
    )
    story = _pdf_story(
        patient,
        list(studies),
        list(observations),
        list(care_plans),
        list(clinical_scores),
        styles,
        list(visit_notes or []),
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output


# ---------------------------------------------------------------------------
# the visit note
# ---------------------------------------------------------------------------


def _visit_note_story(
    patient: Dict[str, Any],
    note: Dict[str, Any],
    observations: List[Dict[str, Any]],
    clinical_scores: List[Dict[str, Any]],
    styles,
) -> list:
    """The printable visit note of one patient.

    The note is the clinician's own text, and it comes **first** and
    stands on its own: the measurements of the record are the context
    the note was written in, and they are a separate block underneath.
    A reader must never mistake a measured value for something the
    clinician wrote, and a note must never be lost inside a table of
    numbers.
    """
    story: list = []

    story.append(Paragraph("Visit Note", styles["title"]))
    story.append(
        Paragraph(
            f"Patient {escape(_text(patient.get('patient_id')))}"
            + (
                f" · {_date(note.get('signed_at') or note.get('updated_at'))}"
                if (note.get("signed_at") or note.get("updated_at"))
                else ""
            ),
            styles["subtitle"],
        )
    )

    # -- the note itself ----------------------------------------------------
    if note.get("title"):
        story.append(Paragraph(escape(str(note["title"])), styles["h2"]))

    meta: List[str] = []
    if note.get("author"):
        meta.append(f"written by {note['author']}")
    if note.get("signed_at"):
        meta.append(f"signed {note['signed_at']}")
    elif note.get("updated_at"):
        meta.append(f"last written {note['updated_at']}")
    if meta:
        story.append(Paragraph(escape(" · ".join(meta)), styles["small"]))
        story.append(Spacer(1, 6))

    # The text of the note, as it was written. The paragraphs of the
    # text are kept apart, because a note that is one long line is hard
    # to read on paper.
    for paragraph in str(note.get("body") or "").split("\n"):
        text = paragraph.strip()
        if text:
            story.append(Paragraph(escape(text), styles["body"]))
            story.append(Spacer(1, 5))

    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "This note was written by the clinician. Stethos stored it and printed "
            "it; it did not draft, complete or paraphrase it.",
            styles["small"],
        )
    )

    # -- the context --------------------------------------------------------
    if observations:
        story.append(Paragraph("Measurements of the record", styles["h2"]))
        story.append(
            Paragraph(
                "The values below are the context the note was written in. They are "
                "marked as measured or as the estimate of a model; a clinical score "
                "is derived from a published rule and is listed separately.",
                styles["small"],
            )
        )
        story.append(Spacer(1, 4))
        rows = [[
            _wrap("Date", styles["cell_bold"]),
            _wrap("Measurement", styles["cell_bold"]),
            _wrap("Value", styles["cell_bold"]),
            _wrap("Source", styles["cell_bold"]),
        ]]
        for observation in observations[-200:]:
            rows.append([
                _wrap(_date(observation.get("observed_at")), styles["cell"]),
                _wrap(observation.get("display") or observation.get("code"), styles["cell"]),
                _wrap(_value(observation.get("value"), observation.get("unit")), styles["cell"]),
                _wrap("measured" if observation.get("measured") else "model estimate", styles["cell"]),
            ])
        story.append(
            _table(rows, [0.95 * inch, 2.6 * inch, 1.4 * inch, 1.4 * inch], styles)
        )
        if len(observations) > 200:
            story.append(
                Paragraph(
                    f"The table shows the most recent 200 of {len(observations)} "
                    "measurements of the record.",
                    styles["small"],
                )
            )

    if clinical_scores:
        story.append(Paragraph("Clinical scores of the record", styles["h2"]))
        rows = [[
            _wrap("Date", styles["cell_bold"]),
            _wrap("Score", styles["cell_bold"]),
            _wrap("Result", styles["cell_bold"]),
            _wrap("Interpretation", styles["cell_bold"]),
        ]]
        for record in clinical_scores:
            result = record.get("result") or {}
            rows.append([
                _wrap(_date(record.get("computed_at")), styles["cell"]),
                _wrap(record.get("name") or record.get("score_id"), styles["cell"]),
                _wrap(result.get("score_display", "—"), styles["cell"]),
                _wrap(result.get("band") or "—", styles["cell"]),
            ])
        story.append(
            _table(rows, [0.95 * inch, 1.7 * inch, 1.1 * inch, 2.6 * inch], styles)
        )
        story.append(
            Paragraph(
                "A clinical score is derived from a published rule applied to the "
                "inputs of the patient. It is not a measurement and it is not a "
                "treatment decision.",
                styles["small"],
            )
        )

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "Stethos is a research tool. It is not a medical device, it does not "
            "diagnose, and it does not decide treatment.",
            styles["small"],
        )
    )
    return story


def export_visit_note_pdf(
    patient: Dict[str, Any],
    note: Dict[str, Any],
    observations: Iterable[Dict[str, Any]],
    clinical_scores: Iterable[Dict[str, Any]],
    output_path: str,
) -> str:
    """Write the printable visit note of one patient and return its path."""
    output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    styles = _styles()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.75 * inch,
        title=f"Stethos visit note — {patient.get('patient_id', 'patient')}",
        author="Stethos",
        subject="Visit note written by the clinician",
    )
    story = _visit_note_story(
        patient,
        note,
        list(observations),
        list(clinical_scores),
        styles,
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output


# ---------------------------------------------------------------------------
# the ZIP
# ---------------------------------------------------------------------------


def _safe_name(value: Any) -> str:
    text = "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "-"
        for character in str(value or "study")
    )
    return text.strip("-") or "study"


def export_patient_zip(
    patient: Dict[str, Any],
    studies: Iterable[Dict[str, Any]],
    observations: Iterable[Dict[str, Any]],
    care_plans: Iterable[Dict[str, Any]],
    clinical_scores: Iterable[Dict[str, Any]],
    output_path: str,
    visit_notes: Optional[Iterable[Dict[str, Any]]] = None,
) -> str:
    """Write one ZIP with the record, the CSVs, the PDFs and the FHIR bundle."""
    from plugins.export import export_report
    from plugins.fhir_export import export_fhir_from_stethos

    patient_id = str(patient.get("patient_id") or "")
    studies = list(studies)
    observations = list(observations)
    care_plans = list(care_plans)
    clinical_scores = list(clinical_scores)
    visit_notes = list(visit_notes or [])

    output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="stethos-export-") as directory:
        summary_path = os.path.join(directory, "record-summary.pdf")
        export_patient_pdf(
            patient, studies, observations, care_plans, clinical_scores,
            summary_path, visit_notes,
        )

        # The printable note of the most recent visit, when there is one.
        visit_note_path: Optional[str] = None
        if visit_notes:
            visit_note_path = os.path.join(directory, "visit-note.pdf")
            export_visit_note_pdf(
                patient,
                visit_notes[0],
                observations,
                clinical_scores,
                visit_note_path,
            )

        # One session report per examination, from the result that was
        # stored with it. A study without a result produces no report.
        session_reports: List[tuple] = []
        for index, study in enumerate(studies):
            result = study.get("result")
            if not isinstance(result, dict) or not result:
                continue
            path = os.path.join(
                directory,
                f"study-{index:03d}-{_safe_name(study.get('modality'))}.pdf",
            )
            try:
                export_report(
                    "pdf",
                    {
                        "patient_context": patient,
                        "results": {
                            str(study.get("modality") or "study"): {
                                "success": True,
                                "results": result,
                            }
                        },
                    },
                    path,
                )
            except Exception:
                # A single unrenderable study must not lose the whole
                # export: the summary and the CSVs are still the record.
                continue
            session_reports.append(
                (
                    path,
                    f"studies/{_safe_name(study.get('performed_at'))}-{_safe_name(study.get('modality'))}.pdf",
                )
            )

        # The FHIR bundle carries the latest result of each modality.
        latest: Dict[str, Any] = {}
        for study in studies:
            modality = str(study.get("modality") or "")
            result = study.get("result")
            if modality and isinstance(result, dict) and result:
                latest[modality] = {"success": True, "results": result}
        bundle = export_fhir_from_stethos(
            patient_id,
            latest,
            None,
            patient,
            None,
            care_plan=(care_plans[0] if care_plans else None),
            clinical_scores=clinical_scores,
        )

        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(summary_path, "record-summary.pdf")
            archive.writestr(
                "observations.csv", "\ufeff" + observations_csv(observations)
            )
            archive.writestr(
                "clinical-scores.csv", "\ufeff" + clinical_scores_csv(clinical_scores)
            )
            archive.writestr(
                "patient.json",
                json.dumps(
                    {
                        "patient": patient,
                        "studies": studies,
                        "observations": observations,
                        "care_plans": care_plans,
                        "clinical_scores": clinical_scores,
                        "visit_notes": visit_notes,
                        "exported_at": _now(),
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
            )
            archive.writestr(
                "fhir-bundle.json",
                json.dumps(bundle.get("bundle") or {}, indent=2, ensure_ascii=False),
            )
            for path, name in session_reports:
                archive.write(path, name)
            if visit_note_path:
                archive.write(visit_note_path, "visit-note.pdf")
            archive.writestr(
                "README.txt",
                "\n".join(
                    [
                        f"Stethos export — patient {patient_id}",
                        f"Generated {_now()}",
                        "",
                        "record-summary.pdf   the longitudinal record of the patient",
                        "observations.csv     every measurement, marked measured or estimate",
                        "clinical-scores.csv  every derived score, with inputs and citation",
                        "patient.json         the record exactly as the store holds it",
                        "fhir-bundle.json     FHIR R4 bundle of the latest examination per modality",
                        "studies/             one session report per examination",
                        "visit-note.pdf       the printable note of the last visit, as the clinician wrote it",
                        "",
                        "Stethos is a research tool, not a medical device.",
                        "Confirm every finding with a clinician.",
                    ]
                ),
            )
    return output
