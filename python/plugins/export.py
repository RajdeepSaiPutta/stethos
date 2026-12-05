"""
Report export utilities for Stethos.
Supports PDF, DICOM-SR, FHIR, and JSON formats.
"""
from typing import Dict, Any, Optional
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape
import json
import logging

logger = logging.getLogger(__name__)

#: The heading of every modality in the PDF report.
_MODALITY_TITLES = {
    "breath": "Breath Sound Analysis",
    "cxr": "Chest X-ray Analysis",
    "spirometry": "Spirometry Analysis",
    "fusion": "Multimodal Fusion",
    "ct_emphysema": "CT Emphysema Analysis",
    "ct_quant": "CT Quantification",
    "sleep_staging": "Sleep Staging",
    "adherence": "Inhaler Adherence",
    "prognostication": "Survival Prognosis",
    "classical_cv": "CT Measurements (rule-based)",
}

#: The order the modalities appear in the report.
_MODALITY_ORDER = list(_MODALITY_TITLES)

#: The unit of every pulmonary function parameter, the way the ATS/ERS
#: standard reports it.  The values of the spirometer are meaningless
#: without their unit: "2.90" is 2.90 litres of FVC and 2.90 litres per
#: second of PEF, and the ratio is a fraction that the report shows as
#: a percentage.
_PFT_UNITS = {
    "FVC": "L",
    "FEV1": "L",
    "FEV1_FVC": "%",
    "FEF25_75": "L/s",
    "PEF": "L/s",
    "FIVC": "L",
    "FIF50": "L/s",
    "MVV": "L/s",
    "TLC": "L",
    "RV": "L",
    "DLCO": "mmol/min/kPa",
}


def _collect_results(data: Dict[str, Any]) -> Dict[str, Any]:
    """Every result of the session, in the order the report shows them.

    The app sends the whole session under ``results`` and the three legacy
    modalities at the top level. Both are read, so the report contains
    every modality that actually ran - not only the first three.
    """
    collected: Dict[str, Any] = {}

    # The app sends the session under "results", the batch CLI under
    # "modality_results". Both are read.
    for key in ("results", "modality_results"):
        session = data.get(key)
        if isinstance(session, dict):
            collected.update(session)

    # The legacy top-level keys are the fallback for an older caller.
    for modality in ("breath", "cxr", "spirometry", "fusion"):
        if modality in data and isinstance(data[modality], dict):
            collected.setdefault(modality, data[modality])

    ordered = {
        modality: collected[modality]
        for modality in _MODALITY_ORDER
        if modality in collected
    }
    # Anything the app added that this build does not know about still
    # belongs in the report.
    for modality, result in collected.items():
        ordered.setdefault(modality, result)
    return ordered


def export_report(format: str, data: Dict[str, Any], output_path: str) -> str:
    """
    Export report in specified format.

    Args:
        format: "pdf", "dicom-sr", "fhir", "json"
        data: Report data (patient context, modality results, fusion)
        output_path: Output file path

    Returns:
        Path to exported file
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        # The JSON export carries the fingerprint of the build: the
        # version of the rules, the hash of the rule of every
        # instrument and the hash of the weights.  A JSON file that
        # says what produced it can be checked later; one that does
        # not can only be believed.
        payload = dict(data)
        try:
            from clinical.provenance import fingerprint

            payload.setdefault("build", fingerprint())
        except Exception as exc:  # noqa: BLE001 - the export still happens
            logger.warning("the fingerprint of the build could not be read: %s", exc)
        with open(output, 'w') as f:
            json.dump(payload, f, indent=2)
        return str(output)

    elif format == "fhir":
        # FHIR export is handled by dedicated endpoint
        from plugins.fhir_export import export_fhir_from_stethos
        patient_id = data.get("patient_context", {}).get("patient_id", "unknown")
        # Every modality of the session, not only the first three: the
        # bundle has to carry the clinical results as well.
        modality_results = {
            modality: result
            for modality, result in _collect_results(data).items()
            if isinstance(result, dict) and result.get("success")
        }
        fusion_result = data.get("fusion") or modality_results.get("fusion")
        patient_context = data.get("patient_context", {})
        # The care plan of the clinician, when there is one. The app
        # never writes a plan itself, and the bundle carries no CarePlan
        # when nobody wrote one.
        care_plan = data.get("care_plan")
        # The clinical scores the app computed. They are derived from
        # published rules, and the bundle marks them as such.
        clinical_scores = data.get("clinical_scores") or []
        result = export_fhir_from_stethos(
            patient_id,
            modality_results,
            fusion_result,
            patient_context,
            str(output),
            care_plan=care_plan,
            clinical_scores=clinical_scores,
        )
        return str(output)

    elif format == "pdf":
        # Generate PDF using reportlab or weasyprint
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
            from reportlab.lib.units import inch

            doc = SimpleDocTemplate(str(output), pagesize=letter)
            styles = getSampleStyleSheet()
            story = []

            # Title
            title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=24, spaceAfter=30)
            story.append(Paragraph("Stethos Respiratory Analysis Report", title_style))
            story.append(Spacer(1, 12))

            # Patient info
            patient = data.get("patient_context", {})
            story.append(Paragraph("Patient Information", styles['Heading2']))
            patient_data = [
                ["Patient ID", str(patient.get("patient_id") or "not recorded")],
                ["Age", str(patient.get("age") or "not recorded")],
                ["Sex", str(patient.get("sex") or "not recorded")],
                ["Height (cm)", str(patient.get("height_cm") or "not recorded")],
                ["Weight (kg)", str(patient.get("weight_kg") or "not recorded")],
                ["BMI", str(patient.get("bmi") or "not recorded")]
            ]
            table = Table(patient_data, colWidths=[2*inch, 4*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)
            story.append(Spacer(1, 24))

            # The disclaimer has to be on the report itself, not only in the
            # app: a PDF that leaves the room is a document that can be
            # read out of context.
            story.append(Paragraph(
                "<b>Research and teaching tool — not a medical device.</b> The "
                "measurements below are produced by the models and rules listed "
                "in MODEL_CARDS.md and have to be reviewed against the original "
                "images by a qualified reader.",
                styles['Normal'],
            ))
            story.append(Spacer(1, 24))

            # The clinical scores, with the provenance of every one of
            # them.  A score that informs care has to say which rule
            # produced it and which version of that rule, and the
            # clinician has to be able to check the arithmetic.
            _add_clinical_scores_to_pdf(story, data.get("clinical_scores") or [], styles)
            if data.get("clinical_scores"):
                story.append(Spacer(1, 24))

            # Modality results. The app sends the whole session under
            # "results"; the three legacy modalities are also sent at the
            # top level, which is kept as a fallback.
            for modality, result in _collect_results(data).items():
                if not isinstance(result, dict) or not result.get("success"):
                    continue
                story.append(
                    Paragraph(f"{_MODALITY_TITLES.get(modality, modality)}", styles['Heading2'])
                )
                _add_modality_to_pdf(story, modality, result, styles)
                story.append(PageBreak())

            # A report with no result at all says so, instead of ending
            # after the patient block.
            if not any(
                isinstance(result, dict) and result.get("success")
                for result in _collect_results(data).values()
            ):
                story.append(Paragraph("No analysis was completed for this session.", styles['Normal']))

            doc.build(story)
            return str(output)

        except ImportError:
            logger.warning("reportlab not available, falling back to JSON")
            with open(output, 'w') as f:
                json.dump(data, f, indent=2)
            return str(output)

    elif format == "dicom-sr":
        # A real Comprehensive SR. The old implementation wrote a JSON
        # file with a .dcm extension, which every viewer would reject.
        from plugins.dicom_sr import build_dicom_sr

        build_dicom_sr(data, str(output))
        return str(output)

    else:
        raise ValueError(f"Unsupported format: {format}")


def _add_clinical_scores_to_pdf(story, scores: list, styles) -> None:
    """Print the clinical scores and what produced each of them.

    Every score carries the rule that computed it, the hash of that
    rule, the citation and the values the rule read.  The clinician can
    check the arithmetic from the report itself, and the record says
    afterwards which version of the rule produced the number.
    """
    if not scores:
        return

    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    story.append(Paragraph("Clinical scores", styles['Heading2']))
    story.append(
        Paragraph(
            "Each score below is the output of a published rule. The rule, its "
            "version and the values it read are printed with it, so that the "
            "arithmetic can be checked from this document.",
            styles['Normal'],
        )
    )
    story.append(Spacer(1, 8))

    rows = [["Score", "Result", "Band", "Rule and version", "Source"]]
    for score in scores:
        if not isinstance(score, dict):
            continue
        result = score.get("result") or {}
        provenance = score.get("provenance") or {}
        rule_hash = str(provenance.get("rule_hash") or "")[:19]
        rule = f"{score.get('score_id') or score.get('name') or ''}"
        if rule_hash:
            rule = f"{rule} ({rule_hash})"
        rows.append([
            str(score.get("name") or score.get("score_id") or ""),
            _fmt(result.get("score")),
            str(result.get("band") or ""),
            rule,
            str(provenance.get("citation") or result.get("citation") or ""),
        ])

    if len(rows) == 1:
        story.append(Paragraph("No clinical score was computed for this session.", styles['Normal']))
        return

    table = Table(rows, colWidths=[1.3 * inch, 0.7 * inch, 1.0 * inch, 1.4 * inch, 2.6 * inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.25, colors.grey),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(table)

    # The inputs of every score, in full.  They are what the rule read,
    # and a reader who wants to check the arithmetic needs them.
    for score in scores:
        if not isinstance(score, dict):
            continue
        result = score.get("result") or {}
        provenance = score.get("provenance") or {}
        inputs = provenance.get("inputs_read") or score.get("inputs") or {}
        if not inputs:
            continue
        detail = ", ".join(
            f"{key} = {value}" for key, value in sorted(inputs.items())
        )
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                f"<b>{score.get('name') or score.get('score_id')}</b> inputs: {detail}",
                styles['Normal'],
            )
        )
        notes = result.get("notes") or []
        for note in notes:
            story.append(Paragraph(f"&bull; {note}", styles['Normal']))


def _add_modality_to_pdf(story, modality: str, result: Dict[str, Any], styles):
    """Add modality results to PDF story."""
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    r = result.get("results", {})

    if modality == "breath":
        pred = r.get("prediction")
        if not isinstance(pred, str) or not pred.strip():
            pred = "not predicted"
        probs = r.get("probabilities", {})
        interp = r.get("interpretation", "")

        story.append(Paragraph(f"Prediction: <b>{pred.capitalize()}</b>", styles['Normal']))
        # The probability that was not computed is absent, not 0 %: a
        # probability of zero is a statement about the model.  It is the
        # model's own number, not a clinical confidence.
        confidence = probs.get(pred)
        if confidence is None:
            story.append(Paragraph("Probability: not computed", styles['Normal']))
        else:
            story.append(
                Paragraph(
                    f"Probability: {confidence:.1%} (the model's own, not a clinical confidence)",
                    styles['Normal'],
                )
            )
        story.append(Spacer(1, 6))

        prob_data = [["Class", "Probability"]]
        for cls, prob in probs.items():
            prob_data.append([cls.capitalize(), f"{prob:.1%}"])
        table = Table(prob_data, colWidths=[2*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(table)
        story.append(Spacer(1, 12))

        if interp:
            story.append(Paragraph(f"Interpretation: {interp}", styles['Normal']))

    elif modality == "cxr":
        findings = r.get("positive_findings")
        # A count of findings that was not made is not a count of zero:
        # "0 findings" says the film is normal.
        if not isinstance(findings, list):
            story.append(Paragraph("Positive Findings: not measured", styles['Normal']))
            findings = []
        else:
            story.append(Paragraph(f"Positive Findings: {len(findings)}", styles['Normal']))
        for f in findings:
            story.append(Paragraph(f"• {f}", styles['Normal']))

        meas = r.get("measurements", {})
        if meas:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Measurements", styles['Heading3']))
            meas_data = [["Parameter", "Value"]]
            for k, v in meas.items():
                meas_data.append([k.replace('_', ' ').title(), str(v)])
            table = Table(meas_data, colWidths=[2*inch, 2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)

    elif modality == "spirometry":
        pattern = r.get("pattern") or "not predicted"
        gold = r.get("gold_stage")
        story.append(Paragraph(f"Pattern: <b>{pattern}</b>", styles['Normal']))
        # The stage is the measured FEV1 against the reference value of
        # the GLI-2012 equations.  Without the reference values there is
        # no stage, and the report says so instead of printing "N/A".
        story.append(
            Paragraph(
                f"GOLD Stage: {gold}" if gold else "GOLD Stage: not available",
                styles['Normal'],
            )
        )
        # The ratio is the **measured** one.  When the record holds no
        # ratio the report says so: the estimate of the model is in the
        # table below, under the name of an estimate.
        ratio = r.get("fev1_fvc_ratio")
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            ratio_text = f"{ratio * 100:.1f} %"
        else:
            ratio_text = "not measured"
        story.append(Paragraph(f"Measured FEV1/FVC: {ratio_text}", styles['Normal']))

        # The values the spirometer measured.  They come first and they
        # are the measurement; the ones of the model are an estimate and
        # are labelled as such, so a reader cannot mistake one for the
        # other.
        measured = r.get("measured_values") or {}
        if measured:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Measured at the spirometer", styles['Heading3']))
            mv_data = [["Parameter", "Value"]]
            for k, v in measured.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    mv_data.append([
                        _xml_escape(str(k).replace("_", " ")),
                        _pft_text(k, float(v)),
                    ])
            if len(mv_data) > 1:
                table = Table(mv_data, colWidths=[2*inch, 2*inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(table)

        # The reference values of the GLI-2012 equations.  They are what
        # says whether a measurement is normal for the person it was
        # made in, and they are a different thing from the estimate of
        # the model.  When the record does not hold the age, the sex
        # and the height of the patient, there are none, and the report
        # says so instead of printing a zero.
        reference = r.get("reference_values") or {}
        if reference.get("available"):
            story.append(Spacer(1, 6))
            story.append(
                Paragraph(
                    f"Reference values ({reference.get('equations', 'GLI-2012')})",
                    styles['Heading3'],
                )
            )
            ref_data = [
                ["Parameter", "Measured", "Predicted", "% pred.", "z", "Normal range"]
            ]
            for name, entry in (reference.get("values") or {}).items():
                if not isinstance(entry, dict):
                    continue
                unit = entry.get("unit") or ""
                measured = entry.get("measured")
                predicted = entry.get("predicted")
                lower = entry.get("lower_limit_of_normal")
                upper = entry.get("upper_limit_of_normal")
                percent = entry.get("percent_predicted")
                z = entry.get("z_score")

                def _number(value, digits=2):
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        return "not measured"
                    return f"{value:.{digits}f}"

                # The unit only goes on a number: "not measured L" is
                # nonsense, and "N/A L" reads like a measurement of
                # nothing.
                def _with_unit(text: str, unit: str) -> str:
                    if not unit or text == "not measured":
                        return text
                    return f"{text} {unit}"

                # The ratio is a fraction in the answer and a percentage
                # in the report, which is how the standard reports it.
                ratio = unit == "ratio"
                if ratio:
                    measured_text = _with_unit(
                        _number(
                            measured * 100 if isinstance(measured, (int, float)) else measured,
                            1,
                        ),
                        "%",
                    )
                    predicted_text = _with_unit(
                        _number(
                            predicted * 100 if isinstance(predicted, (int, float)) else predicted,
                            1,
                        ),
                        "%",
                    )
                    lower_text = _with_unit(
                        _number(
                            lower * 100 if isinstance(lower, (int, float)) else lower, 1
                        ),
                        "%",
                    )
                    upper_text = _with_unit(
                        _number(
                            upper * 100 if isinstance(upper, (int, float)) else upper, 1
                        ),
                        "%",
                    )
                    suffix = ""
                else:
                    measured_text = _with_unit(_number(measured), unit)
                    predicted_text = _with_unit(_number(predicted), unit)
                    lower_text = _with_unit(_number(lower), unit)
                    upper_text = _with_unit(_number(upper), unit)
                    suffix = ""

                ref_data.append(
                    [
                        _xml_escape(str(name).replace("_", "/") if name == "FEV1_FVC" else str(name)),
                        measured_text + suffix,
                        predicted_text + suffix,
                        f"{percent:.1f} %" if isinstance(percent, (int, float)) else "not measured",
                        _number(z),
                        f"{lower_text} – {upper_text}" + suffix,
                    ]
                )
            if len(ref_data) > 1:
                table = Table(
                    ref_data,
                    colWidths=[1.1*inch, 0.9*inch, 0.9*inch, 0.8*inch, 0.6*inch, 1.5*inch],
                    repeatRows=1,
                )
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('FONTSIZE', (0, 0), (-1, -1), 8),
                ]))
                story.append(table)
                citation = reference.get("citation")
                if citation:
                    story.append(Spacer(1, 4))
                    story.append(
                        Paragraph(f"<i>{_xml_escape(str(citation))}</i>", styles['Normal'])
                    )
        elif reference.get("reason"):
            story.append(Spacer(1, 6))
            story.append(
                Paragraph(
                    f"No reference values: {_xml_escape(str(reference['reason']))}.",
                    styles['Normal'],
                )
            )

        pred_vals = r.get("predicted_values", {})
        if pred_vals:
            story.append(Spacer(1, 6))
            story.append(
                Paragraph("The model's estimate (not measured)", styles['Heading3'])
            )
            pv_data = [["Parameter", "Estimate"]]
            for k, v in pred_vals.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    pv_data.append([
                        _xml_escape(str(k).replace("_", " ")),
                        _pft_text(k, float(v)),
                    ])
            table = Table(pv_data, colWidths=[2*inch, 2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)

    elif modality == "fusion":
        fused = result.get("results", {}).get("fused_results", {})
        risk = fused.get("risk_level")
        if risk:
            story.append(Paragraph(f"Risk Level: <b>{risk}</b>", styles['Normal']))
        else:
            # The shipped fusion head was never trained, so it produced no
            # risk assessment. The report says so instead of printing one.
            story.append(Paragraph(
                "Multimodal fusion: <b>no finding</b> - the fusion head was "
                "never trained, so it produced no risk assessment.",
                styles['Normal'],
            ))

        contributions = result.get("results", {}).get("modality_contributions", {})
        if contributions:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Modality Contributions", styles['Heading3']))
            contrib_data = [["Modality", "Contribution"]]
            for k, v in contributions.items():
                contrib_data.append([k.capitalize(), f"{v:.1%}"])
            table = Table(contrib_data, colWidths=[2*inch, 2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)

        explanation = result.get("results", {}).get("explanation", "")
        if explanation:
            story.append(Spacer(1, 12))
            story.append(Paragraph(f"Explanation: {explanation}", styles['Normal']))

    elif modality == "ct_emphysema":
        story.append(Paragraph(f"Pattern: <b>{r.get('pattern') or 'not measured'}</b>", styles['Normal']))
        story.append(Paragraph(f"Severity: {r.get('severity_label') or 'not measured'}", styles['Normal']))
        confidence = r.get("confidence")
        if isinstance(confidence, (int, float)):
            story.append(
                Paragraph(
                    f"Probability: {confidence:.1%} (the model's own, not a clinical confidence)",
                    styles['Normal'],
                )
            )
        probabilities = r.get("probabilities") or {}
        if probabilities:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Pattern probabilities", styles['Heading3']))
            story.append(_pdf_table(
                [["Pattern", "Probability"]]
                + [[str(k), f"{v:.1%}"] for k, v in probabilities.items()],
                styles,
            ))

    elif modality == "ct_quant":
        rows = [
            ["Lung volume", _fmt(r.get("lung_volume_ml"), "ml", 0)],
            ["LAV% (< -950 HU)", _fmt(r.get("lav_percent"), "%", 1)],
            ["Ground glass% (-700..-250 HU)", _fmt(r.get("gg_percent"), "%", 1)],
            ["Solid% (>= -250 HU)", _fmt(r.get("solid_percent"), "%", 1)],
            ["Mean lung attenuation", _fmt(r.get("mean_hu"), "HU", 0)],
        ]
        story.append(_pdf_table([["Index", "Value"]] + rows, styles))
        severity = r.get("severity") or {}
        if severity:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Severity", styles['Heading3']))
            story.append(_pdf_table(
                [["Compartment", "Severity"]]
                + [[str(k), str(v)] for k, v in severity.items()],
                styles,
            ))

    elif modality == "sleep_staging":
        summary = r.get("summary") or {}
        stage = r.get("stage_label") or r.get("stage")
        story.append(
            Paragraph(
                f"Stage: <b>{stage}</b>" if stage else "Stage: not measured",
                styles['Normal'],
            )
        )
        if summary:
            story.append(_pdf_table(
                [["Measure", "Value"],
                 ["Total sleep time", _fmt(summary.get("total_sleep_time_minutes"), "min", 0)],
                 ["Sleep efficiency", _fmt(summary.get("sleep_efficiency_percent"), "%", 1)]],
                styles,
            ))
        stage_percent = summary.get("stage_percent") or {}
        if stage_percent:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Stage distribution", styles['Heading3']))
            story.append(_pdf_table(
                [["Stage", "Percent"]]
                + [[str(k), _fmt(v, "%", 1)] for k, v in stage_percent.items()],
                styles,
            ))

    elif modality == "adherence":
        # The session in the sentence the sidecar wrote.  A machine token
        # ("dose_not_inhaled") in a report is a claim about the patient
        # that the recording does not carry: the model hears the sounds
        # of the session and nothing else.
        status = r.get("adherence_status")
        story.append(
            Paragraph(
                "Adherence session: <b>"
                + _xml_escape(str(status) if status else "not measured")
                + "</b>",
                styles['Normal'],
            )
        )
        rule = r.get("doses_taken_rule")
        if rule:
            story.append(Paragraph(str(rule), styles['Normal']))
        story.append(_pdf_table(
            [["Measure", "Value"],
             ["Actuations detected", _fmt(r.get("doses_detected"), "", 0)],
             ["Inhalations heard after an actuation", _fmt(r.get("doses_taken"), "", 0)],
             ["Mean peak flow", _fmt(r.get("mean_peak_flow_lpm"), "L/min", 1)],
             ["Technique score", _fmt(r.get("technique_score"), "", 3)]],
            styles,
        ))

    elif modality == "prognostication":
        if r.get("available") is False:
            # The model could not answer: the report says so and carries
            # no risk number. An empty table would leave the reader to
            # wonder whether the risk was measured and found to be zero.
            story.append(Paragraph("Risk: <b>not available</b>", styles['Normal']))
            reason = r.get("reason")
            if reason:
                story.append(Paragraph(str(reason), styles['Normal']))
        else:
            story.append(Paragraph(f"Risk band: <b>{r.get('risk_band') or 'not measured'}</b>", styles['Normal']))
            story.append(Paragraph(f"Risk score: {_fmt(r.get('risk_score'), '', 4)}", styles['Normal']))
            percentile = r.get("risk_percentile")
            if percentile is not None:
                story.append(
                    Paragraph(
                        f"Percentile in the training cohort: {_fmt(100.0 * float(percentile), '%', 1)}",
                        styles['Normal'],
                    )
                )
            survival = r.get("survival_probability") or {}
            if survival:
                story.append(Spacer(1, 6))
                story.append(Paragraph("Estimated survival", styles['Heading3']))
                story.append(_pdf_table(
                    [["Horizon", "Survival probability"]]
                    + [[str(k).replace("_", " "), _fmt(v, "%", 1)] for k, v in survival.items()],
                    styles,
                ))

    elif modality == "classical_cv":
        analysis = r.get("analysis") or "not measured"
        story.append(Paragraph(f"Measurement: <b>{analysis}</b>", styles['Normal']))
        if analysis == "nodule":
            # A count that was never measured is absent, not zero: "0
            # nodules" is a finding, and the rule did not make one.
            story.append(Paragraph(f"Nodules detected: {_fmt(r.get('nodule_count'), '', 0)}", styles['Normal']))
            nodules = r.get("nodules") or []
            if nodules:
                story.append(_pdf_table(
                    [["Diameter (mm)", "Mean HU", "Volume (ml)", "Classification"]]
                    + [
                        [
                            _fmt(n.get("diameter_mm"), "", 1),
                            _fmt(n.get("mean_hu"), "", 0),
                            _fmt(n.get("volume_ml"), "", 1),
                            str(n.get("classification") or "not classified"),
                        ]
                        for n in nodules
                    ],
                    styles,
                ))
        elif analysis == "airway":
            criterion = r.get("bronchiectasis_criterion_met")
            story.append(_pdf_table(
                [["Measure", "Value"],
                 ["Pi10", _fmt(r.get("pi10"), "mm", 2)],
                 ["Wall thickness", _fmt(r.get("wall_thickness_mm"), "mm", 2)],
                 ["Bronchiectasis criterion met",
                  "not measured" if criterion is None else str(criterion)]],
                styles,
            ))
        elif analysis == "embolism":
            overloaded = r.get("rv_overloaded")
            story.append(_pdf_table(
                [["Measure", "Value"],
                 ["RV/LV ratio", _fmt(r.get("rv_lv_ratio"), "", 3)],
                 ["Threshold", _fmt(r.get("threshold"), "", 2)],
                 ["Right ventricle overloaded",
                  "not measured" if overloaded is None else str(overloaded)]],
                styles,
            ))
        if r.get("reason"):
            story.append(Paragraph(str(r["reason"]), styles['Normal']))

    # The note of the modality travels with the document.
    #
    # Every modality writes one, and every one of them says what the
    # numbers are and what they are not: the chest X-ray models were
    # trained on synthetic radiographs, the breath classifier was trained
    # on children, the spirometry pattern comes from synthetic traces. A
    # report that carries a finding without its note states a reading of
    # the patient that nobody made.
    note = r.get("clinical_note") or r.get("note") or r.get("disclaimer")
    if note:
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"<i>{_xml_escape(str(note))}</i>", styles['Normal']))

    story.append(Spacer(1, 12))


def _fmt(value: Any, unit: str = "", digits: int = 2) -> str:
    """Format a number for the report, or an em dash when it is missing."""
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}{(' ' + unit) if unit else ''}"
    return f"{value}{(' ' + unit) if unit else ''}"


def _pft_text(name: str, value: float) -> str:
    """A pulmonary function value with its unit.

    The ratio FEV₁/FVC is measured as a fraction (0.67) and is reported
    as a percentage (67 %), which is how the ATS/ERS standard reports
    it.  Every other value keeps its unit: a number without a unit is
    not a measurement.
    """
    if name == "FEV1_FVC":
        return f"{value * 100:.1f} %"
    unit = _PFT_UNITS.get(name, "")
    return f"{value:.2f}" + (f" {unit}" if unit else "")


def _pdf_table(rows: list, styles):
    """A two-column table with the report's styling."""
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    table = Table(rows, colWidths=[3*inch, 3*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
    ]))
    return table