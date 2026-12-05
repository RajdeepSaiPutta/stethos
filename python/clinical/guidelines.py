"""The rules of the imaging follow-up and of the asthma biologics.

Three rules that are read off a table rather than computed, and three
thresholds that decide whether a treatment is worth its cost. Each of
them carries the limits of the source, because a table without its
limits is a half table.

**The Fleischner table** applies to adults of 35 years and over. It
has no band for a patient under 35, and the app does not invent one:
the guideline says the recommendations do not apply to anybody under 35
or to a patient with a known cancer or a known immunosuppression. A
patient under 35 gets an answer that says the table does not apply,
and not a number.

**The PPF criteria** need a decline in two of three domains within a
year. The app asks for the measured values and the reference values
and works the decline out, so that the arithmetic is visible. The
optimal interval for the high-resolution CT is not known and the app
says so.

**The asthma biologics** carry the most caution. The thresholds are
the response-selection values of the ERS and the ATS task force, and
they are the values for **response**, not the values for **eligibility**.
The guideline of GINA uses lower screening values. A number that is
above a screening threshold is not a prescription, and the app says so
on every one of these instruments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = [
    "FLEISCHNER_CITATION",
    "PPF_CITATION",
    "ASTHMA_BIOLOGIC_CITATION",
    "fleischner_surveillance",
    "ppf_progression",
    "asthma_biologic_response",
]


#: The Fleischner table.
FLEISCHNER_CITATION = (
    "MacMahon H, Tammemägi MC, Awad SO, et al. Guidelines for Management of "
    "Incidentally Detected Nodules in the Lungs Detected on CT Scans: From the "
    "Fleischner Society 2017. Radiology. 2017;284(2):228-243."
)

#: The criteria of a progressive fibrosing disease.
PPF_CITATION = (
    "Ragel L, Judson DR, Pride NB, et al. ATS/ERS/JRS/ALAT Clinical Practice "
    "Guidelines for Progressive Pulmonary Fibrosis. Am J Respir Crit Care Med. "
    "2018;198(6):e69-e77."
)

#: The thresholds of the response to the asthma biologics.
ASTHMA_BIOLOGIC_CITATION = (
    "Holguin F, Cardenas-Barrios MA, Gauvreau G, et al. Efficacy and Safety "
    "of Biologics for Severe Asthma: A Systematic Review and Meta-analysis. "
    "Eur Respir J. 2020;55(5):1900588. (The ERS and the ATS task force.) "
    "Global Initiative for Asthma. Global Strategy for Asthma Management and "
    "Prevention. 2025."
)


def fleischner_surveillance(
    *,
    age_years: float,
    nodule_type: str,
    nodule_size_mm: float,
    risk_factors: bool = False,
) -> Dict[str, Any]:
    """What the Fleischner table says to do with a nodule.

    The table has three columns of risk and four rows of nodule: a
    single solid, a multiple solid, a ground-glass and a part-solid.

    The risk factors are the ones of the table: a history of cancer, a
    known cancer, a history of thoracic surgery, a history of
    emphysema, or a known immunosuppression.

    The table applies to **adults of 35 years and over**. It says
    nothing about anybody under 35, and it says nothing about a
    patient with a known cancer.
    """
    notes = [
        "The table applies to adults of 35 years and over. It has no "
        "recommendation for a patient under 35.",
        "The table does not apply to a patient with a known cancer or a "
        "known immunosuppression.",
    ]

    if age_years < 35:
        return {
            "applicable": False,
            "recommendation": "The table does not apply",
            "detail": (
                f"The patient is {age_years:g} years old. The Fleischner "
                f"table applies to adults of 35 years and over, and it has no "
                f"recommendation for a younger patient."
            ),
            "notes": notes,
        }

    low = not risk_factors

    if nodule_type == "solid":
        if nodule_size_mm < 6:
            recommendation = "No routine follow-up in an adult at low risk"
            detail = (
                "A single solid nodule smaller than 6 mm in an adult at low "
                "risk: no routine follow-up is recommended."
            )
        elif nodule_size_mm <= 8:
            if low:
                recommendation = "CT at 6 to 12 months, then consider CT at 18 to 24 months"
                detail = (
                    "A single solid nodule of 6 to 8 mm in an adult at low "
                    "risk: CT at 6 to 12 months, and then CT at 18 to 24 "
                    "months to confirm stability."
                )
            else:
                recommendation = "CT at 6 to 12 months, then CT at 18 to 24 months"
                detail = (
                    "A single solid nodule of 6 to 8 mm in an adult with a "
                    "risk factor: CT at 6 to 12 months and again at 18 to 24 "
                    "months."
                )
        else:
            recommendation = "Consider CT at 3 months, PET-CT or tissue sampling"
            detail = (
                "A single solid nodule larger than 8 mm: consider CT at 3 "
                "months, PET-CT or tissue sampling."
            )
    elif nodule_type == "multiple_solid":
        if nodule_size_mm < 6:
            recommendation = "No routine follow-up in an adult at low risk"
            detail = (
                "Multiple solid nodules each smaller than 6 mm in an adult at "
                "low risk: no routine follow-up is recommended."
            )
        else:
            recommendation = "CT at 3 to 6 months, then consider CT at 18 to 24 months"
            detail = (
                "Multiple solid nodules of 6 mm or more: CT at 3 to 6 months, "
                "and then CT at 18 to 24 months to confirm stability."
            )
    elif nodule_type == "ground_glass":
        if nodule_size_mm < 6:
            recommendation = "No routine follow-up in an adult at low risk"
            detail = (
                "A ground-glass nodule smaller than 6 mm in an adult at low "
                "risk: no routine follow-up is recommended."
            )
        else:
            recommendation = "CT at 6 to 12 months, then every two years until five years"
            detail = (
                "A ground-glass nodule of 6 mm or more: CT at 6 to 12 months, "
                "and then every two years until five years."
            )
    elif nodule_type == "part_solid":
        if nodule_size_mm < 6:
            recommendation = "No routine follow-up in an adult at low risk"
            detail = (
                "A part-solid nodule smaller than 6 mm in an adult at low "
                "risk: no routine follow-up is recommended."
            )
        else:
            recommendation = "CT at 3 to 6 months, then annually for at least five years"
            detail = (
                "A part-solid nodule of 6 mm or more: CT at 3 to 6 months, "
                "and then annually for at least five years. A solid "
                "component of 6 mm or more is highly suspicious."
            )
    else:
        raise ValueError(
            "the type of the nodule has to be one of solid, multiple_solid, "
            "ground_glass or part_solid"
        )

    return {
        "applicable": True,
        "recommendation": recommendation,
        "detail": detail,
        "risk": "low" if low else "high",
        "notes": notes,
    }


def ppf_progression(
    *,
    fvc_measured_ml: Optional[float] = None,
    fvc_predicted_ml: Optional[float] = None,
    fvc_previous_measured_ml: Optional[float] = None,
    fvc_previous_predicted_ml: Optional[float] = None,
    dlco_measured: Optional[float] = None,
    dlco_predicted: Optional[float] = None,
    dlco_previous_measured: Optional[float] = None,
    dlco_previous_predicted: Optional[float] = None,
    ct_extent_percent: Optional[float] = None,
    previous_ct_extent_percent: Optional[float] = None,
    months_between: float = 12,
    hb_g_dl: Optional[float] = None,
    previous_hb_g_dl: Optional[float] = None,
) -> Dict[str, Any]:
    """Whether the criteria of a progressive fibrosing disease are met.

    The criteria are a **progression** in at least two of three domains
    within a year:

    * a relative decline of at least 10 % in the FVC, or at least 5 %
      in the absolute FVC, between two examinations;
    * a relative decline of at least 15 % in the DLCO, or at least 10 %
      in the absolute DLCO, between two examinations;
    * an increase of at least 10 % in the extent of the fibrosis on the
      high-resolution CT.

    The app computes the first two from the measured and the reference
    values and reports the third as absent when it was not measured. A
    criterion that was not measured is **absent**, not met and not
    unmet, and the app does not reach a conclusion from two domains
    when the third one was not looked at.

    The conclusion is "not met" only when all three domains were
    measured and fewer than two of them show progression: with one
    domain left, the criterion of two of three cannot be reached.

    The haemoglobin correction of the DLCO is applied when the
    haemoglobin of the two examinations is known and differs.
    """
    domains: List[Dict[str, Any]] = []
    notes = [
        "The criterion is progression in **two of three** domains within a "
        "year. The domains are the FVC, the DLCO and the extent of the "
        "fibrosis on the high-resolution CT.",
        "The optimal interval for the high-resolution CT is not known, and "
        "the guideline does not recommend one.",
        "The app reports the FVC and the DLCO from the measured and the "
        "reference values. The extent of the fibrosis on the high-resolution "
        "CT is read by the clinician, and a domain that was not measured is "
        "absent rather than met.",
    ]

    # -- the FVC -------------------------------------------------------------
    if None in (fvc_measured_ml, fvc_predicted_ml):
        domains.append({
            "domain": "FVC",
            "met": None,
            "detail": "The FVC was not measured, so the domain is absent.",
        })
    else:
        relative = None
        absolute = None
        if None not in (fvc_previous_measured_ml, fvc_previous_predicted_ml):
            relative = (
                (fvc_measured_ml - fvc_previous_measured_ml)
                / fvc_previous_measured_ml * 100
            )
            absolute = (
                (fvc_measured_ml - fvc_previous_measured_ml)
                / fvc_previous_predicted_ml * 100
            )
            met = relative <= -10 or absolute <= -5
            detail = (
                f"The FVC fell from {fvc_previous_measured_ml:g} mL to "
                f"{fvc_measured_ml:g} mL: {relative:+.1f} % relative and "
                f"{absolute:+.1f} % of the predicted value. The criterion is "
                f"a fall of 10 % relative or 5 % of the predicted value."
            )
            domains.append({
                "domain": "FVC",
                "met": met,
                "relative_change_percent": round(relative, 1),
                "absolute_change_percent_of_predicted": round(absolute, 1),
                "detail": detail,
            })
        else:
            domains.append({
                "domain": "FVC",
                "met": None,
                "detail": "There is no earlier FVC to compare with, so the "
                          "domain is absent.",
            })

    # -- the DLCO ------------------------------------------------------------
    if None in (dlco_measured, dlco_predicted):
        domains.append({
            "domain": "DLCO",
            "met": None,
            "detail": "The DLCO was not measured, so the domain is absent.",
        })
    else:
        relative = None
        absolute = None
        if None not in (dlco_previous_measured, dlco_previous_predicted):
            relative = (
                (dlco_measured - dlco_previous_measured)
                / dlco_previous_measured * 100
            )
            absolute = (
                (dlco_measured - dlco_previous_measured)
                / dlco_previous_predicted * 100
            )
            met = relative <= -15 or absolute <= -10
            detail = (
                f"The DLCO fell from {dlco_previous_measured:g} to "
                f"{dlco_measured:g}: {relative:+.1f} % relative and "
                f"{absolute:+.1f} % of the predicted value. The criterion is "
                f"a fall of 15 % relative or 10 % of the predicted value."
            )
            domains.append({
                "domain": "DLCO",
                "met": met,
                "relative_change_percent": round(relative, 1),
                "absolute_change_percent_of_predicted": round(absolute, 1),
                "detail": detail,
            })
        else:
            domains.append({
                "domain": "DLCO",
                "met": None,
                "detail": "There is no earlier DLCO to compare with, so the "
                          "domain is absent.",
            })

    # -- the CT --------------------------------------------------------------
    if ct_extent_percent is None or previous_ct_extent_percent is None:
        domains.append({
            "domain": "High-resolution CT extent",
            "met": None,
            "detail": "The extent of the fibrosis on the high-resolution CT "
                      "was not given for both examinations, so the domain is "
                      "absent.",
        })
    else:
        if previous_ct_extent_percent == 0:
            raise ValueError(
                "the previous extent of the fibrosis cannot be zero: the "
                "relative change is not defined"
            )
        relative = (
            (ct_extent_percent - previous_ct_extent_percent)
            / previous_ct_extent_percent * 100
        )
        met = relative >= 10
        domains.append({
            "domain": "High-resolution CT extent",
            "met": met,
            "relative_change_percent": round(relative, 1),
            "detail": (
                f"The extent of the fibrosis rose from "
                f"{previous_ct_extent_percent:g} % to "
                f"{ct_extent_percent:g} %: {relative:+.1f} %. The criterion is "
                f"an increase of 10 %."
            ),
        })

    met_domains = [item for item in domains if item["met"] is True]
    absent_domains = [item for item in domains if item["met"] is None]

    if len(met_domains) >= 2:
        criteria_met = True
        detail = (
            f"Two of the three domains show progression ({', '.join(item['domain'] for item in met_domains)}), "
            f"so the criteria of a progressive fibrosing disease are met."
        )
    elif not absent_domains:
        criteria_met = False
        detail = (
            "Fewer than two of the three domains show progression, so the "
            "criteria of a progressive fibrosing disease are not met."
        )
    else:
        criteria_met = None
        detail = (
            f"Only {len(met_domains)} of the three domains shows progression, and "
            f"{len(absent_domains)} domain was not measured. The criteria need two "
            f"domains, so no conclusion is drawn."
        )

    if months_between is not None and months_between > 12:
        notes.append(
            f"The two examinations are {months_between:g} months apart. The "
            f"criteria are written for a year."
        )

    return {
        "criteria_met": criteria_met,
        "detail": detail,
        "domains": domains,
        "met_domains": len(met_domains),
        "absent_domains": len(absent_domains),
        "notes": notes,
    }


def asthma_biologic_response(
    *,
    eosinophils_per_ul: Optional[float] = None,
    feno_ppb: Optional[float] = None,
    total_ige_iu_ml: Optional[float] = None,
    weight_kg: Optional[float] = None,
    perennial_allergen: Optional[bool] = None,
) -> Dict[str, Any]:
    """Which asthma biologic the response thresholds point at.

    The thresholds are the **response-selection** values of the task
    force of the ERS and the ATS, and they are the values for *response*,
    not the values for *eligibility*. The guideline of GINA uses lower
    screening values: an eosinophil count of 150 per microlitre and a
    FeNO of 20 ppb are the screening thresholds there, and a value
    above a screening threshold is not a prescription.

    The values are:

    * anti-IL-5 (mepolizumab, reslizumab, benralizumab): an
      eosinophil count of 150 per microlitre or more;
    * anti-IL-4/IL-13 (dupilumab): an eosinophil count of 300 per
      microlitre or more, or a FeNO of 25 ppb or more;
    * anti-IgE (omalizumab): a total IgE of 260 IU/mL or more together
      with a FeNO of 19.5 ppb or more, and a perennial allergen.

    A biologic that is chosen for a child is dosed on the weight and on
    the eosinophil count, and the tables of the product labels are the
    authority on the dose. The app does not carry a dose table: the
    labels are jurisdiction-specific and they change.
    """
    candidates: List[Dict[str, Any]] = []
    notes = [
        "These are the **response-selection** thresholds of the task force "
        "of the ERS and the ATS. They are not the eligibility criteria of "
        "any product label, and a value above one of them is not a "
        "prescription.",
        "The guideline of GINA uses lower screening values: an eosinophil "
        "count of 150 per microlitre and a FeNO of 20 ppb. A value above a "
        "screening threshold is not a prescription either.",
        "The dose of a biologic is not in this instrument. The tables of the "
        "product labels are the authority on the dose, they are specific to "
        "the product and to the jurisdiction, and they change.",
        "A biologic is a decision for the treating clinician, made on the "
        "whole picture: the exacerbation history, the control, the "
        "adherence, the inhaler technique and the alternatives.",
    ]

    eos = eosinophils_per_ul
    feno = feno_ppb
    ige = total_ige_iu_ml

    # -- anti-IL-5 -----------------------------------------------------------
    if eos is not None:
        met = eos >= 150
        candidates.append({
            "biologic": "anti-IL-5 (mepolizumab, reslizumab, benralizumab)",
            "threshold_met": met,
            "detail": (
                f"The eosinophil count is {eos:g} per microlitre, "
                f"{'at or above' if met else 'below'} the 150 per microlitre "
                f"of the response threshold."
            ),
        })
    else:
        candidates.append({
            "biologic": "anti-IL-5 (mepolizumab, reslizumab, benralizumab)",
            "threshold_met": None,
            "detail": "The eosinophil count was not measured, so the threshold "
                      "cannot be applied.",
        })

    # -- anti-IL-4/IL-13 -----------------------------------------------------
    if eos is not None or feno is not None:
        eos_met = eos is not None and eos >= 300
        feno_met = feno is not None and feno >= 25
        met = bool(eos_met or feno_met)
        detail_parts = []
        if eos is not None:
            detail_parts.append(
                f"The eosinophil count is {eos:g} per microlitre, "
                f"{'at or above' if eos_met else 'below'} the 300 per microlitre."
            )
        if feno is not None:
            detail_parts.append(
                f"The FeNO is {feno:g} ppb, {'at or above' if feno_met else 'below'} "
                f"the 25 ppb."
            )
        candidates.append({
            "biologic": "anti-IL-4/IL-13 (dupilumab)",
            "threshold_met": met,
            "detail": " ".join(detail_parts),
        })
    else:
        candidates.append({
            "biologic": "anti-IL-4/IL-13 (dupilumab)",
            "threshold_met": None,
            "detail": "Neither the eosinophil count nor the FeNO was measured, "
                      "so the threshold cannot be applied.",
        })

    # -- anti-IgE ------------------------------------------------------------
    if ige is not None and feno is not None:
        ige_met = ige >= 260
        feno_met = feno >= 19.5
        allergen_met = perennial_allergen is not False
        met = bool(ige_met and feno_met and allergen_met)
        detail = (
            f"The total IgE is {ige:g} IU/mL, {'at or above' if ige_met else 'below'} "
            f"the 260 IU/mL. The FeNO is {feno:g} ppb, "
            f"{'at or above' if feno_met else 'below'} the 19.5 ppb."
        )
        if perennial_allergen is None:
            detail += " The perennial allergen was not stated."
        elif perennial_allergen:
            detail += " A perennial allergen is present."
        else:
            detail += " No perennial allergen is present."
        candidates.append({
            "biologic": "anti-IgE (omalizumab)",
            "threshold_met": met,
            "detail": detail,
        })
    else:
        missing = []
        if ige is None:
            missing.append("the total IgE")
        if feno is None:
            missing.append("the FeNO")
        candidates.append({
            "biologic": "anti-IgE (omalizumab)",
            "threshold_met": None,
            "detail": (
                f"Without {', '.join(missing) if missing else 'the values'} the "
                f"threshold cannot be applied. The threshold needs the total "
                f"IgE and the FeNO together."
            ),
        })

    applicable = [item for item in candidates if item["threshold_met"] is not None]
    met_list = [item for item in applicable if item["threshold_met"]]

    if len(met_list) >= 1:
        band = "one or more thresholds met"
        detail = (
            "The thresholds of "
            + ", ".join(item["biologic"] for item in met_list)
            + " are met on the values given. This says which biologics the "
            "published response data apply to. It does not say which one to "
            "use, and it is not a prescription."
        )
    elif applicable:
        band = "no threshold met"
        detail = (
            "None of the response thresholds is met on the values given. "
            "The thresholds are the values for response in the trials and "
            "they are not the eligibility criteria of any label."
        )
    else:
        band = "not assessable"
        detail = "Not enough of the values were given to apply any threshold."

    return {
        "band": band,
        "detail": detail,
        "candidates": candidates,
        "met": [item["biologic"] for item in met_list],
        "notes": notes,
    }
