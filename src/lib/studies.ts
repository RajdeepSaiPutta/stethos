// local study history. kept in localStorage — nothing here touches the
// network, matching the local-first identity of the app. capped so a long
// testing session can't bloat the profile.

import { fusionSummary } from './fusion.ts'
import { prognosticationSummary } from './prognostication.ts'
import { adherenceSummary } from './adherence.ts'

export type StudyModality =
  | 'breath'
  | 'cxr'
  | 'spirometry'
  | 'fusion'
  | 'ct_emphysema'
  | 'ct_quant'
  | 'sleep_staging'
  | 'adherence'
  | 'prognostication'
  | 'classical_cv'

export interface StudyRecord {
  id: string
  at: number // epoch ms
  modality: StudyModality
  patient_id: string
  file_name?: string // source file (modality runs)
  ok: boolean // false only for invoke-level failures we choose to keep
  summary: string // one-liner for the timeline row
  probabilities?: Record<string, number> // class -> prob (if the modality has any)
  detail?: Record<string, any> // findings / measurements / explanation for expanded view
  duration_ms?: number
}

const KEY = 'stethos.studies.v1'
const CAP = 1000

export function summarizeResult(modality: string, result: any): string {
  // The fusion result is not nested under `results` - it is the answer of
  // the /fusion endpoint itself.
  if (modality === 'fusion') {
    return fusionSummary(result)
  }
  const r = result?.results
  if (!r) return '—'
  switch (modality) {
    case 'breath': {
      const p = r.probabilities?.[r.prediction]
      return `${r.prediction}${p != null ? ` ${Math.round(p * 100)}%` : ''}`
    }
    case 'cxr': {
      // A list of findings that was not computed is not an empty list:
      // "no positive findings" says the film is normal.
      const list = r.positive_findings
      const findings = Array.isArray(list)
        ? list.length
          ? `${list.length} finding${list.length > 1 ? 's' : ''}: ${list.slice(0, 3).join(', ')}`
          : 'no positive findings'
        : 'findings not measured'
      const ctr = r.measurements?.cardiothoracic_ratio
      return ctr != null ? `${findings} · ctr ${ctr.toFixed(2)}` : findings
    }
    case 'spirometry':
      // The ratio is a fraction in the result and a percentage in the
      // report of the ATS/ERS standard.
      return `${r.pattern}${r.gold_stage ? ` · ${r.gold_stage}` : ''}${r.fev1_fvc_ratio != null ? ` · fev1/fvc ${(r.fev1_fvc_ratio * 100).toFixed(0)} %` : ''}`
    case 'ct_emphysema':
      return `${r.pattern ?? '—'}${r.severity_label ? ` · ${r.severity_label}` : ''}`
    case 'ct_quant':
      // The lung volume is absent when the scan cuts the lung: the line
      // says so instead of printing an em dash with a unit after it.
      return `${r.lung_volume_ml != null ? `${r.lung_volume_ml.toFixed(0)} ml lung` : 'partial scan'} · lav ${r.lav_percent?.toFixed(1) ?? '—'}% · gg ${r.gg_percent?.toFixed(1) ?? '—'}%`
    case 'sleep_staging':
      return r.stage
        ? `${r.stage_label ?? r.stage}${r.confidence != null ? ` ${Math.round(r.confidence * 100)}% probability` : ''}`
        : // The share of a recording that was never made is absent, not
          // zero: "efficiency —%" reads like a measurement of nothing.
          `${
            r.summary?.sleep_efficiency_percent != null
              ? `efficiency ${r.summary.sleep_efficiency_percent.toFixed(1)}%`
              : 'no sleep summary'
          }${
            r.summary?.total_sleep_time_minutes != null
              ? ` · ${r.summary.total_sleep_time_minutes.toFixed(0)} min asleep`
              : ''
          }`
    case 'adherence': {
      // A dose count that was not measured is absent, not zero: a "0/0"
      // reads as a session in which nothing happened.
      const doses =
        r.doses_taken != null || r.doses_detected != null
          ? ` · ${r.doses_taken ?? '—'}/${r.doses_detected ?? '—'} actuations`
          : ''
      // The timeline says what the recording carried: the sounds the
      // model heard, not what the patient did.  "Doses taken" would
      // claim that the drug was inhaled.
      return `${adherenceSummary(r)}${doses}${r.mean_peak_flow_lpm != null ? ` · ${r.mean_peak_flow_lpm.toFixed(0)} L/min` : ''}`
    }
    case 'prognostication':
      // The model could not answer: the timeline says so instead of
      // printing a band that was never computed.
      return prognosticationSummary(r)
    case 'classical_cv':
      if (r.analysis === 'nodule') {
        const largest = r.nodules?.[0]?.diameter_mm
        // A count that was not measured is absent, not zero: "0 nodules"
        // is a finding, and the rule did not make one.
        const count =
          r.nodule_count != null
            ? `${r.nodule_count} nodule${r.nodule_count === 1 ? '' : 's'}`
            : 'nodule count not measured'
        return `${count}${largest != null ? ` · largest ${largest} mm` : ''}`
      }
      if (r.analysis === 'airway') {
        return `pi10 ${r.pi10?.toFixed(2) ?? '—'} mm · wall ${r.wall_thickness_mm?.toFixed(2) ?? '—'} mm`
      }
      return `rv/lv ${r.rv_lv_ratio?.toFixed(2) ?? '—'}${r.rv_overloaded ? ' · overloaded' : ''}`
    case 'fusion':
      // Handled above, before the `results` guard: the fusion answer is
      // the endpoint's own shape. Kept here so that a reader finds every
      // modality in the same switch.
      return fusionSummary(result)
    default:
      return '—'
  }
}

export function loadStudies(): StudyRecord[] {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed as StudyRecord[]
  } catch {
    return []
  }
}

export function addStudy(rec: StudyRecord): void {
  try {
    const all = [rec, ...loadStudies()].slice(0, CAP)
    localStorage.setItem(KEY, JSON.stringify(all))
  } catch {
    // storage full or unavailable — history is a nicety, never a blocker
  }
}

export function deleteStudy(id: string): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(loadStudies().filter((s) => s.id !== id)))
  } catch {
    /* ignore */
  }
}

export function clearStudies(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    /* ignore */
  }
}

export function basename(path: string): string {
  return path.split(/[\\/]/).pop() || path
}
