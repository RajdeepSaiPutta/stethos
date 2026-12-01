/**
 * The patient record store of the machine (W2-01, W2-02, W2-03).
 *
 * The app keeps the patient registry in the browser profile. The record
 * store is the copy that belongs to the machine: a SQLite file in the
 * data directory of the platform, written by the sidecar. It is the
 * place a clinic's patients live.
 *
 * Everything here talks to the **loopback**:
 *
 * * inside the Tauri shell the request goes through the `sidecar_request`
 *   command of the Rust side,
 * * in the browser preview it is a plain HTTP call to the sidecar the
 *   developer started.
 *
 * Nothing leaves the machine, and the module never throws at the caller
 * for a failure of the store: a record store that is not reachable must
 * not stop a clinician from reading a panel. The functions return
 * `null` / `false` and the caller carries on with the local copy.
 */

import { insideTauri, SIDECAR_URL } from './sidecar.ts'

/** A patient of the record store. */
export interface StoredPatient {
  patient_id: string
  age?: number | null
  sex?: string | null
  height_cm?: number | null
  weight_kg?: number | null
  bmi?: number | null
  medications?: string[]
  allergies?: string[]
  comorbidities?: string[]
  created_at?: string
  updated_at?: string
}

/** One examination. */
export interface StoredStudy {
  id: string
  patient_id: string
  encounter_id?: string | null
  modality: string
  performed_at?: string
  source?: string | null
  summary?: string | null
  result?: Record<string, any> | null
  duration_ms?: number | null
}

/** One measurement. */
export interface StoredObservation {
  id: string
  patient_id: string
  study_id?: string | null
  code: string
  display?: string | null
  value?: number | null
  unit?: string | null
  /** False when the value is the estimate of a model and not a
   *  measurement. */
  measured: boolean
  observed_at?: string
  interpretation?: string | null
}

/**
 * The care plan of a patient.
 *
 * A plan states clinical intent, and the app does not infer intent:
 * the text is the one the clinician wrote. The record store keeps it
 * as it is, and the export carries it as a FHIR `CarePlan`.
 */
export interface StoredCarePlan {
  id: string
  patient_id: string
  intent: string
  title?: string | null
  author?: string | null
  status: string
  study_id?: string | null
  encounter_id?: string | null
  created_at?: string
  updated_at?: string
}

/** Everything the store knows about one patient. */
export interface Timeline {
  patient: StoredPatient
  studies: StoredStudy[]
  observations: StoredObservation[]
  reports: Array<Record<string, any>>
  care_plans?: StoredCarePlan[]
}

/**
 * Does the record of this patient hold anything at all?
 *
 * The timeline says *"nothing recorded for this patient yet"* when the
 * answer is no, and a care plan is part of the record: a patient with a
 * plan and no examination yet is not a patient with nothing recorded,
 * and a panel that said so would hide the plan the clinician wrote.
 */
export function timelineHasContent(timeline: Timeline | null | undefined): boolean {
  if (!timeline) return false
  return (
    (timeline.studies?.length ?? 0) > 0 ||
    (timeline.observations?.length ?? 0) > 0 ||
    (timeline.care_plans?.length ?? 0) > 0
  )
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
): Promise<T | null> {
  try {
    if (insideTauri()) {
      const { invoke } = await import('@tauri-apps/api/core')
      return (await invoke('sidecar_request', {
        method,
        path,
        body: body ?? null,
      })) as T
    }
    const response = await fetch(`${SIDECAR_URL}${path}`, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
    if (!response.ok) {
      // A store that refuses a write must say why. A silent `null` hides
      // every defect of the record store behind a panel that looks fine.
      const detail = await response.text().catch(() => '')
      console.warn(`the record store refused ${method} ${path}: ${response.status} ${detail.slice(0, 300)}`)
      return null
    }
    return (await response.json()) as T
  } catch {
    // The store is a convenience of the machine, not a condition of the
    // app: a failure here must not stop the panel from showing.
    return null
  }
}

/** Every patient of the store, or `null` when it cannot be reached. */
export async function listPatients(): Promise<StoredPatient[] | null> {
  const answer = await request<{ patients: StoredPatient[] }>('GET', '/patients')
  return answer?.patients ?? null
}

/** Write a patient into the store. */
export async function savePatient(
  patient: Partial<StoredPatient> & { patient_id: string },
): Promise<StoredPatient | null> {
  const answer = await request<{ patient: StoredPatient }>('POST', '/patients', patient)
  return answer?.patient ?? null
}

/** Write one examination into the store. */
export async function recordStudy(
  study: Partial<StoredStudy> & { patient_id: string; modality: string },
): Promise<string | null> {
  const answer = await request<{ study: { id: string } }>('POST', '/studies', study)
  return answer?.study?.id ?? null
}

/** Write measurements into the store. */
export async function recordObservations(
  observations: Array<Partial<StoredObservation> & { patient_id: string; code: string }>,
): Promise<number> {
  const answer = await request<{ written: number }>('POST', '/observations', observations)
  return answer?.written ?? 0
}

/** Write down that a report was exported. */
export async function recordReport(report: {
  patient_id: string
  kind: string
  study_id?: string | null
  path?: string | null
}): Promise<boolean> {
  const answer = await request<{ report: Record<string, any> }>('POST', '/reports', report)
  return !!answer?.report
}

/* ------------------------------------------------------------------------ */
/* the care plan                                                             */
/* ------------------------------------------------------------------------ */

/** The care plans of a patient, newest first. */
export async function listCarePlans(patientId: string): Promise<StoredCarePlan[] | null> {
  if (!patientId) return null
  const answer = await request<{ care_plans: StoredCarePlan[] }>(
    'GET',
    `/patients/${encodeURIComponent(patientId)}/care-plans`,
  )
  return answer?.care_plans ?? null
}

/**
 * Write the care plan of a patient into the record.
 *
 * The plan is **written by the clinician**. The app never fills this in
 * from a model: a plan that a model proposed would be a clinical
 * decision, and this app does not make clinical decisions.
 */
export async function saveCarePlan(
  patientId: string,
  plan: {
    intent: string
    title?: string | null
    author?: string | null
    status?: string
    study_id?: string | null
    encounter_id?: string | null
    id?: string | null
  },
): Promise<StoredCarePlan | null> {
  if (!patientId) return null
  const answer = await request<{ care_plan: StoredCarePlan }>(
    'POST',
    `/patients/${encodeURIComponent(patientId)}/care-plans`,
    plan,
  )
  return answer?.care_plan ?? null
}

/** Everything the store knows about a patient. */
export async function timeline(patientId: string): Promise<Timeline | null> {
  if (!patientId) return null
  return (await request<Timeline>('GET', `/patients/${encodeURIComponent(patientId)}/timeline`)) ?? null
}

/* ------------------------------------------------------------------------ */
/* the measurements of a result                                              */
/* ------------------------------------------------------------------------ */

/** The LOINC codes of the pulmonary function values the app shows. */
const SPIROMETRY_CODES: Record<string, { code: string; display: string; unit: string }> = {
  FVC: { code: '19900-8', display: 'FVC', unit: 'L' },
  FEV1: { code: '19905-7', display: 'FEV1', unit: 'L' },
  FEV1_FVC: { code: '19898-4', display: 'FEV1/FVC', unit: '%' },
  FEF25_75: { code: '19914-9', display: 'FEF25-75', unit: 'L/s' },
  PEF: { code: '19916-4', display: 'PEF', unit: 'L/s' },
  FIVC: { code: '19911-5', display: 'FIVC', unit: 'L' },
  MIF: { code: '19868-9', display: 'MIF', unit: 'L/s' },
}

/** The codes of the CT indices. They have no LOINC term, so they are
 *  filed under the local code system of the project. */
const CT_CODES: Record<string, { code: string; display: string; unit: string }> = {
  lung_volume_ml: { code: 'ct-quant-lung-volume-ml', display: 'Lung volume', unit: 'mL' },
  lav_percent: { code: 'ct-quant-lav-percent', display: 'LAV%', unit: '%' },
  gg_percent: { code: 'ct-quant-gg-percent', display: 'GG%', unit: '%' },
  solid_percent: { code: 'ct-quant-solid-percent', display: 'Solid%', unit: '%' },
  mean_hu: { code: 'ct-quant-mean-lung-hu', display: 'Mean lung attenuation', unit: 'HU' },
}

/**
 * The measurements of one result, as the record store wants them.
 *
 * Two rules hold here, and they are the rules of the whole project:
 *
 * * a value that a device measured is **measured** (`measured: true`),
 * * a value that a model produced is an **estimate** (`measured: false`),
 *   and the CT indices are estimates: they are thresholded inside a lung
 *   mask that the model predicted.
 *
 * A parameter that was not measured is **absent** — never a zero.
 */
export function observationsFromResult(
  modality: string,
  result: Record<string, any> | undefined | null,
  patientId: string,
  studyId?: string | null,
  observedAt?: string,
): Array<Partial<StoredObservation> & { patient_id: string; code: string }> {
  const results = result?.results ?? {}
  const observations: Array<Partial<StoredObservation> & { patient_id: string; code: string }> = []
  if (!patientId) return observations

  const push = (
    code: string,
    display: string,
    value: unknown,
    unit: string,
    measured: boolean,
  ) => {
    if (typeof value !== 'number' || !isFinite(value)) return
    observations.push({
      patient_id: patientId,
      study_id: studyId ?? null,
      code,
      display,
      value,
      unit,
      measured,
      observed_at: observedAt,
    })
  }

  if (modality === 'spirometry') {
    const measuredValues = results.measured_values ?? {}
    for (const [name, meta] of Object.entries(SPIROMETRY_CODES)) {
      const value = measuredValues[name]
      if (typeof value !== 'number' || !isFinite(value)) continue
      // The ratio is measured as a fraction and stored as a percentage,
      // the way the ATS/ERS standard reports it.
      push(meta.code, meta.display, name === 'FEV1_FVC' ? value * 100 : value, meta.unit, true)
    }
  } else if (modality === 'ct_quant') {
    for (const [name, meta] of Object.entries(CT_CODES)) {
      push(meta.code, meta.display, results[name], meta.unit, false)
    }
  }

  return observations
}

/* ------------------------------------------------------------------------ */
/* the timeline                                                              */
/* ------------------------------------------------------------------------ */

/** One point of a line of the timeline. */
export interface SeriesPoint {
  at: string
  value: number
}

/**
 * The points of one code, oldest first.
 *
 * The timeline reads from the front to the back: the first measurement
 * is the oldest one.
 */
export function seriesFor(
  observations: StoredObservation[],
  code: string,
  onlyMeasured = true,
): SeriesPoint[] {
  return observations
    .filter(
      (observation) =>
        observation.code === code &&
        typeof observation.value === 'number' &&
        isFinite(observation.value as number) &&
        (!onlyMeasured || observation.measured),
    )
    .map((observation) => ({
      at: observation.observed_at ?? '',
      value: observation.value as number,
    }))
}
