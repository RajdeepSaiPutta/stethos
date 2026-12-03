// What the frontend is allowed to say about the survival model.
//
//     npm run test:frontend
//
// The survival model is the only workstation whose answer can be **absent**
// for a reason the clinician can act on: five of its seven features come
// from the gross tumour volume, which is drawn on the radiotherapy
// structure set. Without the structure set the model has no answer, and
// the app says so.
//
// The rule of this file: an answer that carries no risk score carries no
// risk **number** either - not a band, not a score, not a percentile. A
// risk of zero would be a statement about a tumour that was never
// measured.

/** The answer of the sidecar when the model could not answer. */
export interface PrognosticationAnswer {
  available?: boolean
  reason?: string
  risk_score?: number
  risk_percentile?: number | null
  risk_percentile_of?: number
  risk_band?: string
  survival_probability?: Record<string, number>
  has_tumour?: boolean
  [key: string]: any
}

/** The results of a prognostication answer, whatever shape it arrives in. */
export function prognosticationResults(result: any): PrognosticationAnswer {
  if (!result) return {}
  // The panel receives the whole answer; the helpers receive the results.
  if (result.results && typeof result.results === 'object') return result.results
  return result
}

/**
 * Did the model answer?
 *
 * An answer without a risk score is not an answer: the sidecar says so
 * with `available: false`, and an answer from before that flag existed is
 * only an answer when it carries the score.
 */
export function prognosticationAvailable(result: any): boolean {
  const r = prognosticationResults(result)
  if (!r || Object.keys(r).length === 0) return false
  if (r.available === false) return false
  return typeof r.risk_score === 'number'
}

/** Why the model could not answer, when it could not. */
export function prognosticationReason(result: any): string {
  const r = prognosticationResults(result)
  return r?.reason ?? 'the model could not answer for this input, so it reports no risk.'
}

/** The percentile of the patient in the cohort, as an ordinal. */
export function prognosticationPercentileLabel(result: any): string {
  const r = prognosticationResults(result)
  if (typeof r?.risk_percentile !== 'number') return ''
  return `${ordinal(r.risk_percentile * 100)} percentile`
}

/**
 * The clinical values that were **not measured**.
 *
 * The survival model fills a clinical value the caller did not give with
 * the median of the training cohort, so that the patient is scored the
 * way the training data was imputed.  That number is not a measurement
 * of the patient, and the panel has to say so next to it.
 */
export function prognosticationImputed(result: any): string[] {
  const r = prognosticationResults(result)
  const list = r?.imputed_features
  if (!Array.isArray(list)) return []
  return list.filter((name: unknown): name is string => typeof name === 'string')
}

/** The hint of a clinical value: measured, or the median of the cohort. */
export function prognosticationValueHint(result: any, name: string): string {
  return prognosticationImputed(result).includes(name)
    ? 'cohort median — not measured'
    : 'measured'
}

/** The English ordinal of a number: 1st, 2nd, 3rd, 4th, 11th, 21st. */
export function ordinal(value: number): string {
  const n = Math.round(value)
  const mod100 = n % 100
  // The teens are all "th", whatever their last digit says.
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`
  switch (n % 10) {
    case 1:
      return `${n}st`
    case 2:
      return `${n}nd`
    case 3:
      return `${n}rd`
    default:
      return `${n}th`
  }
}

/** The headline of the panel: the percentile of the patient in the cohort. */
export function prognosticationHeadline(result: any): string {
  const r = prognosticationResults(result)
  if (!prognosticationAvailable(result)) return 'not available'
  const label = prognosticationPercentileLabel(result)
  if (label) return label
  return `risk ${Number(r.risk_score).toFixed(3)}`
}

/** The band of the patient, or an empty string when there is none. */
export function prognosticationBand(result: any): string {
  const r = prognosticationResults(result)
  if (!prognosticationAvailable(result)) return ''
  return r.risk_band ?? ''
}

/**
 * The one-line summary of the answer.
 *
 * It is used by the timeline, by the dashboard and by the report preview,
 * and all three have to say the same thing: an answer that carries no
 * risk says **not available**, never "low risk".
 */
export function prognosticationSummary(result: any): string {
  const r = prognosticationResults(result)
  if (!r || Object.keys(r).length === 0) return '—'
  if (!prognosticationAvailable(result)) return 'not available · no risk reported'
  const band = r.risk_band ? `${r.risk_band} risk` : 'risk band not reported'
  const percentile = prognosticationPercentileLabel(result)
  const score = percentile ? '' : ` · score ${Number(r.risk_score).toFixed(3)}`
  const survival = r.survival_probability?.['1_year']
  return `${band}${percentile ? ` · ${percentile}` : score}${survival != null ? ` · 1 y ${Math.round(survival * 100)}%` : ''}`
}
