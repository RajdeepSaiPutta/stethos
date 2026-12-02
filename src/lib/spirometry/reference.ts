/**
 * The reference values of a spirometry result.
 *
 * The sidecar answers with the reference values of the **GLI-2012
 * equations** (Quanjer et al., Eur Respir J 2012;40:1324-43) whenever
 * the record holds the age, the sex and the height of the patient.
 * They are what says whether a measurement is normal for the person it
 * was made in; the predicted values of the model are not.
 *
 * Two rules govern this file:
 *
 * - A parameter that was not measured has no reference value.  The
 *   reference block carries one entry per **measured** parameter, and a
 *   missing entry is missing - never a row of zeros.
 * - When the equations cannot be applied, the block says why.  The
 *   reason is shown to the reader; it is not swallowed.
 */

/** One reference value of one measured parameter. */
export interface ReferenceEntry {
  measured: number
  predicted: number
  z_score: number
  percent_predicted: number
  lower_limit_of_normal: number
  upper_limit_of_normal: number
  unit: string
  below_lower_limit_of_normal: boolean
  above_upper_limit_of_normal: boolean
}

/** The reference block of an answer of the sidecar. */
export interface ReferenceBlock {
  available: boolean
  reason?: string
  citation?: string
  equations?: string
  age_years?: number
  sex?: string
  height_cm?: number
  ethnicity?: string
  values?: Record<string, ReferenceEntry>
}

/** One row of the reference table of the panel. */
export interface ReferenceRow {
  /** The name of the parameter, e.g. `FEV1`. */
  name: string
  /** The label the reader sees. */
  label: string
  /** The measured value, with its unit. */
  measured: string
  /** The predicted value, with its unit. */
  predicted: string
  /** The z-score of the measurement. */
  zScore: string
  /** The measured value as a percentage of the predicted one. */
  percentPredicted: string
  /** The lower limit of normal, with its unit. */
  lowerLimit: string
  /** The upper limit of normal, with its unit. */
  upperLimit: string
  /** Whether the measurement is below the lower limit of normal. */
  below: boolean
  /** Whether the measurement is above the upper limit of normal. */
  above: boolean
}

/** The labels of the parameters, in the order the panel shows them. */
const LABELS: Record<string, string> = {
  FVC: 'FVC',
  FEV1: 'FEV1',
  FEV1_FVC: 'FEV1/FVC',
}

const ORDER = ['FVC', 'FEV1', 'FEV1_FVC']

/** The unit of a value, or an empty string. */
function unitOf(entry: ReferenceEntry): string {
  if (entry.unit === 'ratio') return ''
  if (entry.unit) return ` ${entry.unit}`
  return ''
}

/** The number of decimals a value of a parameter is shown with.
 *
 * A volume is shown with two decimals (a spirometer reads to 0.01 L)
 * and the ratio with none (it is a percentage).
 */
function digitsOf(entry: ReferenceEntry): number {
  if (entry.unit === 'ratio') return 3
  return 2
}

/** The measured value of a parameter as the reader sees it.
 *
 * The ratio is a fraction in the answer and a percentage on the screen,
 * which is how the ATS/ERS standard reports it.
 */
function formatValue(entry: ReferenceEntry, value: number): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  if (entry.unit === 'ratio') return `${(value * 100).toFixed(1)} %`
  return `${value.toFixed(digitsOf(entry))}${unitOf(entry)}`
}

/** The rows of the reference table.
 *
 * Only the parameters that were measured have a row, and the rows come
 * in the order of the standard report: FVC, FEV1, FEV1/FVC.
 */
export function referenceRows(reference?: ReferenceBlock | null): ReferenceRow[] {
  if (!reference?.available) return []
  const values = reference.values ?? {}
  const names = [
    ...ORDER.filter((name) => name in values),
    ...Object.keys(values).filter((name) => !ORDER.includes(name)),
  ]
  const rows: ReferenceRow[] = []
  for (const name of names) {
    const entry = values[name]
    if (!entry) continue
    rows.push({
      name,
      label: LABELS[name] ?? name.replace(/_/g, ' '),
      measured: formatValue(entry, entry.measured),
      predicted: formatValue(entry, entry.predicted),
      zScore:
        typeof entry.z_score === 'number' && isFinite(entry.z_score)
          ? entry.z_score.toFixed(2)
          : '—',
      percentPredicted:
        typeof entry.percent_predicted === 'number' &&
        isFinite(entry.percent_predicted)
          ? `${entry.percent_predicted.toFixed(1)} %`
          : '—',
      lowerLimit: formatValue(entry, entry.lower_limit_of_normal),
      upperLimit: formatValue(entry, entry.upper_limit_of_normal),
      below: entry.below_lower_limit_of_normal === true,
      above: entry.above_upper_limit_of_normal === true,
    })
  }
  return rows
}

/** The reason why the equations could not be applied, or an empty string.
 *
 * An empty string means there is nothing to explain: either the
 * reference values are there, or the sidecar did not send a block at
 * all (an old result, written before the equations were wired in).
 */
export function referenceReason(reference?: ReferenceBlock | null): string {
  if (!reference) return ''
  if (reference.available) return ''
  return reference.reason ?? 'there are no reference values'
}

/** The citation of the equations, for the footnote of the panel. */
export function referenceCitation(reference?: ReferenceBlock | null): string {
  if (!reference?.available) return ''
  return reference.citation ?? ''
}
