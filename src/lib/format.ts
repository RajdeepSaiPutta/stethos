// The pure formatters of the result panels.
//
// They live here rather than inside the components because they are the
// part of the UI that is easiest to get wrong: a number that is scaled
// twice, or not at all, is a clinical error that no type checker sees.
//
// The unit tests live in `src/lib/format.test.ts` and run with the test
// runner that ships with Node:
//
//     npm run test:frontend

/** Format a number with a unit, or an em dash when it is missing.
 *
 * A missing measurement is shown as `—`, never as `0`: "LAV % 0" and
 * "LAV % not measured" are different clinical statements.
 */
export function fmt(value: unknown, digits = 1, suffix = ''): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  return `${value.toFixed(digits)}${suffix}`
}

/** The survival probability as a percentage.
 *
 * The plugin returns a **fraction** (`exp(-H)` of the Cox baseline
 * hazard), not a percentage. Formatting it without the factor printed
 * "0 %" for the one-, two- and five-year horizon — a panel that tells
 * the reader the patient has no chance of surviving the year.
 */
export function survivalPercent(value: unknown, digits = 0): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)} %`
}

/** The same probability as a bare percentage number, for the places
 * that add the `%` themselves. */
export function survivalPercentNumber(value: unknown, digits = 0): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  return (value * 100).toFixed(digits)
}

/** A probability in [0, 1] as a percentage with one decimal.
 *
 * The class probabilities of every classifier are fractions; the badge
 * of the shape of the distribution and the probability bars show them
 * as percentages.
 */
export function probabilityPercent(value: unknown, digits = 1): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

/** The unit of a pulmonary function parameter.
 *
 * A spirometry value without a unit is not a measurement: "FVC 6.64"
 * is a number, "FVC 6.64 L" is a vital sign.  The ratio has no unit of
 * its own — it is a fraction, and it is shown as a percentage.
 */
const SPIROMETRY_UNITS: Record<string, string> = {
  FVC: ' L',
  FEV1: ' L',
  FEV1_FVC: '',
  PEF: ' L/s',
  FEF25: ' L/s',
  FEF50: ' L/s',
  FEF75: ' L/s',
  FEF25_75: ' L/s',
  PIF: ' L/s',
  FIVC: ' L',
  FIF50: ' L/s',
  MVV: ' L/s',
  TLC: ' L',
  RV: ' L',
  DLCO: ' mmol/min/kPa',
}

/** The unit of a pulmonary function parameter, or an empty string. */
export function spirometryUnit(name: string): string {
  return SPIROMETRY_UNITS[name] ?? ''
}

/** A measured pulmonary function value, with its unit.
 *
 * The ratio FEV₁/FVC is measured as a fraction (0.67) and is shown as a
 * percentage (67 %), which is how the ATS/ERS standard reports it.
 */
export function spirometryValue(name: string, value: unknown, digits = 2): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  if (name === 'FEV1_FVC') return `${(value * 100).toFixed(Math.max(0, digits - 2))} %`
  return `${value.toFixed(digits)}${spirometryUnit(name)}`
}
