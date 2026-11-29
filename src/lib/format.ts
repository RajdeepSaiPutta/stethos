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
 * The class probabilities of every classifier are fractions; the
 * confidence badge and the probability bars show them as percentages.
 */
export function probabilityPercent(value: unknown, digits = 1): string {
  if (typeof value !== 'number' || !isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}
