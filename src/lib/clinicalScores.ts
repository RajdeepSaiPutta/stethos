/**
 * The form of a clinical score.
 *
 * The sidecar describes every score's inputs; these functions turn that
 * description into the values the form starts with and back into the
 * object the sidecar validates. They are pure, so the test can check
 * them without a browser or a sidecar.
 */

import type { ScoreSpec } from './records'

export type FormValue = string | boolean
export type FormValues = Record<string, FormValue>

/** The values a freshly opened form holds. */
export function defaultFormValues(spec: ScoreSpec): FormValues {
  const values: FormValues = {}
  for (const field of spec.inputs) {
    if (field.type === 'bool') {
      values[field.id] = false
    } else if (field.type === 'choice') {
      values[field.id] = String(
        field.default ?? field.options?.[0]?.value ?? '',
      )
    } else {
      values[field.id] =
        field.default === undefined || field.default === null
          ? ''
          : String(field.default)
    }
  }
  return values
}

/**
 * The object the sidecar expects.
 *
 * An optional field left empty is **absent**, not a zero: a missing
 * DLCO z-score must not become a DLCO of 0, which would read as a
 * severe reduction that nobody measured.
 */
export function toScoreInputs(
  spec: ScoreSpec,
  values: FormValues,
): Record<string, unknown> {
  const inputs: Record<string, unknown> = {}
  for (const field of spec.inputs) {
    const raw = values[field.id]
    if (field.type === 'bool') {
      inputs[field.id] = raw === true
    } else if (field.type === 'choice') {
      const text = String(raw ?? '').trim()
      if (text) inputs[field.id] = text
    } else {
      const text = String(raw ?? '').trim()
      if (!text) continue
      const number = Number(text)
      inputs[field.id] = Number.isFinite(number) ? number : text
    }
  }
  return inputs
}

/** The required fields that the form has not filled in yet. */
export function missingRequiredFields(
  spec: ScoreSpec,
  values: FormValues,
): string[] {
  return spec.inputs
    .filter(
      (field) =>
        !field.optional &&
        field.type !== 'bool' &&
        !String(values[field.id] ?? '').trim(),
    )
    .map((field) => field.label)
}
