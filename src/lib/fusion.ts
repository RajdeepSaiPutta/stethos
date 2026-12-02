// What the frontend is allowed to say about the fusion head.
//
// The fusion head shipped with Stethos was **never trained**: it carries the
// initial weights of its architecture, so its risk level, its probabilities
// and its per-modality contributions carry no information about a patient.
// The sidecar runs the graph so that the workstation path stays exercised
// and reports `available: false` with a reason; nothing here may print a
// number that came out of that network.
//
// The rule of the whole project is the one this file enforces: a model that
// cannot answer must not print a number. It is kept in one place so that
// the panel, the dashboard row, the report and the history line all say the
// same thing - and so that the rule can be tested.
//
//     npm run test:frontend

import type { FusionResult } from './types.ts'

/** The reason the sidecar gives when the head cannot answer. */
export const FUSION_UNAVAILABLE_TEXT = 'the fusion head was never trained'

/**
 * The modalities the fusion head reads.
 *
 * The graph takes the features of the breath sounds, the chest X-ray and
 * the spirometry (and the clinical history, which the sidecar reads from
 * the patient context, not from the panel). The other panels of the app
 * are **not** inputs of the head, so they are not listed as one: a card
 * with a title and nothing in it is noise, and it would suggest that the
 * head had read something it never read.
 */
export const FUSION_INPUT_MODALITIES = ['breath', 'cxr', 'spirometry'] as const

/**
 * The inputs of the fusion graph that are actually there.
 *
 * A modality counts when its result succeeded - a failed run carries no
 * features for the graph. The count is what the panel says is "complete",
 * so it has to be the count of the **inputs** and not the count of every
 * panel the app has.
 */
export function fusionInputModalities(
  results: Record<string, any> | null | undefined,
): string[] {
  if (!results) return []
  return FUSION_INPUT_MODALITIES.filter((mod) => results[mod]?.success === true)
}

/**
 * Is the fusion head able to answer at all?
 *
 * A failed request is not a finding either, so a failed request is not
 * available.
 */
export function fusionAvailable(result: FusionResult | null | undefined): boolean {
  return !!result && result.success === true && result.available !== false
}

/**
 * Does the result carry a finding?
 *
 * A result is a finding only when the head was available *and* it produced
 * a risk level. The shipped head is never available, so the answer is
 * always "no" in this build - and the function says so on its own, rather
 * than leaving every caller to remember.
 */
export function fusionHasFinding(result: FusionResult | null | undefined): boolean {
  if (!fusionAvailable(result)) return false
  return !!result?.fused_results?.risk_level
}

/**
 * The one-line summary of a fusion run for the history and the timeline.
 *
 * It never prints a risk level the head could not earn.
 */
export function fusionSummary(result: FusionResult | null | undefined): string {
  if (!result?.success) return '—'
  if (!fusionAvailable(result)) return `no finding · ${FUSION_UNAVAILABLE_TEXT}`

  const risk = result.fused_results?.risk_level
  if (!risk) return `no finding · ${FUSION_UNAVAILABLE_TEXT}`

  const contributions = result.modality_contributions
    ? ' · ' +
      Object.entries(result.modality_contributions)
        .map(([modality, value]) => `${modality.replace('_', ' ')} ${Math.round((value as number) * 100)}%`)
        .join(', ')
    : ''
  return `${risk} risk${contributions}`
}

/**
 * The badge tone of a fusion run.
 *
 * `neutral` means "there is nothing to show" - it is used when the head
 * cannot answer, so that the screen never paints a green "all clear" out
 * of a network that was never trained.
 */
export function fusionTone(
  result: FusionResult | null | undefined,
): 'neutral' | 'danger' | 'warning' | 'success' {
  if (!fusionHasFinding(result)) return 'neutral'
  const risk = result?.fused_results?.risk_level
  if (risk === 'Very High' || risk === 'High') return 'danger'
  if (risk === 'Moderate') return 'warning'
  return 'success'
}

/** The text of the panel and the report when the head cannot answer. */
export function fusionExplanation(result: FusionResult | null | undefined): string {
  if (!result?.success) return ''
  if (fusionAvailable(result) && result.explanation) return result.explanation
  return (
    result.explanation ||
    'No fusion finding: the multimodal head was never trained, so it cannot assess risk. The individual modalities stand on their own - read them rather than this panel.'
  )
}
