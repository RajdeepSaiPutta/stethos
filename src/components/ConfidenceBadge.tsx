import { extractProbabilities, assessConfidence } from '../lib/confidence'

// The badge says how **peaked** the output distribution is.  It does not
// say how likely the label is to be right: nothing here was calibrated
// against an outcome, so a badge that read "strong confidence" would be
// a claim about the accuracy of the model.  The tooltip carries the
// numbers and the sentence that says what they are.
export function ConfidenceBadge({ modality, result }: { modality: string; result?: any }) {
  const probs = extractProbabilities(modality, result?.results)
  if (!probs) return null
  const rep = assessConfidence(probs)
  if (!rep) return null

  const cls =
    rep.level === 'strong'
      ? 'badge badge-success'
      : rep.level === 'fair'
        ? 'badge badge-warning'
        : 'badge badge-danger'

  const label =
    rep.level === 'strong' ? 'peaked' : rep.level === 'fair' ? 'soft' : 'flat'

  return (
    <span className={`${cls} flex-shrink-0`} title={rep.detail}>
      {label}
    </span>
  )
}
