/**
 * The change of a spirometry result since the last measured visit.
 *
 * The sidecar compares the visits of the **same** patient and reports
 * the change with the rule of the ERS/ATS technical standard of 2022
 * (Stanojevic et al., Eur Respir J 2022;60:2101499): the **FEV1Q**
 * index, the measured FEV1 divided by the first percentile of the FEV1
 * of adults with lung disease (0.5 L for men, 0.4 L for women).
 *
 * The standard has **no** number below which a change is significant:
 * it says that an absolute change of 100 mL or of 10 % "has
 * historically been used", and that these limits do not generalise to
 * an individual with a disease.  The panel therefore shows the change
 * and its direction, and never a verdict about it.
 *
 * A change without a previous visit is **absent**: the first visit of
 * a patient is not a "stable" patient.
 */

/** The change block of an answer of the sidecar. */
export interface ChangeBlock {
  /** The FEV1Q of the last measured visit. */
  fev1q_current?: number | null
  /** The FEV1Q of the visit before it. */
  fev1q_previous?: number | null
  /** The difference of the two, in units of the index. */
  fev1q_change?: number | null
  /** The difference of the measured FEV1, in litre. */
  change_l?: number | null
  /** The difference of the measured FEV1, in per cent. */
  change_percent?: number | null
  /** "fell", "rose" or "unchanged" - and nothing when there is no
   * previous visit to compare with. */
  direction?: string | null
  /** The reference of the rule. */
  citation?: string
}

/** What the panel shows about a change. */
export interface ChangeSummary {
  /** The direction, in words: "fell", "rose" or "unchanged". */
  direction: string
  /** The change of the measured FEV1, with its unit. */
  litres: string
  /** The change of the measured FEV1, in per cent. */
  percent: string
  /** The FEV1Q of the last visit and of the one before it. */
  fev1q: string
  /** The reference of the rule. */
  citation: string
}

function isNumber(value: unknown): value is number {
  return typeof value === 'number' && isFinite(value)
}

/**
 * The change as the reader sees it, or null when there is no change.
 *
 * The change is absent when the sidecar did not send one (a first
 * visit) and when the numbers behind it are missing: a change of zero
 * is a measurement, and the workstation does not invent one.
 */
export function changeSummary(change?: ChangeBlock | null): ChangeSummary | null {
  if (!change) return null
  if (!change.direction) return null
  if (!isNumber(change.change_l)) return null

  const litres = `${change.change_l >= 0 ? '+' : '−'}${Math.abs(change.change_l).toFixed(2)} L`
  const percent = isNumber(change.change_percent)
    ? `${change.change_percent >= 0 ? '+' : '−'}${Math.abs(change.change_percent).toFixed(1)} %`
    : '—'
  const fev1q =
    isNumber(change.fev1q_current) && isNumber(change.fev1q_previous)
      ? `${change.fev1q_previous.toFixed(2)} → ${change.fev1q_current.toFixed(2)}`
      : '—'

  return {
    direction: change.direction,
    litres,
    percent,
    fev1q,
    citation: change.citation ?? '',
  }
}

/** The direction of a change in words, for the sentence of the panel. */
export function changeSentence(summary: ChangeSummary): string {
  // The sentence says how much, without the sign: the direction is
  // already in the verb.
  const litres = summary.litres.replace(/^[+−-]/, '')
  const percent = summary.percent.replace(/^[+−-]/, '')
  if (summary.direction === 'fell') {
    return `The FEV1 fell by ${litres} (${percent}) since the last measured visit.`
  }
  if (summary.direction === 'rose') {
    return `The FEV1 rose by ${litres} (${percent}) since the last measured visit.`
  }
  return 'The FEV1 did not change since the last measured visit.'
}
