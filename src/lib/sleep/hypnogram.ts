/**
 * The hypnogram of a night of sleep.
 *
 * A hypnogram is the picture a sleep physician reads first: the stage
 * of every 30 s epoch over the night, drawn as blocks.  The model
 * produces the stages one epoch at a time; this helper turns that
 * sequence into the blocks the picture is made of, and it is a pure
 * function so that the rule can be tested without a browser.
 *
 * Two rules keep it honest:
 *
 *   * the blocks come from the **predicted** stages and from nothing
 *     else — there is no smoothing and no gap filling, because a
 *     smoothed hypnogram is a hypnogram that is not the model's
 *     answer;
 *   * the length of the night comes from the number of epochs the model
 *     was given, so the picture and the summary always agree.
 */

/** The length of one epoch, in seconds. */
export const EPOCH_SECONDS = 30

/** The five AASM stages, from the top of the picture to the bottom. */
export const STAGE_ORDER = ['W', 'REM', 'N1', 'N2', 'N3'] as const

export type Stage = (typeof STAGE_ORDER)[number]

/**
 * The colour of a stage.
 *
 * The picture is read by its colours: wake is warm, REM is violet, and
 * the three sleep stages are three shades of blue - light sleep light,
 * deep sleep dark. The bars of the distribution use the same colours,
 * so a stage looks the same wherever it is written.
 */
export const STAGE_COLOR: Record<string, string> = {
  W: 'var(--stage-wake)',
  REM: 'var(--stage-rem)',
  N1: 'var(--stage-n1)',
  N2: 'var(--stage-n2)',
  N3: 'var(--stage-n3)',
}

/** The colour of a stage, or the neutral one for a stage the model named that is not one of the five. */
export function stageColor(stage: string): string {
  return STAGE_COLOR[stage] ?? 'var(--border-bright)'
}

/** One block of the hypnogram: a run of epochs in the same stage. */
export interface HypnogramSegment {
  /** The stage of the block. */
  stage: string
  /** The first epoch of the block. */
  from: number
  /** The epoch after the last one of the block. */
  to: number
  /** How many epochs the block holds. */
  epochs: number
  /** The length of the block, in minutes. */
  minutes: number
}

/**
 * The blocks of the hypnogram.
 *
 * Consecutive epochs in the same stage become one block, because a
 * hypnogram is read as blocks.  An epoch whose stage is not one of the
 * five AASM stages keeps its own block — it is not silently dropped:
 * a stage the model named is a stage that was measured.
 */
export function hypnogramSegments(stages: readonly string[]): HypnogramSegment[] {
  const segments: HypnogramSegment[] = []
  stages.forEach((stage, index) => {
    const last = segments[segments.length - 1]
    if (last && last.stage === stage) {
      last.to = index + 1
      last.epochs += 1
      last.minutes = (last.epochs * EPOCH_SECONDS) / 60
      return
    }
    segments.push({
      stage,
      from: index,
      to: index + 1,
      epochs: 1,
      minutes: EPOCH_SECONDS / 60,
    })
  })
  return segments
}

/** The length of the night, in hours. */
export function nightHours(epochs: number): number {
  const count = Number.isFinite(epochs) && epochs > 0 ? epochs : 0
  return (count * EPOCH_SECONDS) / 3600
}

/**
 * The label of a stage, as the picture writes it.
 */
export function stageLabel(stage: string): string {
  switch (stage) {
    case 'W':
      return 'Wake'
    case 'REM':
      return 'REM'
    case 'N1':
      return 'N1'
    case 'N2':
      return 'N2'
    case 'N3':
      return 'N3'
    default:
      return stage
  }
}
