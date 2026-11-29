/**
 * Which numbers the panels show.
 *
 * The spirometry plugin returns two sets of numbers: the values the
 * spirometer measured and the estimate of the model's regression head.
 * The estimate covers **every** parameter the model knows - eleven of
 * them - and the ones that were never measured are not estimates of
 * anything the patient has: a maximum voluntary ventilation of 92 L/s
 * is a number the model made up, and a panel that prints it in the same
 * grid as the measurement invites somebody to read it.
 *
 * So the estimate is only shown for the parameters that were actually
 * measured.  That is the only thing an estimate is good for here: the
 * model's own view of what the spirometer recorded.
 */

/** The parameters the model estimated, for the ones that were measured.
 *
 * When nothing was measured - an old result, written before the plugin
 * reported the measured values - every estimate is returned, because
 * hiding them all would leave the reader with nothing.
 */
export function estimatesForMeasured(
  estimated: Record<string, number>,
  measured: Record<string, number>,
): Record<string, number> {
  const measuredNames = Object.keys(measured)
  if (measuredNames.length === 0) return { ...estimated }
  const kept: Record<string, number> = {}
  for (const name of measuredNames) {
    if (name in estimated) kept[name] = estimated[name]
  }
  return kept
}

/** How many estimates were left out, for the note under the block. */
export function hiddenEstimateCount(
  estimated: Record<string, number>,
  measured: Record<string, number>,
): number {
  const kept = Object.keys(estimatesForMeasured(estimated, measured)).length
  return Object.keys(estimated).length - kept
}
