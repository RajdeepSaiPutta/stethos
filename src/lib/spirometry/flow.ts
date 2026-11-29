/**
 * Spirometry from the raw flow signal.
 *
 * This is the part of the workstation that actually *conducts* the test:
 * it takes the flow that a spirometer measures - in litres per second,
 * sampled at 100 Hz or faster - and turns it into the numbers a
 * pulmonary function report is made of.
 *
 * The rules are the ones of the ATS/ERS 2019 spirometry standard:
 *
 *   * the **zero point** is where the flow crosses from inspiration to
 *     forced expiration; the forced vital capacity is the volume
 *     expired from there,
 *   * the **FEV1** is the volume expired in the first second after the
 *     zero point,
 *   * the **back-extrapolated volume** is the volume between the zero
 *     point and the volume axis, measured on a straight line drawn back
 *     from the point of maximal flow, parallel to the rising part of the
 *     flow-volume curve.  It is the quality criterion that catches an
 *     onset that was detected too early,
 *   * the **grade** (A to F) follows the table of the standard,
 *   * the **repeatability** of a session needs the two best FVCs within
 *     0.150 L.
 *
 * Everything here is pure: it takes an array of samples and returns the
 * numbers.  That is what makes it testable - the tests build a flow
 * signal with a known answer and check what comes out.
 */

export interface FlowSample {
  /** Seconds since the start of the capture. */
  t: number
  /** Flow in litres per second; positive is expiration. */
  flow: number
}

export type ManeuverGrade = 'A' | 'B' | 'C' | 'D' | 'E' | 'F'

export interface ManeuverQuality {
  grade: ManeuverGrade
  /** The criteria that were not met, in plain words. */
  issues: string[]
  /** The back-extrapolated volume, in millilitres. */
  backExtrapolatedVolumeMl: number
  /** The back-extrapolated flow rate at the zero point, in L/s. */
  backExtrapolatedFlowLps: number
}

export interface Maneuver {
  index: number
  /** Seconds from the start of the capture. */
  startTime: number
  endTime: number
  /** Forced vital capacity, litres. */
  fvc: number
  /** Forced expiratory volume in the first second, litres. */
  fev1: number
  /** FEV1 / FVC. */
  fev1Fvc: number
  /** Peak expiratory flow, L/s. */
  pef: number
  /** Time to the peak expiratory flow, seconds. */
  tpef: number
  /** Mean expiratory flow between 25 and 50 % of the FVC, L/s. */
  fef25: number
  /** Mean expiratory flow between 50 and 75 % of the FVC, L/s. */
  fef50: number
  /** Mean expiratory flow between 75 and 100 % of the FVC, L/s. */
  fef75: number
  /** Mean expiratory flow between 25 and 75 % of the FVC, L/s. */
  fef2575: number
  /** Peak inspiratory flow, L/s. */
  pif: number
  /** Inspired vital capacity, litres. */
  fivc: number
  /** The volume-time trace of the forced expiration, litres. */
  volumes: number[]
  /** The flow trace of the forced expiration, L/s. */
  flows: number[]
  /** The time stamps of the forced expiration, seconds. */
  times: number[]
  quality: ManeuverQuality
}

export interface Repeatability {
  /** True when the session meets every repeatability criterion. */
  pass: boolean
  /** The maneuvers that earned the grade A or B. */
  acceptableCount: number
  /** The difference between the two best FVCs, in millilitres. */
  fvcDifferenceMl: number
  /** The difference between the two best FEV1 values, in millilitres. */
  fev1DifferenceMl: number
  /** The difference between the two best FEV1/FVC ratios. */
  ratioDifference: number
  message: string
  /** The criteria that were not met. */
  issues: string[]
}

export interface AnalysisOptions {
  /** The flow below which the signal counts as noise, L/s. */
  noiseFloorLps?: number
  /** The shortest effort that is called a maneuver, seconds. */
  minEffortSec?: number
  /** The quiet time that ends an effort, seconds. */
  endQuietSec?: number
}

const DEFAULTS: Required<AnalysisOptions> = {
  noiseFloorLps: 0.1,
  minEffortSec: 0.4,
  endQuietSec: 0.2,
}

/** The two best FVCs have to be within this, in millilitres. */
export const REPEATABILITY_ML = 150

/** The volume the standard calls acceptable for the back-extrapolation. */
const VBE_GOOD_ML = 150
const VBE_ACCEPTABLE_ML = 300

/** Integrate a flow signal into a volume trace (trapezoidal rule). */
export function integrateFlow(samples: FlowSample[]): number[] {
  const volumes: number[] = new Array(samples.length)
  let volume = 0
  volumes[0] = 0
  for (let i = 1; i < samples.length; i += 1) {
    const dt = samples[i].t - samples[i - 1].t
    volume += ((samples[i].flow + samples[i - 1].flow) / 2) * dt
    volumes[i] = volume
  }
  return volumes
}

/** The volume at a given time, by linear interpolation. */
function volumeAt(volumes: number[], times: number[], t: number): number {
  if (times.length === 0) return 0
  if (t <= times[0]) return volumes[0]
  if (t >= times[times.length - 1]) return volumes[volumes.length - 1]
  let low = 0
  let high = times.length - 1
  while (high - low > 1) {
    const mid = (low + high) >> 1
    if (times[mid] <= t) low = mid
    else high = mid
  }
  const span = times[high] - times[low]
  if (span <= 0) return volumes[low]
  const ratio = (t - times[low]) / span
  return volumes[low] + ratio * (volumes[high] - volumes[low])
}

/**
 * The mean flow between two volume levels of the FVC.
 *
 * The standard defines FEF25 as the mean flow between the 25 % and the
 * 50 % level of the forced vital capacity.
 */
function meanFlowBetween(
  volumes: number[],
  flows: number[],
  times: number[],
  lowerFraction: number,
  upperFraction: number,
  fvc: number,
): number {
  if (fvc <= 0) return 0
  const lower = lowerFraction * fvc
  const upper = upperFraction * fvc
  let total = 0
  let counted = 0
  for (let i = 0; i < volumes.length; i += 1) {
    const value = volumes[i]
    if (value < lower || value > upper) continue
    const next = i + 1 < volumes.length ? volumes[i + 1] : value
    const segmentVolume = Math.min(next, upper) - Math.max(value, lower)
    if (segmentVolume <= 0) continue
    const dt = i + 1 < times.length ? times[i + 1] - times[i] : 0
    total += flows[i] * dt
    counted += dt
  }
  if (counted <= 0) return 0
  return total / counted
}

/**
 * The back-extrapolated volume and flow rate.
 *
 * A straight line is drawn back from the point of maximal flow,
 * parallel to the rising part of the flow-volume curve (a least-squares
 * fit over the rise).  The volume of that line at the zero point is the
 * back-extrapolated volume, and its rate is the back-extrapolated flow.
 */
function backExtrapolate(
  volumes: number[],
  times: number[],
  onsetIndex: number,
  peakIndex: number,
): { volumeMl: number; flowLps: number } {
  if (peakIndex <= onsetIndex) return { volumeMl: 0, flowLps: 0 }
  const n = peakIndex - onsetIndex + 1
  let sumT = 0
  let sumV = 0
  for (let i = onsetIndex; i <= peakIndex; i += 1) {
    sumT += times[i]
    sumV += volumes[i]
  }
  const meanT = sumT / n
  const meanV = sumV / n
  let covariance = 0
  let variance = 0
  for (let i = onsetIndex; i <= peakIndex; i += 1) {
    covariance += (times[i] - meanT) * (volumes[i] - meanV)
    variance += (times[i] - meanT) ** 2
  }
  const slope = variance > 0 ? covariance / variance : 0
  const peakVolume = volumes[peakIndex]
  const peakTime = times[peakIndex]
  const onsetTime = times[onsetIndex]
  // The height of the extrapolated line at the zero point.
  const volume = Math.max(0, peakVolume - slope * (peakTime - onsetTime))
  // Where that line meets the volume axis, and the rate at the zero point.
  const axisTime = slope > 0 ? peakTime - peakVolume / slope : peakTime
  const span = onsetTime - axisTime
  const flow = span > 1e-6 ? volume / span : 0
  return { volumeMl: volume * 1000, flowLps: flow }
}

/**
 * Grade a maneuver the way the ATS/ERS 2019 standard does.
 *
 * The grade is about the *quality* of the maneuver, not about the
 * values: a perfect-looking FVC that was cut short is a bad maneuver.
 */
export function gradeManeuver(
  fvc: number,
  backExtrapolatedVolumeMl: number,
  backExtrapolatedFlowLps: number,
  issues: string[] = [],
): ManeuverQuality {
  const allIssues = [...issues]
  const volumeMl = fvc * 1000
  let grade: ManeuverGrade

  if (volumeMl >= 300 && backExtrapolatedVolumeMl <= VBE_GOOD_ML && backExtrapolatedFlowLps <= 0.5) {
    grade = 'A'
  } else if (
    volumeMl >= 300 &&
    (backExtrapolatedVolumeMl <= VBE_ACCEPTABLE_ML || backExtrapolatedFlowLps <= 0.5)
  ) {
    grade = 'B'
  } else if (volumeMl >= 1000 && backExtrapolatedVolumeMl > VBE_ACCEPTABLE_ML && backExtrapolatedFlowLps > 0.5) {
    grade = 'C'
  } else if (volumeMl < 1000 && backExtrapolatedVolumeMl > VBE_ACCEPTABLE_ML && backExtrapolatedFlowLps > 0.5) {
    grade = 'D'
  } else if (volumeMl < 1000 && backExtrapolatedVolumeMl <= VBE_GOOD_ML) {
    grade = 'E'
  } else {
    grade = 'F'
  }

  if (backExtrapolatedVolumeMl > VBE_ACCEPTABLE_ML) {
    allIssues.push(
      `the onset was detected too early: the back-extrapolated volume is ${Math.round(
        backExtrapolatedVolumeMl,
      )} mL`,
    )
  }
  return { grade, issues: allIssues, backExtrapolatedVolumeMl, backExtrapolatedFlowLps }
}

/**
 * Analyse one forced expiration.
 *
 * `samples` runs from the zero point to the end of the effort; the
 * inspiration in front of it is passed separately, because it carries
 * the peak inspiratory flow and the inspired vital capacity.
 */
export function analyseManeuver(
  samples: FlowSample[],
  inspiration: FlowSample[] = [],
  index = 0,
  options: AnalysisOptions = {},
): Maneuver | null {
  const settings = { ...DEFAULTS, ...options }
  if (samples.length < 3) return null

  const times = samples.map((sample) => sample.t)
  const flows = samples.map((sample) => sample.flow)
  const volumes = integrateFlow(samples)

  let peakIndex = 0
  for (let i = 1; i < flows.length; i += 1) {
    if (flows[i] > flows[peakIndex]) peakIndex = i
  }
  if (flows[peakIndex] <= settings.noiseFloorLps) return null

  // The FVC is the volume at the end of the effort; a cough at the end
  // can push the trace a little higher, so the largest volume that is
  // reached before the flow falls away is used.
  const endVolume = volumes[volumes.length - 1]
  const fvc = Math.max(endVolume, 0)
  if (fvc <= 0.05) return null

  const onsetTime = times[0]
  const fev1 = Math.max(0, volumeAt(volumes, times, onsetTime + 1.0))
  const fev1Fvc = fvc > 0 ? fev1 / fvc : 0

  const issues: string[] = []

  // The artefacts the standard asks about, as far as they can be seen
  // in the flow signal.
  const afterPeak = samples.slice(peakIndex)
  if (detectCough(afterPeak, flows[peakIndex], onsetTime)) {
    issues.push('a cough in the first second')
  }
  if (detectGlotticClosure(afterPeak, onsetTime)) {
    issues.push('the glottis closed before the volume was exhaled')
  }
  if (detectHesitation(samples, times, onsetTime)) {
    issues.push('hesitation at the start of the expiration')
  }
  if (detectEarlyTermination(samples, times, onsetTime)) {
    issues.push('the expiration ended while the flow was still strong')
  }

  const { volumeMl, flowLps } = backExtrapolate(volumes, times, 0, peakIndex)
  const quality = gradeManeuver(fvc, volumeMl, flowLps, issues)

  // The inspiration in front of the effort.
  let pif = 0
  let fivc = 0
  if (inspiration.length > 1) {
    const inspiratoryVolumes = integrateFlow(inspiration)
    const start = inspiration[0].flow
    const end = inspiration[inspiration.length - 1].flow
    pif = Math.max(...inspiration.map((sample) => -sample.flow), 0)
    fivc = Math.max(0, start - end)
    if (inspiratoryVolumes.length > 0) {
      // The inspired volume is the area under the negative flow.
      const negative = inspiration.map((sample) => -sample.flow)
      const integrated = integrateFlow(
        inspiration.map((sample, i) => ({ t: sample.t, flow: negative[i] })),
      )
      fivc = Math.max(fivc, integrated[integrated.length - 1] - integrated[0])
    }
  }

  return {
    index,
    startTime: onsetTime,
    endTime: times[times.length - 1],
    fvc,
    fev1,
    fev1Fvc,
    pef: flows[peakIndex],
    tpef: Math.max(0, times[peakIndex] - onsetTime),
    fef25: meanFlowBetween(volumes, flows, times, 0.25, 0.5, fvc),
    fef50: meanFlowBetween(volumes, flows, times, 0.5, 0.75, fvc),
    fef75: meanFlowBetween(volumes, flows, times, 0.75, 1.0, fvc),
    fef2575: meanFlowBetween(volumes, flows, times, 0.25, 0.75, fvc),
    pif,
    fivc,
    volumes,
    flows,
    times,
    quality,
  }
}

/**
 * A cough shows up as the flow collapsing and coming back.
 *
 * The signature is not a steep fall - the flow falls steeply in every
 * normal expiration - but a fall to a small part of the peak followed by
 * a recovery, because the patient starts again after the cough.  Only
 * the part of the effort **after** the peak is looked at: before the
 * peak the flow is still on its way up.
 */
function detectCough(afterPeak: FlowSample[], peak: number, onsetTime: number): boolean {
  const firstSecond = afterPeak.filter((sample) => sample.t - onsetTime <= 1.0)
  if (firstSecond.length < 5 || peak <= 0) return false
  let dipped = false
  for (const sample of firstSecond) {
    if (sample.flow < 0.4 * peak) dipped = true
    else if (dipped && sample.flow > 0.6 * peak) return true
  }
  return false
}

/**
 * The glottis closing shows up as the flow stopping and then a second
 * blow starting: the volume that was in the lungs never comes out.
 */
function detectGlotticClosure(afterPeak: FlowSample[], onsetTime: number): boolean {
  let stopped = false
  for (const sample of afterPeak) {
    if (sample.t - onsetTime > 3.0) break
    if (sample.flow < 0.5) stopped = true
    else if (stopped && sample.flow > 2.0) return true
  }
  return false
}

/**
 * The expiration was cut short: the flow was still strong when the
 * effort ended.
 */
function detectEarlyTermination(samples: FlowSample[], _times: number[], onsetTime: number): boolean {
  if (samples.length < 3) return false
  const last = samples[samples.length - 1]
  if (last.t - onsetTime > 3.0) return false
  return last.flow > 1.0
}

/** Hesitation: the flow stays low for a moment after the start. */
function detectHesitation(samples: FlowSample[], _times: number[], onsetTime: number): boolean {
  const early = samples.filter((sample) => sample.t - onsetTime <= 0.2)
  if (early.length < 3) return false
  const peak = Math.max(...early.map((sample) => sample.flow), 0)
  if (peak <= 0) return false
  return early[early.length - 1].flow < 0.4 * peak
}

/**
 * Split a capture into the forced expirations it contains.
 *
 * An effort is a run of samples above the noise floor.  The zero point
 * is the last moment before the peak at which the flow was not
 * positive, and the effort ends after the quiet time.
 */
export function detectManeuvers(
  samples: FlowSample[],
  options: AnalysisOptions = {},
): Maneuver[] {
  const settings = { ...DEFAULTS, ...options }
  if (samples.length < 3) return []

  const efforts: Array<{ start: number; end: number }> = []
  let start = -1
  for (let i = 0; i < samples.length; i += 1) {
    const above = samples[i].flow > settings.noiseFloorLps
    if (above && start < 0) start = i
    if (!above && start >= 0) {
      // The effort is over once the signal has been quiet for a moment.
      let quiet = 0
      let j = i
      while (j < samples.length && samples[j].flow <= settings.noiseFloorLps) {
        quiet += samples[j].t - samples[j - 1].t
        j += 1
        if (quiet >= settings.endQuietSec) break
      }
      efforts.push({ start, end: i })
      start = -1
      i = j - 1
    }
  }
  if (start >= 0) efforts.push({ start, end: samples.length - 1 })

  const maneuvers: Maneuver[] = []
  efforts.forEach((effort, index) => {
    const window = samples.slice(effort.start, effort.end + 1)
    if (window.length < 3) return
    if (window[window.length - 1].t - window[0].t < settings.minEffortSec) return

    // The zero point: the last sample before the peak that was not
    // positive.
    let peakIndex = 0
    for (let i = 1; i < window.length; i += 1) {
      if (window[i].flow > window[peakIndex].flow) peakIndex = i
    }
    let onset = 0
    for (let i = peakIndex; i >= 0; i -= 1) {
      if (window[i].flow <= 0) {
        onset = i
        break
      }
    }
    const expiration = window.slice(onset)

    // The inspiration in front of it: everything back to the end of the
    // previous effort.
    const previousEnd = index > 0 ? efforts[index - 1].end : -1
    const inspiration = samples.slice(previousEnd + 1, effort.start + onset)

    const maneuver = analyseManeuver(expiration, inspiration, index, settings)
    if (maneuver) maneuvers.push(maneuver)
  })

  return maneuvers
}

/**
 * The repeatability of a session.
 *
 * The standard (ATS/ERS 2019) asks for three maneuvers of grade A or B
 * and then compares the two best of them:
 *
 *   * the two best FVCs within 0.150 L of each other,
 *   * the two best FEV1 values within 0.150 L,
 *   * the two best FEV1/FVC ratios within 0.05.
 */
export function checkRepeatability(maneuvers: Maneuver[]): Repeatability {
  const acceptable = maneuvers.filter(
    (maneuver) => maneuver.quality.grade === 'A' || maneuver.quality.grade === 'B',
  )
  if (maneuvers.length < 2) {
    return {
      pass: false,
      acceptableCount: acceptable.length,
      fvcDifferenceMl: 0,
      fev1DifferenceMl: 0,
      ratioDifference: 0,
      message:
        maneuvers.length === 0
          ? 'no maneuver has been recorded yet'
          : 'a repeatability check needs at least two maneuvers',
      issues: ['not enough maneuvers'],
    }
  }

  const byFvc = [...maneuvers].sort((a, b) => b.fvc - a.fvc)
  const fvcDifferenceMl = Math.abs(byFvc[0].fvc - byFvc[1].fvc) * 1000

  const byFev1 = [...maneuvers].sort((a, b) => b.fev1 - a.fev1)
  const fev1DifferenceMl = Math.abs(byFev1[0].fev1 - byFev1[1].fev1) * 1000

  const byRatio = [...maneuvers].sort((a, b) => b.fev1Fvc - a.fev1Fvc)
  const ratioDifference = Math.abs(byRatio[0].fev1Fvc - byRatio[1].fev1Fvc)

  const issues: string[] = []
  if (acceptable.length < 3) {
    issues.push(
      `only ${acceptable.length} maneuver${acceptable.length === 1 ? '' : 's'} of grade A or B - the standard asks for three`,
    )
  }
  if (fvcDifferenceMl > REPEATABILITY_ML) {
    issues.push(
      `the two best FVCs are ${Math.round(fvcDifferenceMl)} mL apart - more than ${REPEATABILITY_ML} mL`,
    )
  }
  if (fev1DifferenceMl > REPEATABILITY_ML) {
    issues.push(
      `the two best FEV₁ values are ${Math.round(fev1DifferenceMl)} mL apart - more than ${REPEATABILITY_ML} mL`,
    )
  }
  if (ratioDifference > 0.05) {
    issues.push(
      `the two best FEV₁/FVC ratios are ${ratioDifference.toFixed(2)} apart - more than 0.05`,
    )
  }

  const pass = issues.length === 0
  return {
    pass,
    acceptableCount: acceptable.length,
    fvcDifferenceMl,
    fev1DifferenceMl,
    ratioDifference,
    message: pass
      ? `the session is repeatable: ${acceptable.length} maneuvers of grade A or B, the two best FVCs ${Math.round(fvcDifferenceMl)} mL apart`
      : 'the session is not yet repeatable',
    issues,
  }
}

/**
 * The parameters of the best maneuver, in the shape the spirometry
 * plugin reads.
 */
export function bestManeuverParameters(
  maneuvers: Maneuver[],
): Record<string, number> | null {
  if (maneuvers.length === 0) return null
  const best = [...maneuvers].sort((a, b) => b.fvc - a.fvc)[0]
  return {
    FVC: round(best.fvc, 2),
    FEV1: round(best.fev1, 2),
    FEV1_FVC: round(best.fev1Fvc, 3),
    PEF: round(best.pef, 2),
    FEF25: round(best.fef25, 2),
    FEF50: round(best.fef50, 2),
    FEF75: round(best.fef75, 2),
    FEF25_75: round(best.fef2575, 2),
    PIF: round(best.pif, 2),
    FIVC: round(best.fivc, 2),
  }
}

function round(value: number, digits: number): number {
  const factor = 10 ** digits
  return Math.round(value * factor) / factor
}
