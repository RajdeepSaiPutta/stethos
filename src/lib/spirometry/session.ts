/**
 * What a finished session comes down to.
 *
 * The live session collects a number of forced expirations; some of
 * them the technician accepts and some they reject (a cough, a false
 * start, an effort that was cut short).  This module turns the accepted
 * maneuvers into the record that the spirometry plugin reads.
 */

import {
  bestManeuverParameters,
  checkRepeatability,
  type Maneuver,
  type ManeuverGrade,
  type Repeatability,
} from './flow.ts'

export interface ManeuverRecord {
  index: number
  fvc: number
  fev1: number
  fev1_fvc: number
  pef: number
  fef25: number
  fef50: number
  fef75: number
  fef25_75: number
  pif: number
  fivc: number
  grade: ManeuverGrade
  issues: string[]
  accepted: boolean
  back_extrapolated_volume_ml: number
}

export interface SessionSummary {
  /** The parameters of the best accepted maneuver. */
  parameters: Record<string, number>
  /** Every maneuver of the session, accepted or not. */
  maneuvers: ManeuverRecord[]
  /** The best accepted maneuver. */
  best: Maneuver | null
  /** The grade of the best accepted maneuver. */
  grade: ManeuverGrade | null
  repeatability: Repeatability
  /** The flow-volume loop of the best accepted maneuver. */
  flow_volume: {
    volume_exp: number[]
    flow_exp: number[]
    volume_insp: number[]
    flow_insp: number[]
  }
}

export interface PatientInfo {
  age?: number
  sex?: string
  height_cm?: number
  weight_kg?: number
}

/** One line of the record, for the plugin and for the exported file. */
function toRecord(maneuver: Maneuver, accepted: boolean): ManeuverRecord {
  return {
    index: maneuver.index,
    fvc: round(maneuver.fvc, 3),
    fev1: round(maneuver.fev1, 3),
    fev1_fvc: round(maneuver.fev1Fvc, 3),
    pef: round(maneuver.pef, 2),
    fef25: round(maneuver.fef25, 2),
    fef50: round(maneuver.fef50, 2),
    fef75: round(maneuver.fef75, 2),
    fef25_75: round(maneuver.fef2575, 2),
    pif: round(maneuver.pif, 2),
    fivc: round(maneuver.fivc, 3),
    grade: maneuver.quality.grade,
    issues: maneuver.quality.issues,
    accepted,
    back_extrapolated_volume_ml: Math.round(maneuver.quality.backExtrapolatedVolumeMl),
  }
}

/**
 * Summarise the session.
 *
 * `accepted` says, for every maneuver, whether the technician kept it.
 * The best maneuver is the accepted one with the largest FVC; when
 * nothing was accepted the best of all is used, so that a session is
 * never silently empty.
 */
export function summariseSession(
  maneuvers: Maneuver[],
  accepted: boolean[] = maneuvers.map(() => true),
): SessionSummary {
  const records = maneuvers.map((maneuver, index) => toRecord(maneuver, accepted[index] !== false))

  const acceptedManeuvers = maneuvers.filter((_, index) => accepted[index] !== false)
  const pool = acceptedManeuvers.length ? acceptedManeuvers : maneuvers
  const best = pool.length
    ? [...pool].sort((a, b) => b.fvc - a.fvc)[0]
    : null

  const parameters = best ? bestManeuverParameters([best]) ?? {} : {}
  const repeatability = checkRepeatability(acceptedManeuvers.length ? acceptedManeuvers : maneuvers)

  return {
    parameters,
    maneuvers: records,
    best,
    grade: best ? best.quality.grade : null,
    repeatability,
    flow_volume: {
      volume_exp: best ? best.volumes.map((value) => round(value, 4)) : [],
      flow_exp: best ? best.flows.map((value) => round(value, 3)) : [],
      volume_insp: [],
      flow_insp: [],
    },
  }
}

/**
 * The record the spirometry plugin reads.
 *
 * It carries the measured parameters, the loop and the quality of the
 * session, so that the report can show how the numbers came about.
 */
export function buildSpirometryRecord(
  summary: SessionSummary,
  patient: PatientInfo,
  extra: { date?: string; source?: string; device?: string | null } = {},
): Record<string, unknown> {
  const date = extra.date ?? new Date().toISOString().split('T')[0]
  return {
    date,
    age: patient.age ?? null,
    sex: patient.sex ?? null,
    height_cm: patient.height_cm ?? null,
    weight_kg: patient.weight_kg ?? null,
    parameters: summary.parameters,
    flow_volume: summary.flow_volume,
    quality: {
      grade: summary.grade,
      repeatability: {
        pass: summary.repeatability.pass,
        acceptable_maneuvers: summary.repeatability.acceptableCount,
        fvc_difference_ml: Math.round(summary.repeatability.fvcDifferenceMl),
        fev1_difference_ml: Math.round(summary.repeatability.fev1DifferenceMl),
        ratio_difference: round(summary.repeatability.ratioDifference, 3),
        issues: summary.repeatability.issues,
      },
    },
    maneuvers: summary.maneuvers,
    source: extra.source ?? null,
    device: extra.device ?? null,
    // The interpretation that comes back is a model that was trained on
    // synthetic traces; the record says so, so that nothing in the
    // report can be mistaken for a clinical finding.
    note:
      'Measured with the stethos live spirometry session. The obstruction pattern and the predicted values come from a model trained on synthetic pulmonary function traces and are not clinically validated.',
  }
}

function round(value: number, digits: number): number {
  const factor = 10 ** digits
  return Math.round(value * factor) / factor
}
