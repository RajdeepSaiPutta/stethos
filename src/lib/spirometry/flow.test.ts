// Tests for the spirometry flow analysis.
//
// The signals are built from a known flow function and integrated
// independently (a fine Simpson rule), so the test checks the
// implementation against the mathematics and not against itself.

import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  analyseManeuver,
  bestManeuverParameters,
  checkRepeatability,
  detectManeuvers,
  integrateFlow,
  type FlowSample,
  type Maneuver,
} from './flow.ts'

const RATE = 100 // Hz

interface ExpirationOptions {
  pef?: number
  tau?: number
  rise?: number
  pif?: number
  inspiration?: number
  coughAt?: number
}

interface Built {
  samples: FlowSample[]
  onset: number
  /** The volume of the expiration, computed independently. */
  expectedFvc: number
  expectedFev1: number
  expiration: FlowSample[]
}

/**
 * A forced expiration: the flow rises to the peak in `rise` seconds and
 * then falls off exponentially with the time constant `tau`.
 */
function buildExpiration(options: ExpirationOptions = {}): Built {
  const pef = options.pef ?? 8.0
  const tau = options.tau ?? 0.9
  const rise = options.rise ?? 0.12
  const pif = options.pif ?? 6.0
  const inspirationLength = options.inspiration ?? 1.4
  const coughAt = options.coughAt

  const samples: FlowSample[] = []
  const dt = 1 / RATE

  // The inspiration in front of the effort.
  for (let t = 0; t < inspirationLength; t += dt) {
    const shape = Math.sin((Math.PI * t) / inspirationLength)
    samples.push({ t, flow: -pif * shape })
  }

  // A short pause.
  samples.push({ t: inspirationLength, flow: 0 })

  const onset = inspirationLength + dt
  const flowAt = (t: number): number => {
    if (t < rise) return (pef * t) / rise
    return pef * Math.exp(-(t - rise) / tau)
  }

  let t = onset
  for (let i = 0; i < 4000; i += 1) {
    const elapsed = t - onset
    let flow = flowAt(elapsed)
    if (coughAt !== undefined && elapsed >= coughAt && elapsed < coughAt + 0.08) {
      // A cough: the flow collapses for a moment.
      flow *= 0.15
    }
    samples.push({ t, flow })
    t += dt
    if (elapsed > 0.2 && flow < 0.05) break
  }

  const expiration = samples.filter((sample) => sample.t >= onset)

  // The independent integration: Simpson's rule over a very fine grid.
  const integrate = (from: number, to: number): number => {
    const steps = 20000
    const step = (to - from) / steps
    let total = 0
    for (let i = 0; i < steps; i += 1) {
      const a = from + i * step
      const b = a + step
      const c = a + step / 2
      total += (step / 6) * (flowAt(a - onset) + 4 * flowAt(c - onset) + flowAt(b - onset))
    }
    return total
  }
  const expectedFvc = integrate(0, 12)
  const expectedFev1 = integrate(0, 1)

  return { samples, onset, expectedFvc, expectedFev1, expiration }
}

describe('integrateFlow', () => {
  it('integrates a constant flow', () => {
    const samples = [0, 1, 2, 3].map((t) => ({ t, flow: 2 }))
    const volumes = integrateFlow(samples)
    assert.equal(volumes.length, 4)
    assert.ok(Math.abs(volumes[3] - 6) < 1e-9)
  })

  it('integrates an expiration of a known area', () => {
    const built = buildExpiration()
    const volumes = integrateFlow(built.expiration)
    const integrated = volumes[volumes.length - 1]
    // The trapezoidal rule at 100 Hz has to agree with Simpson's rule.
    assert.ok(
      Math.abs(integrated - built.expectedFvc) / built.expectedFvc < 1e-3,
      `trapezoid ${integrated} vs simpson ${built.expectedFvc}`,
    )
  })
})

describe('analyseManeuver', () => {
  it('finds the FVC, the FEV1 and the ratio of a clean expiration', () => {
    const built = buildExpiration()
    const maneuver = analyseManeuver(built.expiration)
    assert.ok(maneuver)
    assert.ok(
      Math.abs(maneuver.fvc - built.expectedFvc) / built.expectedFvc < 0.01,
      `fvc ${maneuver.fvc} vs ${built.expectedFvc}`,
    )
    assert.ok(
      Math.abs(maneuver.fev1 - built.expectedFev1) / built.expectedFev1 < 0.01,
      `fev1 ${maneuver.fev1} vs ${built.expectedFev1}`,
    )
    assert.ok(Math.abs(maneuver.fev1Fvc - maneuver.fev1 / maneuver.fvc) < 1e-9)
    assert.ok(Math.abs(maneuver.pef - 8.0) < 0.05, `pef ${maneuver.pef}`)
    assert.ok(maneuver.tpef >= 0 && maneuver.tpef < 0.3, `tpef ${maneuver.tpef}`)
  })

  it('grades a clean maneuver A and reports no issue', () => {
    const built = buildExpiration()
    const maneuver = analyseManeuver(built.expiration)
    assert.ok(maneuver)
    assert.equal(maneuver.quality.grade, 'A')
    assert.deepEqual(maneuver.quality.issues, [])
    assert.ok(maneuver.quality.backExtrapolatedVolumeMl < 150)
  })

  it('notices a cough in the first second', () => {
    const built = buildExpiration({ coughAt: 0.3 })
    const maneuver = analyseManeuver(built.expiration)
    assert.ok(maneuver)
    assert.ok(
      maneuver.quality.issues.some((issue) => issue.includes('cough')),
      `issues: ${maneuver.quality.issues.join(', ')}`,
    )
  })

  it('reads the peak inspiratory flow and the inspired volume', () => {
    const built = buildExpiration({ pif: 6.0 })
    const inspiration = built.samples.filter((sample) => sample.t < built.onset)
    const maneuver = analyseManeuver(built.expiration, inspiration)
    assert.ok(maneuver)
    assert.ok(Math.abs(maneuver.pif - 6.0) < 0.1, `pif ${maneuver.pif}`)
    assert.ok(maneuver.fivc > 0.5, `fivc ${maneuver.fivc}`)
  })

  it('refuses a signal that is not an expiration', () => {
    const samples = [0, 1, 2, 3, 4].map((t) => ({ t, flow: 0.01 }))
    assert.equal(analyseManeuver(samples), null)
  })
})

describe('detectManeuvers', () => {
  it('finds every expiration in a capture', () => {
    const first = buildExpiration()
    const second = buildExpiration({ pef: 7.0 })
    const third = buildExpiration({ pef: 9.0 })
    const samples = [
      ...first.samples,
      ...second.samples.map((sample) => ({ t: sample.t + 20, flow: sample.flow })),
      ...third.samples.map((sample) => ({ t: sample.t + 40, flow: sample.flow })),
    ]
    const maneuvers = detectManeuvers(samples)
    assert.equal(maneuvers.length, 3, `found ${maneuvers.length}`)
    assert.ok(maneuvers[2].pef > maneuvers[0].pef, 'the third effort is the strongest')
  })

  it('finds nothing in a quiet signal', () => {
    const samples = Array.from({ length: 500 }, (_, i) => ({ t: i / RATE, flow: 0.02 }))
    assert.deepEqual(detectManeuvers(samples), [])
  })
})

describe('checkRepeatability', () => {
  const maneuver = (fvc: number, fev1: number, grade: 'A' | 'B' | 'C' = 'A'): Maneuver =>
    ({
      index: 0,
      startTime: 0,
      endTime: 1,
      fvc,
      fev1,
      fev1Fvc: fev1 / fvc,
      pef: 8,
      tpef: 0.1,
      fef25: 6,
      fef50: 4,
      fef75: 2,
      fef2575: 5,
      pif: 6,
      fivc: 3,
      volumes: [],
      flows: [],
      times: [],
      quality: { grade, issues: [], backExtrapolatedVolumeMl: 50, backExtrapolatedFlowLps: 0.2 },
    }) as Maneuver

  it('accepts a session of three good maneuvers', () => {
    const result = checkRepeatability([
      maneuver(3.0, 2.2),
      maneuver(3.1, 2.25),
      maneuver(3.05, 2.23),
    ])
    assert.equal(result.pass, true)
    assert.equal(result.acceptableCount, 3)
    assert.ok(Math.abs(result.fvcDifferenceMl - 50) < 1e-6)
    assert.ok(result.ratioDifference < 0.05)
  })

  it('accepts two FVCs that are within 150 mL but needs three maneuvers', () => {
    const result = checkRepeatability([maneuver(3.0, 2.2), maneuver(3.1, 2.25)])
    assert.equal(result.pass, false)
    assert.ok(result.issues.some((issue) => issue.includes('three')))
    assert.ok(Math.abs(result.fvcDifferenceMl - 100) < 1e-6)
  })

  it('rejects two FVCs that are further apart', () => {
    const result = checkRepeatability([
      maneuver(3.0, 2.2),
      maneuver(3.4, 2.3),
      maneuver(3.05, 2.23),
    ])
    assert.equal(result.pass, false)
    assert.ok(result.fvcDifferenceMl > 150)
    assert.ok(result.issues.some((issue) => issue.includes('FVCs')))
  })

  it('rejects two ratios that are further apart', () => {
    const result = checkRepeatability([
      maneuver(3.0, 2.7),
      maneuver(3.02, 2.1),
      maneuver(3.01, 2.5),
    ])
    assert.equal(result.pass, false)
    assert.ok(result.ratioDifference > 0.05)
  })

  it('counts only the maneuvers of grade A or B', () => {
    const result = checkRepeatability([
      maneuver(3.0, 2.2, 'A'),
      maneuver(3.1, 2.25, 'B'),
      maneuver(3.05, 2.23, 'C'),
    ])
    assert.equal(result.acceptableCount, 2)
    assert.equal(result.pass, false)
  })

  it('needs at least two maneuvers', () => {
    assert.equal(checkRepeatability([maneuver(3.0, 2.2)]).pass, false)
    assert.equal(checkRepeatability([]).pass, false)
  })
})

describe('bestManeuverParameters', () => {
  it('returns the parameters of the best maneuver', () => {
    const built = buildExpiration()
    const maneuver = analyseManeuver(built.expiration)
    assert.ok(maneuver)
    const parameters = bestManeuverParameters([maneuver])
    assert.ok(parameters)
    assert.ok(Math.abs(parameters.FVC - maneuver.fvc) < 0.01)
    assert.ok(Math.abs(parameters.FEV1 - maneuver.fev1) < 0.01)
    assert.ok(parameters.PEF > 0)
    assert.equal(bestManeuverParameters([]), null)
  })
})
