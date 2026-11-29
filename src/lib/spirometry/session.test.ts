// Tests for the session summary.
//
//     npm run test:frontend

import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { analyseManeuver, type FlowSample, type Maneuver } from '../spirometry/flow.ts'
import {
  buildSpirometryRecord,
  coachingLine,
  currentEffort,
  summariseSession,
  trailingQuiet,
  NOISE_FLOOR,
} from './session.ts'

const RATE = 100

/** A forced expiration with a known shape. */
function expiration(pef = 8, tau = 0.9): FlowSample[] {
  const samples: FlowSample[] = []
  const rise = 0.12
  for (let i = 0; i < 3000; i += 1) {
    const t = i / RATE
    const flow = t < rise ? (pef * t) / rise : pef * Math.exp(-(t - rise) / tau)
    samples.push({ t, flow })
    if (t > 0.2 && flow < 0.05) break
  }
  return samples
}

function maneuverOf(pef = 8, tau = 0.9): Maneuver {
  const maneuver = analyseManeuver(expiration(pef, tau))
  assert.ok(maneuver)
  return maneuver
}

describe('summariseSession', () => {
  it('takes the parameters from the best accepted maneuver', () => {
    const maneuvers = [maneuverOf(6), maneuverOf(9), maneuverOf(7)]
    const summary = summariseSession(maneuvers, [true, true, true])
    assert.ok(summary.best)
    assert.equal(summary.best.pef, 9)
    assert.ok(Math.abs(summary.parameters.FVC - summary.best.fvc) < 0.02)
    assert.ok(summary.parameters.FEV1 > 0)
    assert.equal(summary.maneuvers.length, 3)
  })

  it('leaves a rejected maneuver out of the result', () => {
    const maneuvers = [maneuverOf(6), maneuverOf(12)]
    const summary = summariseSession(maneuvers, [true, false])
    assert.equal(summary.best?.pef, 6)
    assert.equal(summary.maneuvers[1].accepted, false)
  })

  it('falls back to the best maneuver when everything was rejected', () => {
    const maneuvers = [maneuverOf(6), maneuverOf(12)]
    const summary = summariseSession(maneuvers, [false, false])
    assert.equal(summary.best?.pef, 12)
  })

  it('reports an empty session without pretending', () => {
    const summary = summariseSession([])
    assert.equal(summary.best, null)
    assert.equal(summary.grade, null)
    assert.deepEqual(summary.parameters, {})
    assert.equal(summary.repeatability.pass, false)
  })

  it('carries the loop of the best maneuver', () => {
    const summary = summariseSession([maneuverOf()])
    assert.ok(summary.flow_volume.volume_exp.length > 10)
    assert.equal(summary.flow_volume.volume_exp.length, summary.flow_volume.flow_exp.length)
    // The volume only grows while the patient is expiring.
    const volumes = summary.flow_volume.volume_exp
    for (let i = 1; i < volumes.length; i += 1) {
      assert.ok(volumes[i] >= volumes[i - 1] - 1e-9)
    }
  })
})

describe('buildSpirometryRecord', () => {
  it('holds the patient, the parameters and the quality of the session', () => {
    const summary = summariseSession([maneuverOf(), maneuverOf(7), maneuverOf(7.5)])
    const record = buildSpirometryRecord(summary, {
      age: 68,
      sex: 'M',
      height_cm: 172,
      weight_kg: 78,
    })
    assert.equal(record.age, 68)
    assert.equal(record.sex, 'M')
    const parameters = record.parameters as Record<string, number>
    assert.ok(parameters.FVC > 0)
    const quality = record.quality as Record<string, any>
    assert.ok(quality.grade)
    assert.ok(quality.repeatability)
    assert.equal((record.maneuvers as unknown[]).length, 3)
    assert.ok(String(record.note).includes('not clinically validated'))
  })

  it('works without any patient details', () => {
    const record = buildSpirometryRecord(summariseSession([maneuverOf()]), {})
    assert.equal(record.age, null)
    assert.ok(record.parameters)
  })
})

describe('the live coaching', () => {
  /** A quiet stretch followed by an expiration. */
  function session(): FlowSample[] {
    const samples: FlowSample[] = []
    for (let i = 0; i < 100; i += 1) {
      samples.push({ t: i / RATE, flow: 0 })
    }
    for (const sample of expiration(8, 0.25)) {
      samples.push({ t: 1 + sample.t, flow: sample.flow })
    }
    return samples
  }

  /**
   * The capture as it is seen while the patient is blowing: the first
   * `seconds` of the expiration after the quiet stretch.
   */
  function whileBlowing(samples: FlowSample[], seconds: number): FlowSample[] {
    const start = 100
    const end = Math.min(samples.length, start + Math.round(seconds * RATE))
    return samples.slice(0, end)
  }

  it('tells the technician to press start before anything else', () => {
    const line = coachingLine([], [], 0)
    assert.match(line, /Start/)
  })

  it('tells the patient to breathe in when the flow is negative', () => {
    const line = coachingLine([{ t: 0, flow: -2 }], [{ t: 0, flow: -2 }], 0)
    assert.match(line, /Breathe in/)
  })

  it('tells the patient to blow out hard in the first moment of the effort', () => {
    const samples = whileBlowing(session(), 0.1)
    const line = coachingLine(samples, currentEffort(samples), 0)
    assert.match(line, /hard and fast/)
  })

  it('keeps telling the patient to go on while the effort lasts', () => {
    const samples = whileBlowing(session(), 0.8)
    const line = coachingLine(samples, currentEffort(samples), 0)
    assert.match(line, /Keep going/)
  })

  it('asks for more efforts after the first one', () => {
    const samples = session()
    const line = coachingLine(samples, currentEffort(samples), 1)
    assert.match(line, /two more efforts/)
  })

  it('finds the effort that is running, not the whole session', () => {
    const samples = session()
    const effort = currentEffort(samples)
    // The quiet stretch before the blow is not part of the effort.
    assert.ok(effort.length > 0)
    assert.ok(effort[0].flow > NOISE_FLOOR)
    assert.ok(effort.length < samples.length)
  })

  it('stops the effort when the signal goes quiet again', () => {
    const samples = session()
    const last = samples[samples.length - 1].t
    const quiet: FlowSample[] = []
    for (let i = 0; i < 50; i += 1) {
      quiet.push({ t: last + 0.01 + i / RATE, flow: 0 })
    }
    const effort = currentEffort([...samples, ...quiet])
    // The quiet samples are not part of the effort any more.
    assert.ok(effort.every((sample) => sample.flow > NOISE_FLOOR))
    assert.ok(trailingQuiet([...samples, ...quiet]) > 0.4)
  })

  it('measures the quiet time at the end of the capture', () => {
    assert.equal(trailingQuiet([]), 0)
    // A capture that is nothing but noise has no active sample at all.
    const quiet: FlowSample[] = []
    for (let i = 0; i < 50; i += 1) {
      quiet.push({ t: i / RATE, flow: 0 })
    }
    assert.ok(trailingQuiet(quiet) > 0.4)
    assert.deepEqual(currentEffort(quiet), [])
  })
})
