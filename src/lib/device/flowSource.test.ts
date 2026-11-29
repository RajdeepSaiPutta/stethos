// Tests for the acquisition layer: the flow file reader, the synthetic
// signal and the playback.
//
//     npm run test:frontend

import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  createReplaySource,
  demoSignal,
  parseFlowFile,
  toSidecarSettings,
  type FlowSample,
} from './flowSource.ts'
import { checkRepeatability, detectManeuvers } from '../spirometry/flow.ts'

describe('parseFlowFile', () => {
  it('reads a JSON file with a samples array', () => {
    const samples = parseFlowFile(
      JSON.stringify({
        samples: [
          { t: 0, flow: -1.5 },
          { t: 0.01, flow: 2.5 },
        ],
      }),
    )
    assert.equal(samples.length, 2)
    assert.equal(samples[0].flow, -1.5)
    assert.equal(samples[1].t, 0.01)
  })

  it('reads a JSON file with pairs', () => {
    const samples = parseFlowFile(JSON.stringify([[0, 1], [0.01, 2]]))
    assert.equal(samples.length, 2)
    assert.equal(samples[1].flow, 2)
  })

  it('reads a JSON file with time and flow names', () => {
    const samples = parseFlowFile(
      JSON.stringify({ data: [{ time: 0.5, flow: 3.25 }] }),
    )
    assert.equal(samples.length, 1)
    assert.equal(samples[0].t, 0.5)
    assert.equal(samples[0].flow, 3.25)
  })

  it('reads a CSV file with a header', () => {
    const samples = parseFlowFile('time,flow\n0.00,-1.5\n0.01,2.5\n')
    assert.equal(samples.length, 2)
    assert.equal(samples[0].flow, -1.5)
    assert.equal(samples[1].t, 0.01)
  })

  it('reads a CSV file without a header', () => {
    const samples = parseFlowFile('0.00,-1.5\n0.01,2.5\n')
    assert.equal(samples.length, 2)
    assert.equal(samples[1].flow, 2.5)
  })

  it('skips the lines that hold no numbers', () => {
    const samples = parseFlowFile('time,flow\n0.00,-1.5\nbroken\n0.01,2.5\n')
    assert.equal(samples.length, 2)
  })

  it('complains about a file it cannot read', () => {
    assert.throws(() => parseFlowFile(''), /empty/)
    assert.throws(() => parseFlowFile('{}'), /no flow samples/)
  })
})

describe('demoSignal', () => {
  it('has an inspiration and a forced expiration', () => {
    const samples = demoSignal(100)
    const flows = samples.map((sample) => sample.flow)
    assert.ok(Math.min(...flows) < -1, 'there is an inspiration')
    assert.ok(Math.max(...flows) > 5, 'there is an expiration')
    assert.ok(samples.length > 200, `only ${samples.length} samples`)
  })

  it('starts at zero and moves forward in time', () => {
    const samples = demoSignal(100)
    assert.equal(samples[0].t, 0)
    for (let i = 1; i < samples.length; i += 1) {
      assert.ok(samples[i].t > samples[i - 1].t, 'the time goes forward')
    }
  })

  it('plays three efforts that meet the repeatability rule', () => {
    // The repeatability rule of the ATS/ERS standard needs three
    // maneuvers of grade A or B.  A test signal with one effort could
    // never show it.
    const maneuvers = detectManeuvers(demoSignal(100))
    assert.equal(maneuvers.length, 3)
    for (const maneuver of maneuvers) {
      assert.equal(maneuver.quality.grade, 'A')
    }
    const repeatability = checkRepeatability(maneuvers)
    assert.equal(repeatability.pass, true)
    assert.equal(repeatability.acceptableCount, 3)
    assert.ok(repeatability.fvcDifferenceMl <= 150)
    assert.ok(repeatability.fev1DifferenceMl <= 150)
    assert.ok(repeatability.ratioDifference <= 0.05)
  })
})

describe('createReplaySource', () => {
  it('plays the samples back and then ends', async () => {
    const samples: FlowSample[] = [
      { t: 0, flow: -1 },
      { t: 0.01, flow: 1 },
      { t: 0.02, flow: 2 },
    ]
    const seen: FlowSample[] = []
    let ended = false
    const source = createReplaySource(samples, 'test', {
      onSample: (sample) => seen.push(sample),
      onEnd: () => {
        ended = true
      },
    })
    await source.start()
    await new Promise((resolve) => setTimeout(resolve, 120))
    assert.equal(seen.length, 3)
    assert.equal(ended, true)
  })

  it('can be stopped before the end', async () => {
    const samples: FlowSample[] = Array.from({ length: 50 }, (_, i) => ({
      t: i * 0.01,
      flow: i,
    }))
    const seen: FlowSample[] = []
    const source = createReplaySource(samples, 'test', {
      onSample: (sample) => seen.push(sample),
    })
    await source.start()
    await new Promise((resolve) => setTimeout(resolve, 30))
    await source.stop()
    const count = seen.length
    await new Promise((resolve) => setTimeout(resolve, 60))
    assert.equal(seen.length, count, 'nothing arrives after the stop')
  })
})

describe('toSidecarSettings', () => {
  it('uses the spelling the sidecar expects', () => {
    const payload = toSidecarSettings({
      port: '/dev/ttyUSB0',
      baud: 115200,
      column: 1,
      pattern: null,
      scale: 0.001,
      sample_rate: 100,
    })
    assert.equal(payload.port, '/dev/ttyUSB0')
    assert.equal(payload.baud, 115200)
    assert.equal(payload.column, 1)
    assert.equal(payload.scale, 0.001)
    assert.equal(payload.sample_rate, 100)
  })
})
