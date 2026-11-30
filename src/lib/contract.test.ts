import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { describe, it } from 'node:test'

import { observationsFromResult } from './records.ts'

/**
 * The contract between the app and the sidecar (W2-14).
 *
 * The fixture is a **real** answer of the sidecar, captured for a
 * spirometry record. The Python test
 * (`python/tests/test_sidecar_contract.py`) runs the sidecar and
 * asserts that it answers with the same keys, so the two sides cannot
 * drift apart without the suite noticing.
 */
const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/sidecar_spirometry.json', import.meta.url), 'utf-8'),
)

describe('the answer of the sidecar', () => {
  it('carries the envelope the app reads', () => {
    assert.equal(fixture.modality, 'spirometry')
    assert.equal(fixture.success, true)
    assert.equal(typeof fixture.results, 'object')
    assert.equal(typeof fixture.metadata, 'object')
    assert.equal(typeof fixture.inference_time_ms, 'number')
    assert.equal(fixture.error, null)
  })

  it('turns the measured values into observations', () => {
    const observations = observationsFromResult('spirometry', fixture, 'P-1')
    const byCode = new Map(observations.map((o) => [o.code, o]))

    // The FVC, the FEV1, the ratio and the peak flow - measured, with
    // their units, and the ratio as the percentage the standard reports.
    assert.equal(byCode.get('19900-8')?.value, 2.9000000953674316)
    assert.equal(byCode.get('19900-8')?.unit, 'L')
    assert.equal(byCode.get('19900-8')?.measured, true)
    assert.equal(byCode.get('19905-7')?.value, 1.7000000476837158)
    assert.equal(byCode.get('19905-7')?.unit, 'L')
    assert.equal(byCode.get('19898-4')?.value, 58.62069129943848)
    assert.equal(byCode.get('19898-4')?.unit, '%')
    assert.equal(byCode.get('19916-4')?.value, 8.5)
    assert.equal(byCode.get('19916-4')?.unit, 'L/s')
  })

  it('does not turn the estimate of the model into a measurement', () => {
    const observations = observationsFromResult('spirometry', fixture, 'P-1')
    const values = observations.map((observation) => observation.value)

    // The model estimated an MVV of 88 L/s and a DLCO of 17: neither
    // was measured by the spirometer, and neither may enter the record
    // as a measurement of the patient.
    assert.ok(!values.includes(fixture.results.predicted_values.MVV))
    assert.ok(!values.includes(fixture.results.predicted_values.DLCO))
    assert.ok(!values.includes(fixture.results.predicted_values.FVC))
    assert.ok(
      observations.every((observation) => observation.measured === true),
      'every observation of a spirometry result is a measurement',
    )
  })

  it('leaves a parameter that was not measured absent', () => {
    const observations = observationsFromResult('spirometry', fixture, 'P-1')
    const codes = observations.map((observation) => observation.code)
    // The FEF was not measured in this record: it is absent, not a zero.
    assert.ok(!codes.includes('19914-9'))
    assert.ok(observations.every((observation) => observation.value !== 0))
  })

  it('writes nothing without a patient', () => {
    assert.deepEqual(observationsFromResult('spirometry', fixture, ''), [])
  })
})
