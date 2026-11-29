// Tests for the numbers the spirometry panels show.
//
//     npm run test:frontend

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  estimatesForMeasured,
  hiddenEstimateCount,
} from './values.ts'

const estimated = {
  FVC: 3.0,
  FEV1: 1.96,
  FEV1_FVC: 0.78,
  FEF25_75: 2.82,
  PEF: 6.55,
  FIVC: 2.9,
  FIF50: 3.6,
  MVV: 92.94,
  TLC: 4.75,
  RV: 1.25,
  DLCO: 7.1,
}

const measured = {
  FVC: 6.64,
  FEV1: 4.45,
  FEV1_FVC: 0.67,
  FEF25_75: 3.54,
  PEF: 7.2,
  FIVC: 5.66,
}

test('an estimate is only shown for a parameter that was measured', () => {
  const kept = estimatesForMeasured(estimated, measured)
  assert.deepEqual(Object.keys(kept).sort(), Object.keys(measured).sort())
  assert.equal(kept.FVC, 3.0)
})

test('the parameters that were never measured are left out', () => {
  // A maximum voluntary ventilation of 92 L/s is not an estimate of
  // anything: the model made the number up.
  const kept = estimatesForMeasured(estimated, measured)
  assert.equal('MVV' in kept, false)
  assert.equal('TLC' in kept, false)
  assert.equal('RV' in kept, false)
  assert.equal('DLCO' in kept, false)
})

test('the number of the estimates that were left out is known', () => {
  // Eleven estimates, six measured: five are hidden.
  assert.equal(hiddenEstimateCount(estimated, measured), 5)
})

test('an old result without measured values keeps every estimate', () => {
  // Nothing was measured - the result is from before the plugin
  // reported the measured values.  Hiding every estimate would leave
  // the reader with nothing.
  const kept = estimatesForMeasured(estimated, {})
  assert.equal(Object.keys(kept).length, Object.keys(estimated).length)
  assert.equal(hiddenEstimateCount(estimated, {}), 0)
})

test('an estimate that was not returned at all is not invented', () => {
  const kept = estimatesForMeasured({ FVC: 3.0 }, { FVC: 6.64, FEV1: 4.45 })
  assert.deepEqual(kept, { FVC: 3.0 })
  assert.equal(hiddenEstimateCount({ FVC: 3.0 }, { FVC: 6.64, FEV1: 4.45 }), 0)
})
