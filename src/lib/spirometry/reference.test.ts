// Tests for the reference values of a spirometry result.
//
//     npm run test:frontend

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  referenceCitation,
  referenceReason,
  referenceRows,
  type ReferenceBlock,
} from './reference.ts'

/** The reference values of a man of 45 years and 175 cm, whose FEV1 of
 * 3.0 L is below the lower limit of normal. The numbers are the ones
 * of the GLI-2012 equations, checked against a second implementation of
 * the same published table. */
const available: ReferenceBlock = {
  available: true,
  equations: 'GLI-2012',
  citation:
    'Quanjer PH, Stanojevic S, Cole TJ, et al. Multi-ethnic reference values for spirometry for the 3-95-yr age range: the Global Lung Function 2012 equations. Eur Respir J. 2012;40(6):1324-43.',
  age_years: 45,
  sex: 'male',
  height_cm: 175,
  ethnicity: 'caucasian',
  values: {
    FEV1: {
      measured: 3.0,
      predicted: 3.937167,
      z_score: -1.844548,
      percent_predicted: 76.1969,
      lower_limit_of_normal: 3.104172,
      upper_limit_of_normal: 4.734367,
      unit: 'L',
      below_lower_limit_of_normal: true,
      above_upper_limit_of_normal: false,
    },
    FVC: {
      measured: 4.2,
      predicted: 4.937145,
      z_score: -1.1188,
      percent_predicted: 85.07,
      lower_limit_of_normal: 3.796,
      upper_limit_of_normal: 6.078,
      unit: 'L',
      below_lower_limit_of_normal: false,
      above_upper_limit_of_normal: false,
    },
    FEV1_FVC: {
      measured: 0.71,
      predicted: 0.800704,
      z_score: -1.425997,
      percent_predicted: 88.67,
      lower_limit_of_normal: 0.694657,
      upper_limit_of_normal: 0.890895,
      unit: 'ratio',
      below_lower_limit_of_normal: false,
      above_upper_limit_of_normal: false,
    },
  },
}

test('a row is made for every measured parameter', () => {
  const rows = referenceRows(available)
  assert.deepEqual(rows.map((row) => row.name), ['FVC', 'FEV1', 'FEV1_FVC'])
})

test('a volume is shown with its unit and the ratio as a percentage', () => {
  const rows = referenceRows(available)
  const fev1 = rows.find((row) => row.name === 'FEV1')
  assert.equal(fev1?.measured, '3.00 L')
  assert.equal(fev1?.predicted, '3.94 L')
  assert.equal(fev1?.lowerLimit, '3.10 L')
  assert.equal(fev1?.upperLimit, '4.73 L')

  const ratio = rows.find((row) => row.name === 'FEV1_FVC')
  assert.equal(ratio?.measured, '71.0 %')
  assert.equal(ratio?.predicted, '80.1 %')
})

test('the z-score and the percentage of the predicted value are shown', () => {
  const rows = referenceRows(available)
  const fev1 = rows.find((row) => row.name === 'FEV1')
  assert.equal(fev1?.zScore, '-1.84')
  assert.equal(fev1?.percentPredicted, '76.2 %')
})

test('a measurement below the lower limit of normal is marked', () => {
  const rows = referenceRows(available)
  const fev1 = rows.find((row) => row.name === 'FEV1')
  const fvc = rows.find((row) => row.name === 'FVC')
  assert.equal(fev1?.below, true)
  assert.equal(fev1?.above, false)
  assert.equal(fvc?.below, false)
})

test('a parameter that was not measured has no row', () => {
  // The FEF25-75 was not measured in this record: it has no reference
  // value, and a row of zeros would be a lie.
  const rows = referenceRows({
    ...available,
    values: { FEV1: available.values!.FEV1 },
  })
  assert.deepEqual(rows.map((row) => row.name), ['FEV1'])
})

test('without the equations there are no rows', () => {
  const missing: ReferenceBlock = {
    available: false,
    reason:
      'the reference equations need the age, sex, height of the patient, and the record does not hold them',
    citation: 'Quanjer PH et al. Eur Respir J. 2012;40(6):1324-43.',
  }
  assert.deepEqual(referenceRows(missing), [])
  assert.equal(
    referenceReason(missing),
    'the reference equations need the age, sex, height of the patient, and the record does not hold them',
  )
  assert.equal(referenceCitation(missing), '')
})

test('an old result without a reference block says nothing', () => {
  // A result from before the equations were wired in carries no block
  // at all.  The panel must not invent a reason for it.
  assert.deepEqual(referenceRows(null), [])
  assert.deepEqual(referenceRows(undefined), [])
  assert.equal(referenceReason(null), '')
  assert.equal(referenceReason(undefined), '')
})

test('the citation of the equations comes with the values', () => {
  assert.match(referenceCitation(available), /Quanjer/)
  assert.match(referenceCitation(available), /2012/)
})
