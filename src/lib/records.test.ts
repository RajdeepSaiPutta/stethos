import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  observationsFromResult,
  seriesFor,
  timelineHasContent,
  type StoredObservation,
} from './records.ts'

const SPIROMETRY_RESULT = {
  success: true,
  results: {
    pattern: 'Obstructive',
    gold_stage: 'GOLD 2 (Moderate)',
    fev1_fvc_ratio: 0.67,
    measured_values: {
      FVC: 6.64,
      FEV1: 4.45,
      FEV1_FVC: 0.67,
      PEF: 7.2,
      FEF25_75: 3.54,
    },
    predicted_values: {
      FVC: 5.1,
      FEV1: 3.2,
      MVV: 92.94,
    },
  },
}

test('the measured values of a spirometry result become observations', () => {
  const observations = observationsFromResult('spirometry', SPIROMETRY_RESULT, 'P-1')
  const byCode = new Map(observations.map((o) => [o.code, o]))

  assert.equal(byCode.get('19900-8')?.value, 6.64)
  assert.equal(byCode.get('19900-8')?.unit, 'L')
  assert.equal(byCode.get('19905-7')?.value, 4.45)
  assert.equal(byCode.get('19916-4')?.value, 7.2)
  assert.equal(byCode.get('19916-4')?.unit, 'L/s')
})

test('the ratio is stored as the percentage the standard reports', () => {
  const observations = observationsFromResult('spirometry', SPIROMETRY_RESULT, 'P-1')
  const ratio = observations.find((o) => o.code === '19898-4')
  assert.equal(ratio?.value, 67)
  assert.equal(ratio?.unit, '%')
})

test('the estimate of the model is not a measurement and is not recorded as one', () => {
  const observations = observationsFromResult('spirometry', SPIROMETRY_RESULT, 'P-1')
  // The estimate of the model (FVC 5.1, MVV 92.94) is nowhere.
  assert.ok(!observations.some((o) => o.value === 5.1))
  assert.ok(!observations.some((o) => o.value === 92.94))
  // And what is recorded was measured.
  assert.ok(observations.every((o) => o.measured === true))
})

test('a parameter that was not measured is absent and not a zero', () => {
  const observations = observationsFromResult(
    'spirometry',
    { success: true, results: { measured_values: { FVC: 3.2 } } },
    'P-1',
  )
  assert.equal(observations.length, 1)
  assert.equal(observations[0].code, '19900-8')
  assert.ok(!observations.some((o) => o.value === 0))
})

test('the CT indices are estimates: they are thresholded inside a predicted mask', () => {
  const observations = observationsFromResult(
    'ct_quant',
    {
      success: true,
      results: {
        lung_volume_ml: 5010,
        lav_percent: 4.2,
        gg_percent: 7.8,
        mean_hu: -814,
      },
    },
    'P-1',
  )
  assert.equal(observations.length, 4)
  assert.ok(observations.every((o) => o.measured === false))
  const volume = observations.find((o) => o.code === 'ct-quant-lung-volume-ml')
  assert.equal(volume?.value, 5010)
  assert.equal(volume?.unit, 'mL')
})

test('nothing is recorded without a patient', () => {
  assert.deepEqual(observationsFromResult('spirometry', SPIROMETRY_RESULT, ''), [])
})

test('the timeline reads from the front to the back', () => {
  const observations: StoredObservation[] = [
    {
      id: '1',
      patient_id: 'P-1',
      code: '19905-7',
      value: 4.4,
      unit: 'L',
      measured: true,
      observed_at: '2026-01-01T09:00:00+00:00',
    },
    {
      id: '2',
      patient_id: 'P-1',
      code: '19905-7',
      value: 4.1,
      unit: 'L',
      measured: true,
      observed_at: '2026-04-01T09:00:00+00:00',
    },
    {
      id: '3',
      patient_id: 'P-1',
      code: '19905-7',
      value: 3.9,
      unit: 'L',
      measured: false,
      observed_at: '2026-04-01T09:00:00+00:00',
    },
  ]

  const measured = seriesFor(observations, '19905-7')
  assert.deepEqual(
    measured.map((point) => point.value),
    [4.4, 4.1],
  )

  const everything = seriesFor(observations, '19905-7', false)
  assert.equal(everything.length, 3)
})

/* ------------------------------------------------------------------ */
/* The record, and what counts as something in it                       */
/* ------------------------------------------------------------------ */

const EMPTY_TIMELINE = {
  patient: { patient_id: 'P-1' },
  studies: [],
  observations: [],
  reports: [],
  care_plans: [],
}

test('a record with a plan is not an empty record', () => {
  // A patient with a care plan and no examination yet is not a patient
  // with nothing recorded: the plan is in the record, and a panel that
  // said "nothing recorded" would hide the plan the clinician wrote.
  assert.equal(
    timelineHasContent({
      ...EMPTY_TIMELINE,
      care_plans: [
        {
          id: 'plan-1',
          patient_id: 'P-1',
          intent: 'Review in eight weeks.',
          status: 'active',
        },
      ],
    }),
    true,
  )
})

test('a record with an examination is not an empty record', () => {
  assert.equal(
    timelineHasContent({
      ...EMPTY_TIMELINE,
      studies: [{ id: 's-1', patient_id: 'P-1', modality: 'spirometry' } as any],
    }),
    true,
  )
})

test('a record with nothing in it is empty', () => {
  assert.equal(timelineHasContent(EMPTY_TIMELINE as any), false)
})

test('a record that was never read is not content', () => {
  // The timeline of a patient the store did not answer for is null, and
  // null must not be read as "there is something here".
  assert.equal(timelineHasContent(null), false)
  assert.equal(timelineHasContent(undefined), false)
})

test('a timeline without the optional plan list still counts its examinations', () => {
  const { care_plans: _dropped, ...withoutPlans } = EMPTY_TIMELINE
  assert.equal(timelineHasContent(withoutPlans as any), false)
  assert.equal(
    timelineHasContent({
      ...withoutPlans,
      observations: [{ code: '19905-7', value: 1.9 } as any],
    }),
    true,
  )
})

test('a record with a clinical score is not an empty record', () => {
  // A score is derived, not measured, but it is still part of the
  // record: a patient with a score and nothing else has something to
  // show, and the empty state must not hide it.
  assert.equal(
    timelineHasContent({
      ...EMPTY_TIMELINE,
      clinical_scores: [
        {
          id: 'score-1',
          patient_id: 'P-1',
          score_id: 'curb65',
          name: 'CURB-65',
          inputs: {},
          result: {},
        },
      ],
    }),
    true,
  )
})
