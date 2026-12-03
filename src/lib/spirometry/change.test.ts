// Tests for the change of a spirometry result.
//
//     npm run test:frontend

import { test } from 'node:test'
import assert from 'node:assert/strict'

import { changeSentence, changeSummary, type ChangeBlock } from './change.ts'

const fallen: ChangeBlock = {
  fev1q_current: 3.1,
  fev1q_previous: 3.4,
  fev1q_change: -0.3,
  change_l: -0.3,
  change_percent: -17.647,
  direction: 'fell',
  citation: 'Stanojevic S, et al. Eur Respir J. 2022;60(1):2101499.',
}

test('the change is shown with its numbers', () => {
  const summary = changeSummary(fallen)
  assert.ok(summary)
  assert.equal(summary.direction, 'fell')
  assert.equal(summary.litres, '−0.30 L')
  assert.equal(summary.percent, '−17.6 %')
  assert.equal(summary.fev1q, '3.40 → 3.10')
  assert.match(summary.citation, /ERS\/ATS|Eur Respir J/)
})

test('a first visit has no change', () => {
  // The sidecar answers with the direction "null" and no numbers.
  assert.equal(changeSummary({ direction: null, change_l: null }), null)
  // And an answer without a block at all (an old result) has none.
  assert.equal(changeSummary(null), null)
  assert.equal(changeSummary(undefined), null)
})

test('a change without a number is not a change of zero', () => {
  assert.equal(changeSummary({ direction: 'fell', change_l: null }), null)
  assert.equal(changeSummary({ direction: 'fell' }), null)
})

test('a change of zero is a change', () => {
  const summary = changeSummary({
    direction: 'unchanged',
    change_l: 0,
    change_percent: 0,
    fev1q_current: 3.4,
    fev1q_previous: 3.4,
  })
  assert.ok(summary)
  assert.equal(summary.direction, 'unchanged')
  assert.equal(summary.litres, '+0.00 L')
  assert.equal(summary.fev1q, '3.40 → 3.40')
})

test('the sentence says what happened', () => {
  const summary = changeSummary(fallen)
  assert.ok(summary)
  assert.equal(
    changeSentence(summary),
    'The FEV1 fell by 0.30 L (17.6 %) since the last measured visit.',
  )
  const risen = changeSummary({ ...fallen, direction: 'rose', change_l: 0.2, change_percent: 11.76 })
  assert.ok(risen)
  assert.equal(
    changeSentence(risen),
    'The FEV1 rose by 0.20 L (11.8 %) since the last measured visit.',
  )
})
