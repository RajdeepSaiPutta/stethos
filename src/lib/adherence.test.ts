// Tests for what the frontend is allowed to say about the inhaler session.
//
//     npm run test:frontend
//
// The adherence model hears the sounds of an inhaler session and nothing
// else.  It cannot tell whether the patient inhaled the drug, so the
// app must not print "doses taken" as if it had.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  ADHERENCE_CAVEAT,
  ADHERENCE_RULE,
  adherenceCode,
  adherenceStatus,
  adherenceSummary,
} from './adherence.ts'

test('the rule says what the count is and what it is not', () => {
  assert.ok(ADHERENCE_RULE.includes('actuation'), ADHERENCE_RULE)
  assert.ok(ADHERENCE_RULE.includes('within 5 s'), ADHERENCE_RULE)
  assert.ok(ADHERENCE_RULE.includes('not a proof that the drug was inhaled'), ADHERENCE_RULE)
  // The rule itself must not say a dose was taken: that is the claim the
  // recording cannot carry, and the sentence that defines the count is
  // read on its own.
  assert.ok(!/dose counts as taken/i.test(ADHERENCE_RULE), ADHERENCE_RULE)
  assert.ok(ADHERENCE_RULE.includes('inhalation is counted'), ADHERENCE_RULE)
})

test('the caveat says that the model cannot tell', () => {
  assert.ok(ADHERENCE_CAVEAT.includes('cannot tell whether the drug was inhaled'), ADHERENCE_CAVEAT)
})

test('the sentence of the sidecar wins', () => {
  const text = adherenceStatus({
    adherence_status: 'An inhalation was heard after 3 of the 4 actuations.',
    doses_taken: 3,
    doses_detected: 4,
  })
  assert.ok(text.startsWith('An inhalation was heard after 3 of the 4'), text)
})

test('a session without an actuation says so, and does not say the patient forgot', () => {
  const text = adherenceStatus({ doses_taken: 0, doses_detected: 0 })
  assert.ok(text.includes('No actuation was heard'), text)
  assert.ok(!text.includes('not inhaled'), text)
  assert.ok(text.includes('cannot tell whether'), text)
})

test('an actuation without an inhalation does not claim that the drug was not inhaled', () => {
  const text = adherenceStatus({ doses_taken: 0, doses_detected: 2 })
  assert.ok(text.includes('no inhalation was heard after it'), text)
  assert.ok(
    text.includes('does not carry the fact that the drug was not inhaled'),
    text,
  )
  assert.ok(text.includes('cannot tell whether'), text)
})

test('the sentence never says that a dose was taken', () => {
  const text = adherenceStatus({ doses_taken: 2, doses_detected: 2 })
  assert.ok(!/dose (was |is )?taken/i.test(text), text)
  assert.ok(!text.includes('doses taken'), text)
})

test('the old machine token is read as what it really was', () => {
  assert.equal(adherenceCode({ adherence_status: 'dose_not_inhaled' }), 'no_inhalation_after_actuation')
  assert.equal(adherenceCode({ adherence_status: 'no_dose_detected' }), 'no_actuation_detected')
  assert.equal(adherenceCode({ adherence_status: 'dose_taken' }), 'inhalation_after_actuation')
})

test('an old token is never printed as the sentence', () => {
  const text = adherenceStatus({ adherence_status: 'dose_taken', doses_taken: 1, doses_detected: 1 })
  assert.ok(!text.includes('dose_taken'), text)
  assert.ok(text.includes('An inhalation was heard after 1 of the 1'), text)
})

test('the compact form counts the actuations with an inhalation after them', () => {
  assert.equal(
    adherenceSummary({ doses_taken: 3, doses_detected: 4 }),
    '3/4 actuations with an inhalation after them',
  )
})

test('the compact form of a session that was not measured says so', () => {
  assert.equal(adherenceSummary({}), 'session not measured')
})
