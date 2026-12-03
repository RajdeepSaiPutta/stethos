// Tests for the badge that says how peaked the output distribution is.
//
//     npm run test:frontend
//
// The badge measures the **shape** of the distribution the model
// returned.  It does not measure the accuracy of the model, and
// nothing on this machine could calibrate it: a badge that read
// "strong confidence" would be a claim about a clinical outcome that
// no measurement here supports.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import { assessConfidence, extractProbabilities } from './confidence.ts'

test('a peaked distribution is reported as peaked', () => {
  const rep = assessConfidence({ normal: 0.05, crackle: 0.05, wheeze: 0.9 })
  assert.ok(rep, 'no report')
  assert.equal(rep.level, 'strong')
})

test('a flat distribution is reported as a low signal', () => {
  const rep = assessConfidence({ normal: 0.34, crackle: 0.33, wheeze: 0.33 })
  assert.ok(rep, 'no report')
  assert.equal(rep.level, 'low-signal')
})

test('the detail says that it is the shape and not the accuracy', () => {
  const rep = assessConfidence({ normal: 0.05, crackle: 0.05, wheeze: 0.9 })
  assert.ok(rep)
  assert.ok(
    rep.detail.includes('not how likely the label is to be right'),
    rep.detail,
  )
})

test('the detail never calls the label confident', () => {
  for (const probs of [
    { normal: 0.05, crackle: 0.05, wheeze: 0.9 },
    { normal: 0.34, crackle: 0.33, wheeze: 0.33 },
    { normal: 0.2, crackle: 0.5, wheeze: 0.3 },
  ]) {
    const rep = assessConfidence(probs)
    assert.ok(rep)
    assert.ok(!/confidence/i.test(rep.detail), rep.detail)
    assert.ok(!/confident/i.test(rep.detail), rep.detail)
  }
})

test('a modality with no distribution has no badge', () => {
  assert.equal(extractProbabilities('cxr', { positive_findings: [] }), null)
  assert.equal(extractProbabilities('adherence', { doses_detected: 2 }), null)
})

test('the distribution of the breath model is found', () => {
  const probs = extractProbabilities('breath', {
    probabilities: { normal: 0.1, wheeze: 0.9 },
  })
  assert.ok(probs)
  assert.equal(probs.wheeze, 0.9)
})
