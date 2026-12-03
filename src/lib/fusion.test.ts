// Tests for what the frontend is allowed to say about the fusion head.
//
//     npm run test:frontend

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  fusionAvailable,
  fusionHasFinding,
  fusionSummary,
  fusionTone,
  fusionExplanation,
  fusionInputModalities,
  FUSION_INPUT_MODALITIES,
} from './fusion.ts'
import { summarizeResult } from './studies.ts'

// What the sidecar answers for the fusion head of this build: the request
// was served and the graph ran, but the head was never trained, so it
// reports no finding.
const UNAVAILABLE = {
  success: true,
  available: false,
  reason: 'The fusion head shipped with Stethos was never trained.',
  fused_results: {},
  modality_contributions: {},
  confidence: null,
  explanation: 'No fusion finding: the multimodal head was never trained, so it cannot assess risk.',
}

test('the fusion head of this build is not available', () => {
  assert.equal(fusionAvailable(UNAVAILABLE as any), false)
  assert.equal(fusionAvailable(null), false)
  assert.equal(fusionAvailable(undefined), false)
})

test('an unavailable fusion is not a finding', () => {
  assert.equal(fusionHasFinding(UNAVAILABLE as any), false)
})

test('the summary of an unavailable fusion says there is no finding', () => {
  const summary = fusionSummary(UNAVAILABLE as any)
  assert.ok(summary.includes('no finding'), summary)
  assert.ok(!summary.includes('risk'), summary)
})

test('the history line of an unavailable fusion says there is no finding', () => {
  // The timeline must not print a risk level the head could not earn.
  // The fusion answer is the endpoint's own shape - it is not nested
  // under `results` like a modality answer is.
  const summary = summarizeResult('fusion', UNAVAILABLE)
  assert.ok(summary.includes('no finding'), summary)
  assert.ok(!/risk/i.test(summary), summary)
})

test('the badge of an unavailable fusion is neutral, never green', () => {
  // A green badge would read as "all clear" out of a network that was
  // never trained.
  assert.equal(fusionTone(UNAVAILABLE as any), 'neutral')
})

test('the explanation of an unavailable fusion says why', () => {
  const text = fusionExplanation(UNAVAILABLE as any)
  assert.ok(text.includes('never trained'), text)
})

test('a failed fusion request is not a finding either', () => {
  const failed = { success: false, error: 'boom' }
  assert.equal(fusionAvailable(failed as any), false)
  assert.equal(fusionHasFinding(failed as any), false)
  assert.equal(fusionSummary(failed as any), '—')
  assert.equal(fusionTone(failed as any), 'neutral')
})

test('a trained head would still be summarised the way it was', () => {
  // The helpers are the contract a future, trained head has to meet: if
  // one is ever trained, its risk level and its contributions are shown.
  const trained = {
    success: true,
    available: true,
    fused_results: { risk_level: 'Moderate' },
    modality_contributions: { breath: 0.6, cxr: 0.4 },
  }
  assert.equal(fusionAvailable(trained as any), true)
  assert.equal(fusionHasFinding(trained as any), true)
  assert.equal(fusionTone(trained as any), 'warning')
  const summary = fusionSummary(trained as any)
  assert.ok(summary.includes('Moderate risk'), summary)
  assert.ok(summary.includes('breath 60%'), summary)
})

// -- the inputs of the head ------------------------------------------------

test('the head reads the breath sounds, the chest X-ray and the spirometry', () => {
  // These three and nothing else: the graph takes their features.
  assert.deepEqual([...FUSION_INPUT_MODALITIES], ['breath', 'cxr', 'spirometry'])
})

test('a modality that is not an input of the head is not counted as one', () => {
  // A CT scan and a night of sleep are not features of the fusion graph.
  // Counting them would tell the reader that the fusion view is ready
  // when the head has nothing to read.
  const inputs = fusionInputModalities({
    ct_emphysema: { success: true },
    sleep_staging: { success: true },
  })
  assert.deepEqual(inputs, [])
})

test('a failed modality is not an input of the head', () => {
  const inputs = fusionInputModalities({
    breath: { success: true },
    cxr: { success: false, error: 'boom' },
    spirometry: { success: true },
  })
  assert.deepEqual(inputs, ['breath', 'spirometry'])
})

test('the inputs are listed in the order the graph reads them', () => {
  const inputs = fusionInputModalities({
    spirometry: { success: true },
    cxr: { success: true },
    breath: { success: true },
  })
  assert.deepEqual(inputs, ['breath', 'cxr', 'spirometry'])
})

test('no results at all means no inputs', () => {
  assert.deepEqual(fusionInputModalities(null), [])
  assert.deepEqual(fusionInputModalities(undefined), [])
  assert.deepEqual(fusionInputModalities({}), [])
})
