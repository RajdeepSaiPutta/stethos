// Tests for the one-line summary of a study in the history.
//
//     npm run test:frontend

import { test } from 'node:test'
import assert from 'node:assert/strict'

import { summarizeResult } from './studies.ts'

test('the spirometry summary shows the ratio as a percentage', () => {
  // The plugin returns the ratio as a fraction and the ATS/ERS standard
  // reports it as a percentage.  The history row said "fev1/fvc 0.67"
  // while the panel said "67 %" - the same number in two formats on
  // two screens of the same app.
  const summary = summarizeResult('spirometry', {
    results: { pattern: 'Restrictive', fev1_fvc_ratio: 0.67 },
  })
  assert.ok(summary.includes('fev1/fvc 67 %'), summary)
})

test('the spirometry summary does not invent a ratio', () => {
  const summary = summarizeResult('spirometry', { results: { pattern: 'Normal' } })
  assert.equal(summary, 'Normal')
})

test('the spirometry summary keeps the GOLD stage', () => {
  const summary = summarizeResult('spirometry', {
    results: { pattern: 'Obstructive', gold_stage: 'GOLD 2 (Moderate)', fev1_fvc_ratio: 0.58 },
  })
  assert.ok(summary.includes('GOLD 2 (Moderate)'), summary)
  assert.ok(summary.includes('58 %'), summary)
})

test('the chest X-ray summary keeps the cardiothoracic ratio', () => {
  const summary = summarizeResult('cxr', {
    results: { positive_findings: ['Consolidation'], measurements: { cardiothoracic_ratio: 0.52 } },
  })
  assert.ok(summary.includes('ctr 0.52'), summary)
})

test('a result without any content is an em dash', () => {
  assert.equal(summarizeResult('spirometry', {}), '—')
  assert.equal(summarizeResult('spirometry', { results: null }), '—')
})
