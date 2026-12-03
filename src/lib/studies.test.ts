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

test('the CT summary says that the scan is partial when there is no lung volume', () => {
  // The lung volume is absent when the scan cuts the lung. The row used
  // to print "— ml lung", which reads as a measurement of nothing.
  const summary = summarizeResult('ct_quant', {
    results: { lung_volume_complete: false, lav_percent: 5.43, gg_percent: 12.7 },
  })
  assert.ok(summary.includes('partial scan'), summary)
  assert.ok(!summary.includes('— ml'), summary)
})

test('the inhaler summary does not print a dose count of zero', () => {
  // "0/0 doses" reads as a session in which nothing happened. A count
  // that was not measured is absent, not zero.
  const summary = summarizeResult('adherence', { results: { adherence_status: 'recorded' } })
  assert.ok(!summary.includes('0/0'), summary)
  assert.ok(!summary.includes('doses'), summary)
})

test('the nodule summary does not print a count of zero', () => {
  const summary = summarizeResult('classical_cv', { results: { analysis: 'nodule' } })
  assert.ok(!summary.includes('0 nodules'), summary)
  assert.ok(summary.includes('not measured'), summary)
})

test('the sleep summary does not print an efficiency of zero', () => {
  // A recording that was never made has no efficiency. The row used to
  // print "efficiency —%", which reads like a measurement of nothing.
  const summary = summarizeResult('sleep_staging', { results: { summary: {} } })
  assert.ok(!summary.includes('0%'), summary)
  assert.ok(summary.includes('no sleep summary'), summary)
})

test('a unit never follows the words that stand for an absent number', () => {
  // "lav —%" is a unit after nothing. The row says "not measured".
  const quant = summarizeResult('ct_quant', {
    results: { lav_percent: null, gg_percent: null },
  })
  assert.ok(!/—\s*%/.test(quant), quant)
  assert.ok(!/not measured\s*%/.test(quant), quant)

  const airway = summarizeResult('classical_cv', { results: { analysis: 'airway' } })
  assert.ok(!/—\s*mm/.test(airway), airway)
  assert.ok(!/not measured\s*mm/.test(airway), airway)
  assert.ok(airway.includes('not measured'), airway)

  const rv = summarizeResult('classical_cv', { results: { analysis: 'embolism' } })
  assert.ok(!rv.includes('—'), rv)
  assert.ok(rv.includes('not measured'), rv)
})

test('a pattern that was never predicted is not printed as undefined', () => {
  const spirometry = summarizeResult('spirometry', { results: {} })
  assert.ok(!spirometry.includes('undefined'), spirometry)
  assert.ok(spirometry.includes('pattern not predicted'), spirometry)

  const emphysema = summarizeResult('ct_emphysema', { results: {} })
  assert.ok(!emphysema.includes('undefined'), emphysema)
  assert.ok(emphysema.includes('not measured'), emphysema)

  const breath = summarizeResult('breath', { results: {} })
  assert.ok(!breath.includes('undefined'), breath)
  assert.ok(breath.includes('not predicted'), breath)
})

test('the inhaler row names the sounds it heard and not doses', () => {
  const summary = summarizeResult('adherence', {
    results: {
      adherence_status_code: 'inhalation_after_actuation',
      doses_detected: 2,
      doses_taken: 2,
    },
  })
  assert.ok(summary.includes('actuations'), summary)
  assert.ok(!summary.includes('doses'), summary)
})
