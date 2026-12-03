// Tests for what the frontend is allowed to say about the survival model.
//
//     npm run test:frontend
//
// The survival model is the only workstation whose answer can be absent
// for a reason the clinician can act on: five of its seven features come
// from the gross tumour volume, which is drawn on the radiotherapy
// structure set. Without it the model has no answer — and the app has to
// say so instead of printing a risk of zero.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  ordinal,
  prognosticationAvailable,
  prognosticationBand,
  prognosticationHeadline,
  prognosticationImputed,
  prognosticationReason,
  prognosticationSummary,
  prognosticationValueHint,
} from './prognostication.ts'
import { summarizeResult } from './studies.ts'

// What the sidecar answers when the structure set is missing.
const UNAVAILABLE = {
  success: true,
  results: {
    available: false,
    reason:
      'the model needs the gross tumour volume, which comes from the radiotherapy structure set, and no structure set was attached',
    has_tumour: false,
  },
}

// What the sidecar answers for a patient with a structure set.
const AVAILABLE = {
  success: true,
  results: {
    available: true,
    risk_score: -0.0528,
    risk_percentile: 0.5261,
    risk_percentile_of: 422,
    risk_band: 'intermediate',
    deep_surv_log_risk: -0.188,
    cox_ph_log_risk: 0.059,
    gtv_volume_ml: 84.1,
    has_tumour: true,
    survival_probability: { '1_year': 0.6282, '2_year': 0.3754, '5_year': 0.1696 },
  },
}

test('an answer without a tumour is not an answer', () => {
  assert.equal(prognosticationAvailable(UNAVAILABLE as any), false)
  assert.equal(prognosticationAvailable(AVAILABLE as any), true)
})

test('an answer without a risk score is not an answer either', () => {
  // An answer from before the flag existed is only an answer when it
  // carries the score.
  assert.equal(prognosticationAvailable({ results: { risk_band: 'low' } } as any), false)
  assert.equal(prognosticationAvailable({ results: {} } as any), false)
  assert.equal(prognosticationAvailable(null), false)
})

test('the reason says why the model could not answer', () => {
  const reason = prognosticationReason(UNAVAILABLE as any)
  assert.ok(reason.includes('structure set'), reason)
})

test('the headline of an unavailable answer is not a risk', () => {
  const headline = prognosticationHeadline(UNAVAILABLE as any)
  assert.equal(headline, 'not available')
  assert.ok(!/risk/i.test(headline), headline)
})

test('the band of an unavailable answer is empty', () => {
  // A band that was never computed must not be printed.
  assert.equal(prognosticationBand(UNAVAILABLE as any), '')
  assert.equal(prognosticationBand(AVAILABLE as any), 'intermediate')
})

test('the summary of an unavailable answer says that no risk is reported', () => {
  const summary = prognosticationSummary(UNAVAILABLE as any)
  assert.ok(summary.includes('not available'), summary)
  assert.ok(!/risk\s+(low|intermediate|high)/.test(summary), summary)
})

test('the timeline row of an unavailable answer says that no risk is reported', () => {
  const summary = summarizeResult('prognostication', UNAVAILABLE)
  assert.ok(summary.includes('not available'), summary)
  assert.ok(!/risk\s+(low|intermediate|high)/.test(summary), summary)
})

test('the headline of an answer is the percentile in the cohort', () => {
  const headline = prognosticationHeadline(AVAILABLE as any)
  assert.equal(headline, '53rd percentile')
})

test('the ordinal of a percentile is an English ordinal', () => {
  assert.equal(ordinal(1), '1st')
  assert.equal(ordinal(2), '2nd')
  assert.equal(ordinal(3), '3rd')
  assert.equal(ordinal(4), '4th')
  assert.equal(ordinal(11), '11th')
  assert.equal(ordinal(12), '12th')
  assert.equal(ordinal(13), '13th')
  assert.equal(ordinal(21), '21st')
  assert.equal(ordinal(22), '22nd')
  assert.equal(ordinal(23), '23rd')
  assert.equal(ordinal(101), '101st')
})

test('the summary of an answer carries the band and the percentile', () => {
  const summary = prognosticationSummary(AVAILABLE as any)
  assert.ok(summary.includes('intermediate risk'), summary)
  assert.ok(summary.includes('53rd percentile'), summary)
  assert.ok(summary.includes('1 y 63%'), summary)
})

test('an answer without a band does not print an em dash as its risk', () => {
  // "— risk" reads like a risk level that failed to render.  The answer
  // is still an answer — it carries the score and the percentile — but
  // the band is absent, and the summary says so in words.
  const noBand = {
    success: true,
    results: { ...AVAILABLE.results, risk_band: undefined },
  }
  const summary = prognosticationSummary(noBand as any)
  assert.ok(!summary.includes('—'), summary)
  assert.ok(summary.includes('risk band not reported'), summary)
})

test('the timeline row of an answer carries the band and the percentile', () => {
  const summary = summarizeResult('prognostication', AVAILABLE)
  assert.ok(summary.includes('intermediate risk'), summary)
  assert.ok(summary.includes('53rd percentile'), summary)
})

test('a clinical value the sidecar filled in is not a measurement', () => {
  // The sidecar fills a value the caller did not give with the median of
  // the training cohort, and names the ones it filled in.  The panel has
  // to say so next to the number: a stage of "3" that nobody stated is
  // not the stage of the patient.
  const imputed = {
    success: true,
    results: { ...AVAILABLE.results, imputed_features: ['age', 'stage_group'] },
  }
  assert.deepEqual(prognosticationImputed(imputed as any), ['age', 'stage_group'])
  assert.ok(
    prognosticationValueHint(imputed as any, 'age').includes('not measured'),
    prognosticationValueHint(imputed as any, 'age')
  )
  assert.ok(
    prognosticationValueHint(imputed as any, 'stage_group').includes('not measured'),
    prognosticationValueHint(imputed as any, 'stage_group')
  )
  // A value that was given is a measurement.
  assert.equal(prognosticationValueHint(imputed as any, 'gtv_volume_ml'), 'measured')
})

test('an answer without the flag names nothing as imputed', () => {
  assert.deepEqual(prognosticationImputed(AVAILABLE as any), [])
  assert.equal(prognosticationValueHint(AVAILABLE as any, 'age'), 'measured')
})
