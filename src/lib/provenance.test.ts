// Tests for the conditions the app names under every modality.
//
//     npm run test:frontend
//
// A number without its condition is a claim about the patient.  These
// tests check that every modality names one, and that the sentence
// says the thing that matters: where the model was trained, what the
// rule was, and what the number is not.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  MODALITY_CONDITION,
  modalityCondition,
  modalityMarker,
  modalityValidation,
} from './provenance.ts'

const MODALITIES = [
  'breath',
  'cxr',
  'spirometry',
  'ct_emphysema',
  'ct_quant',
  'sleep_staging',
  'adherence',
  'prognostication',
  'classical_cv',
  'fusion',
]

test('every modality names the condition under which its number exists', () => {
  for (const modality of MODALITIES) {
    const condition = modalityCondition(modality)
    assert.ok(condition.length > 20, `${modality}: ${condition}`)
    assert.ok(
      !condition.includes('not recorded'),
      `${modality} has no condition`,
    )
  }
})

test('every modality has a short marker for the one-line rows', () => {
  for (const modality of MODALITIES) {
    const marker = modalityMarker(modality)
    assert.ok(marker.length > 0, modality)
    // The marker sits in a fixed column of the modality list: a caveat
    // that is cut off is a caveat that was not given.
    assert.ok(marker.length <= 18, `${modality}: ${marker}`)
  }
})

test('the breath condition says that the corpus was paediatric', () => {
  assert.ok(MODALITY_CONDITION.breath.includes('paediatric'), MODALITY_CONDITION.breath)
  assert.ok(MODALITY_CONDITION.breath.includes('unknown'), MODALITY_CONDITION.breath)
  assert.ok(
    MODALITY_CONDITION.breath.includes('not clinically validated'),
    MODALITY_CONDITION.breath,
  )
})

test('the chest X-ray condition says that the models are synthetic', () => {
  assert.ok(MODALITY_CONDITION.cxr.includes('synthetic'), MODALITY_CONDITION.cxr)
  assert.ok(MODALITY_CONDITION.cxr.includes('not a reading'), MODALITY_CONDITION.cxr)
})

test('the spirometry condition says that the GOLD stage is not the model', () => {
  const condition = MODALITY_CONDITION.spirometry
  assert.ok(condition.includes('synthetic traces'), condition)
  assert.ok(condition.includes('not the model'), condition)
  assert.ok(condition.includes('GLI-2012'), condition)
  assert.ok(condition.includes('measured FEV₁'), condition)
})

test('the emphysema condition says that the pattern is of the slice', () => {
  assert.ok(
    MODALITY_CONDITION.ct_emphysema.includes('of the slice'),
    MODALITY_CONDITION.ct_emphysema,
  )
})

test('the CT quantification condition names the bands it measures', () => {
  const condition = MODALITY_CONDITION.ct_quant
  assert.ok(condition.includes('−950 HU'), condition)
  assert.ok(condition.includes('−700'), condition)
  assert.ok(condition.includes('whole lung'), condition)
})

test('the sleep condition says that there is no AHI', () => {
  assert.ok(MODALITY_CONDITION.sleep_staging.includes('no AHI'), MODALITY_CONDITION.sleep_staging)
})

test('the adherence condition says that the model cannot tell', () => {
  const condition = MODALITY_CONDITION.adherence
  assert.ok(condition.includes('cannot tell'), condition)
  assert.ok(condition.includes('calibrated device'), condition)
})

test('the prognostication condition names the cohort and the refusal', () => {
  const condition = MODALITY_CONDITION.prognostication
  assert.ok(condition.includes('non-small-cell lung cancer'), condition)
  assert.ok(condition.includes('refusal'), condition)
  // The band is a rank in the cohort, not a probability of death.
  assert.ok(condition.includes('ranking aid'), condition)
  assert.ok(condition.includes('not a calibrated probability'), condition)
})

test('the fusion condition says that the head was never trained', () => {
  assert.ok(MODALITY_CONDITION.fusion.includes('never trained'), MODALITY_CONDITION.fusion)
})

test('every modality says whether it was validated', () => {
  for (const modality of MODALITIES) {
    const validation = modalityValidation(modality)
    assert.ok(validation.length > 10, `${modality}: ${validation}`)
    assert.ok(
      !validation.includes('not recorded'),
      `${modality} has no validation statement`,
    )
  }
})

test('the models without a validation say so plainly', () => {
  assert.ok(
    modalityValidation('cxr').includes('no clinical validation'),
    modalityValidation('cxr'),
  )
  assert.ok(
    modalityValidation('spirometry').includes('no clinical validation'),
    modalityValidation('spirometry'),
  )
  assert.ok(
    modalityValidation('breath').includes('not clinically validated'),
    modalityValidation('breath'),
  )
  assert.ok(
    modalityValidation('fusion').includes('never trained'),
    modalityValidation('fusion'),
  )
})

test('the models with a validation name the cohort', () => {
  for (const modality of ['ct_emphysema', 'ct_quant', 'sleep_staging', 'adherence']) {
    assert.ok(
      modalityValidation(modality).includes('public cohort'),
      `${modality}: ${modalityValidation(modality)}`,
    )
  }
})
