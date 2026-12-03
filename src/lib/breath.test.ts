// Tests for what the frontend is allowed to say about the breath model.
//
//     npm run test:frontend
//
// The breath classifier was trained on **SPRSound**, a corpus of
// **paediatric** respiratory recordings, with a split by patient. Its
// performance on adults — the people this workstation is used on — is
// unknown, and it is not clinically validated.
//
// The caveat lives in one place, because the live panel and the file
// panel are two different files: a caveat that is in one of them and
// not in the other is a caveat that a reader only gets half the time.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import { BREATH_CAVEAT, breathInterpretation } from './breath.ts'

test('the caveat says that the corpus was paediatric', () => {
  assert.ok(BREATH_CAVEAT.includes('paediatric'), BREATH_CAVEAT)
})

test('the caveat says that the performance on adults is unknown', () => {
  assert.ok(BREATH_CAVEAT.includes('adults is unknown'), BREATH_CAVEAT)
})

test('the caveat says that the finding is not clinically validated', () => {
  assert.ok(BREATH_CAVEAT.includes('not clinically validated'), BREATH_CAVEAT)
})

test('the interpretation of the model travels with the caveat', () => {
  const text = breathInterpretation('The model classified this window as crackles (68.2%).')
  assert.ok(text.includes('classified this window as crackles'), text)
  assert.ok(text.includes('paediatric'), text)
})

test('an answer without an interpretation still carries the caveat', () => {
  const text = breathInterpretation(undefined)
  assert.ok(text.includes('paediatric'), text)
})

test('the note of the sidecar wins over the fallback', () => {
  // The sidecar is where the sentence lives, so the PDF, the DICOM SR
  // and the FHIR bundle say the same thing as the panel.
  const text = breathInterpretation(
    'The model classified this window as crackles (68.2%).',
    'The classifier was trained on children.'
  )
  assert.ok(text.includes('The classifier was trained on children.'), text)
  assert.ok(!text.includes('SPRSound'), text)
})
