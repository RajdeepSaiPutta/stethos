import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { ScoreSpec } from './records.ts'
import {
  defaultFormValues,
  missingRequiredFields,
  toScoreInputs,
} from './clinicalScores.ts'

const SPEC: ScoreSpec = {
  id: 'demo',
  name: 'Demo score',
  category: 'COPD',
  summary: 'A score for the test',
  citation: 'Nobody 2026',
  max_score: 10,
  inputs: [
    { id: 'age', label: 'Age', type: 'number', min: 18, max: 120 },
    {
      id: 'fev1',
      label: 'FEV1',
      type: 'number',
      unit: '%',
      optional: true,
      default: 60,
    },
    { id: 'male', label: 'Male', type: 'bool' },
    {
      id: 'group',
      label: 'Group',
      type: 'choice',
      options: [
        { value: 'a', label: 'A' },
        { value: 'b', label: 'B' },
      ],
      default: 'a',
    },
  ],
}

test('the form starts from the defaults of the score', () => {
  const values = defaultFormValues(SPEC)
  assert.equal(values.age, '')
  assert.equal(values.fev1, '60')
  assert.equal(values.male, false)
  assert.equal(values.group, 'a')
})

test('a choice starts at its first option when it has no default', () => {
  const values = defaultFormValues({
    ...SPEC,
    inputs: [
      {
        id: 'group',
        label: 'Group',
        type: 'choice',
        options: [
          { value: 'x', label: 'X' },
          { value: 'y', label: 'Y' },
        ],
      },
    ],
  })
  assert.equal(values.group, 'x')
})

test('a number is sent as a number and a flag as a boolean', () => {
  const inputs = toScoreInputs(SPEC, {
    age: '64',
    fev1: '48.5',
    male: true,
    group: 'b',
  })
  assert.deepEqual(inputs, { age: 64, fev1: 48.5, male: true, group: 'b' })
})

test('an optional field left empty is absent, not a zero', () => {
  // A missing z-score must not become 0, which would read as a severe
  // reduction that nobody measured.
  const inputs = toScoreInputs(SPEC, {
    age: '64',
    fev1: '',
    male: false,
    group: 'a',
  })
  assert.deepEqual(inputs, { age: 64, male: false, group: 'a' })
  assert.ok(!('fev1' in inputs))
})

test('the missing required fields are named', () => {
  assert.deepEqual(
    missingRequiredFields(SPEC, { age: '', fev1: '', male: false, group: 'a' }),
    ['Age'],
  )
  assert.deepEqual(
    missingRequiredFields(SPEC, { age: '64', fev1: '', male: false, group: 'a' }),
    [],
  )
})

test('a required choice is missing when it is empty', () => {
  const spec: ScoreSpec = {
    ...SPEC,
    inputs: [
      {
        id: 'sex',
        label: 'Sex',
        type: 'choice',
        options: [
          { value: 'female', label: 'Female' },
          { value: 'male', label: 'Male' },
        ],
      },
    ],
  }
  assert.deepEqual(missingRequiredFields(spec, { sex: '' }), ['Sex'])
})
