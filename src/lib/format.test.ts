// Unit tests for the pure formatters of the result panels.
//
//     npm run test:frontend
//
// The survival-probability test is a regression test: the prognostication
// panel formatted the plugin's fraction as if it were already a
// percentage, so the one-, two- and five-year survival were all
// displayed as "0 %".

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  fmt,
  survivalPercent,
  survivalPercentNumber,
  probabilityPercent,
} from './format.ts'

test('a missing measurement is an em dash, never a zero', () => {
  assert.equal(fmt(undefined), '—')
  assert.equal(fmt(null), '—')
  assert.equal(fmt(NaN), '—')
  assert.equal(fmt(Infinity), '—')
  assert.equal(fmt('12.3'), '—')
})

test('fmt keeps the decimals and the unit', () => {
  assert.equal(fmt(4210.5, 0, ' ml'), '4211 ml')
  assert.equal(fmt(12.34, 1, ' %'), '12.3 %')
  assert.equal(fmt(-812.4, 0), '-812')
  assert.equal(fmt(0, 0, ' ml'), '0 ml')
})

test('the survival probability is a fraction and has to be scaled', () => {
  // The plugin returns exp(-cumulative hazard) — a fraction.
  assert.equal(survivalPercent(0.41), '41 %')
  assert.equal(survivalPercent(0.22), '22 %')
  assert.equal(survivalPercent(0.08), '8 %')
  assert.equal(survivalPercent(0.41, 1), '41.0 %')
})

test('the survival probability is never displayed as 0 % when it is not 0', () => {
  // The bug: the value was formatted without the factor.
  for (const value of [0.41, 0.22, 0.08, 0.005, 0.999]) {
    assert.notEqual(survivalPercent(value), '0 %')
  }
})

test('a missing survival probability is an em dash', () => {
  assert.equal(survivalPercent(undefined), '—')
  assert.equal(survivalPercent(null), '—')
  assert.equal(survivalPercent(NaN), '—')
})

test('a survival probability of exactly zero stays zero', () => {
  // 0 is a real answer here (the patient died before the horizon) and
  // must not be confused with "not measured".
  assert.equal(survivalPercent(0), '0 %')
  assert.equal(survivalPercentNumber(0), '0')
})

test('the bare number carries the same scaling', () => {
  assert.equal(survivalPercentNumber(0.41), '41')
  assert.equal(survivalPercentNumber(0.41, 1), '41.0')
  assert.equal(survivalPercentNumber(undefined), '—')
})

test('a class probability is a fraction too', () => {
  assert.equal(probabilityPercent(0.81), '81.0%')
  assert.equal(probabilityPercent(0), '0.0%')
  assert.equal(probabilityPercent(undefined), '—')
})
