import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  EPOCH_SECONDS,
  STAGE_ORDER,
  hypnogramSegments,
  nightHours,
  stageLabel,
} from './hypnogram.ts'

describe('the hypnogram of a night', () => {
  it('makes one block out of the epochs of the same stage', () => {
    const segments = hypnogramSegments(['W', 'W', 'N1', 'N2', 'N2', 'N2', 'REM'])
    assert.equal(segments.length, 4)
    assert.deepEqual(
      segments.map((segment) => [segment.stage, segment.from, segment.to]),
      [
        ['W', 0, 2],
        ['N1', 2, 3],
        ['N2', 3, 6],
        ['REM', 6, 7],
      ],
    )
  })

  it('measures the block in epochs and in minutes', () => {
    const [block] = hypnogramSegments(['N2', 'N2', 'N2', 'N2'])
    assert.equal(block.epochs, 4)
    assert.equal(block.minutes, 2)
  })

  it('is empty for a night without epochs', () => {
    assert.deepEqual(hypnogramSegments([]), [])
  })

  it('keeps a stage it does not know instead of dropping it', () => {
    // The model names five stages. A stage that is not one of them is
    // still an answer of the model, and hiding it would make the
    // picture shorter than the night.
    const segments = hypnogramSegments(['W', '?', 'N2'])
    assert.equal(segments.length, 3)
    assert.equal(segments[1].stage, '?')
    assert.equal(segments[1].epochs, 1)
  })

  it('counts the night in hours from the epochs the model was given', () => {
    // 100 epochs of 30 s are 50 minutes, not 100 hours.
    assert.equal(nightHours(100), 50 / 60)
    assert.equal(nightHours(1200), 10)
    assert.equal(nightHours(0), 0)
    assert.equal(nightHours(-5), 0)
  })

  it('names the stages the way the picture writes them', () => {
    assert.equal(stageLabel('W'), 'Wake')
    assert.equal(stageLabel('REM'), 'REM')
    assert.equal(stageLabel('N3'), 'N3')
    assert.equal(stageLabel('?'), '?')
  })

  it('puts the stages in the order of the picture', () => {
    // Wake at the top, the deep sleep at the bottom.
    assert.deepEqual([...STAGE_ORDER], ['W', 'REM', 'N1', 'N2', 'N3'])
  })

  it('uses an epoch of thirty seconds', () => {
    assert.equal(EPOCH_SECONDS, 30)
  })
})
