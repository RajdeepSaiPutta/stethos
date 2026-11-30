import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  BALLOON_FULL_L,
  balloonScale,
  balloonState,
} from './balloon.ts'

describe('the balloon of the live session', () => {
  it('is empty when nothing has been expired', () => {
    const state = balloonState(0)
    assert.equal(state.fill, 0)
    assert.equal(state.label, '0.00 L')
  })

  it('fills with the volume that was measured', () => {
    const state = balloonState(3)
    assert.equal(state.fill, 0.5)
    assert.equal(state.label, '3.00 L')
  })

  it('is empty while the patient inhales', () => {
    // The flow is negative during an inspiration, so the volume can go
    // below zero.  A balloon that shrank below empty would be a picture
    // of something that does not exist.
    const state = balloonState(-0.8)
    assert.equal(state.fill, 0)
    assert.equal(state.label, '0.00 L')
  })

  it('stays full when the volume is beyond the scale', () => {
    const state = balloonState(9)
    assert.equal(state.fill, 1)
    // The litres are still the measurement.
    assert.equal(state.label, '9.00 L')
  })

  it('takes the scale it is given', () => {
    const state = balloonState(2, 4)
    assert.equal(state.fill, 0.5)
    assert.equal(state.fullAtL, 4)
  })

  it('survives a volume that is not a number', () => {
    const state = balloonState(Number.NaN)
    assert.equal(state.fill, 0)
    assert.equal(state.label, '0.00 L')
  })

  it('grows with the cube root of the volume', () => {
    // A balloon that grew linearly would look far too full for a
    // small effort.
    assert.ok(balloonScale(0.125) > 0.5)
    assert.ok(balloonScale(0.125) < 0.75)
    assert.equal(balloonScale(1), 1)
    assert.equal(balloonScale(0), 0.25)
  })

  it('is full at the volume it says it is full at', () => {
    const state = balloonState(BALLOON_FULL_L)
    assert.equal(state.fill, 1)
  })
})
