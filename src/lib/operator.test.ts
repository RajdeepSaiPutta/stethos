/**
 * Tests of the lock of the workstation.
 *
 * The lock has three states and the interface has to say which one it
 * is in, because a workstation that nobody has locked and a workstation
 * that is unlocked look the same on the screen otherwise.
 */

import { strict as assert } from 'node:assert'
import { test } from 'node:test'

import {
  canWrite,
  lock,
  lockState,
  lockStateOf,
  operatorToken,
  setLockState,
  type Operator,
} from './operator.ts'

const RAJ: Operator = {
  id: 'abc',
  display_name: 'Dr Rao',
  role: 'clinician',
  active: true,
}

test('a workstation without operators is unattended and it is usable', () => {
  assert.equal(lockStateOf(false, null), 'unattended')
  assert.equal(canWrite('unattended'), true)
})

test('a workstation with operators and nobody signed in is locked', () => {
  assert.equal(lockStateOf(true, null), 'locked')
  assert.equal(canWrite('locked'), false)
})

test('a signed-in operator unlocks the workstation', () => {
  assert.equal(lockStateOf(true, RAJ), 'unlocked')
  assert.equal(lockStateOf(false, RAJ), 'unlocked')
  assert.equal(canWrite('unlocked'), true)
})

test('locking the workstation forgets the session', () => {
  setLockState('unlocked', RAJ)
  lock()
  assert.equal(lockState(), 'locked')
  assert.equal(operatorToken(), '')
  assert.equal(canWrite(), false)
})

test('locking a workstation that was never locked leaves it unattended', () => {
  setLockState('unattended', null)
  lock()
  assert.equal(lockState(), 'unattended')
  assert.equal(canWrite(), true)
})

test('the operator is forgotten when the state is not unlocked', () => {
  setLockState('unlocked', RAJ)
  setLockState('locked', null)
  assert.equal(operatorToken(), '')
})
