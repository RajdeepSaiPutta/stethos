/**
 * The lock of the workstation.
 *
 * A clinic machine is shared. The workstation keeps the record of the
 * patients of the clinic on that machine, and the sidecar refuses every
 * write of patient data when the machine is locked and nobody has
 * unlocked it.
 *
 * The lock has three states, and the app says which one it is in:
 *
 * - **unattended** — the workstation has no operator yet. It is usable,
 *   and every row of the audit trail records an empty operator. This is
 *   the honest state of a fresh machine in a research setting, and it is
 *   not a secure state;
 * - **locked** — the workstation has operators and nobody is signed in.
 *   The record can be read and every write is refused;
 * - **unlocked** — an operator is signed in, and the trail names them.
 *
 * The token of an operator session lives in the memory of the window and
 * nowhere else. It is not written to the disk and it is not put in the
 * browser storage, so a reload of the interface locks the workstation
 * again.
 */

import { insideTauri, SIDECAR_URL, sessionHeaders } from './sidecar.ts'
import {
  clearOperatorToken,
  operatorToken,
  setOperatorToken,
} from './operatorSession.ts'

export { operatorToken } from './operatorSession.ts'

/** One person who may use the workstation. */
export interface Operator {
  id: string
  display_name: string
  role: string
  active: boolean
  created_at?: string
  last_seen?: string
}

/** The state of the lock of the workstation. */
export type LockState = 'unattended' | 'locked' | 'unlocked'

/** The header that carries the operator session. */
export const OPERATOR_HEADER = 'x-stethos-operator'

/** The event the interface listens to when a write needs an operator. */
export const OPERATOR_REQUIRED_EVENT = 'stethos:operator-required'

/** The last state the sidecar reported. */
let state: LockState = 'unattended'

/** The operator that is signed in, if anybody. */
let current: Operator | null = null

/** The operator that is signed in, if anybody. */
export function currentOperator(): Operator | null {
  return current
}

/** The state of the lock. */
export function lockState(): LockState {
  return state
}

/**
 * The state of the lock, from what the sidecar said.
 *
 * A workstation that has operators and nobody signed in is locked. A
 * workstation without operators is unattended, and it is usable. An
 * operator that is signed in means the workstation is unlocked.
 */
export function lockStateOf(locked: boolean, operator: Operator | null): LockState {
  if (operator) return 'unlocked'
  return locked ? 'locked' : 'unattended'
}

/**
 * May the app write to the record of the machine?
 *
 * A locked workstation refuses every write of patient data, and the app
 * refuses it before the request leaves, so that the clinician is told
 * why instead of watching a save fail.
 */
export function canWrite(currentState: LockState = state): boolean {
  return currentState !== 'locked'
}

/** Remember the state and the operator. */
export function setLockState(next: LockState, operator: Operator | null): void {
  state = next
  current = operator
  if (!operator) clearOperatorToken()
}

/** Forget the session: the workstation is locked again. */
export function lock(): void {
  clearOperatorToken()
  current = null
  state = state === 'unattended' ? 'unattended' : 'locked'
}

/** Tell the interface that a write needs an operator. */
export function notifyOperatorRequired(detail: string): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(
    new CustomEvent(OPERATOR_REQUIRED_EVENT, { detail: { message: detail } }),
  )
}

/* ------------------------------------------------------------------------ */
/* the sidecar                                                                */
/* ------------------------------------------------------------------------ */

/** One call to the sidecar, with the operator session when there is one. */
async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  if (insideTauri()) {
    const { invoke } = await import('@tauri-apps/api/core')
    return (await invoke('sidecar_request', {
      method,
      path,
      body: body ?? null,
      operator: operatorToken() || null,
    })) as T
  }
  const token = operatorToken()
  const response = await fetch(`${SIDECAR_URL}${path}`, {
    method,
    headers: {
      'Content-Type': 'application/json',
      ...sessionHeaders(),
      ...(token ? { 'X-Stethos-Operator': token } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const parsed = await response.json()
      if (parsed?.detail) detail = String(parsed.detail)
    } catch {
      // the body is not JSON: the status line is all there is
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

/** The answer of the sidecar when somebody signs in. */
interface SessionAnswer {
  operator: Operator
  token: string
  operator_id: string
  expires_at: number
}

/**
 * Read the state of the lock.
 *
 * The sidecar answers with the operators of the workstation and with the
 * operator of the session, if the token that the window holds is still
 * good. A token that has expired is thrown away here rather than at the
 * next write, so the interface shows the locked state instead of a save
 * that fails.
 */
export async function refreshLock(): Promise<LockState> {
  const answer = await call<{ locked: boolean; operators: Operator[] }>(
    'GET',
    '/session/operators',
  )
  let operator: Operator | null = null
  if (operatorToken()) {
    try {
      const who = await call<{ operator: Operator | null; locked: boolean }>(
        'GET',
        '/session/whoami',
      )
      operator = who.operator ?? null
      if (!operator) clearOperatorToken()
    } catch {
      // The sidecar is not reachable or the session is not valid any
      // more: the workstation counts as locked when it has operators.
      clearOperatorToken()
    }
  }
  const next = lockStateOf(Boolean(answer?.locked), operator)
  setLockState(next, operator)
  return next
}

/** Unlock the workstation. */
export async function login(operatorId: string, pin: string): Promise<Operator> {
  const answer = await call<SessionAnswer>('POST', '/session/login', {
    operator_id: operatorId,
    pin,
  })
  setOperatorToken(answer.token)
  setLockState('unlocked', answer.operator)
  return answer.operator
}

/** Create the first operator of the workstation. */
export async function setupOperator(
  displayName: string,
  pin: string,
  role = 'clinician',
): Promise<Operator> {
  const answer = await call<SessionAnswer>('POST', '/session/setup', {
    display_name: displayName,
    pin,
    role,
  })
  setOperatorToken(answer.token)
  setLockState('unlocked', answer.operator)
  return answer.operator
}

/** Add another operator. Only a signed-in operator may do it. */
export async function addOperator(
  displayName: string,
  pin: string,
  role = 'clinician',
): Promise<Operator> {
  const answer = await call<{ operator: Operator }>('POST', '/session/operators', {
    display_name: displayName,
    pin,
    role,
  })
  return answer.operator
}

