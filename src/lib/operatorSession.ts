/**
 * The token of the operator session.
 *
 * The token lives in the memory of the window and nowhere else: it is
 * not written to the disk and it is not put in the browser storage, so
 * a reload of the interface locks the workstation again.
 *
 * The token is kept in a module of its own because two modules need
 * it — the lock of the workstation and the calls to the sidecar — and
 * a module that holds the state of the other is a circle of imports.
 */

let token = ''

/** The token of the operator session, or an empty string. */
export function operatorToken(): string {
  return token
}

/** Remember the token of a signed-in operator. */
export function setOperatorToken(next: string): void {
  token = next
}

/** Forget the token: the workstation is locked again. */
export function clearOperatorToken(): void {
  token = ''
}
