import { useCallback, useEffect, useState } from 'react'
import { Lock, LockOpen, User, UserPlus, X } from 'lucide-react'
import {
  addOperator,
  currentOperator,
  lock as lockWorkstation,
  lockState,
  login,
  OPERATOR_REQUIRED_EVENT,
  refreshLock,
  setupOperator,
  type LockState,
  type Operator,
} from '../lib/operator'

/**
 * The lock of the workstation.
 *
 * A clinic machine is shared, and the sidecar refuses every write of
 * patient data when the machine is locked. This is the control that
 * unlocks it, and the control that says which state the machine is in.
 *
 * The three states are named in the interface, because a machine that
 * is unlocked and a machine that nobody has locked look the same on
 * the screen otherwise:
 *
 * - **unattended** — no operator has been created. The workstation is
 *   usable and every row of the trail records an empty operator. It is
 *   not a secure state and the interface says so;
 * - **locked** — there are operators and nobody is signed in. The
 *   record can be read and every write is refused;
 * - **unlocked** — an operator is signed in, and the trail names them.
 */
export function OperatorLock() {
  const [state, setState] = useState<LockState>(lockState())
  const [operator, setOperator] = useState<Operator | null>(currentOperator())
  const [operators, setOperators] = useState<Operator[]>([])
  const [open, setOpen] = useState(false)
  const [mode, setMode] = useState<'unlock' | 'setup' | 'add'>('unlock')
  const [name, setName] = useState('')
  const [pin, setPin] = useState('')
  const [confirm, setConfirm] = useState('')
  const [chosen, setChosen] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const next = await refreshLock()
      setState(next)
      setOperator(currentOperator())
      const answer = await fetchOperators()
      setOperators(answer)
    } catch {
      // The sidecar is not reachable: the state stays what it was, and
      // the interface does not claim a state it cannot verify.
    }
  }, [])

  useEffect(() => {
    void refresh()
    const timer = setInterval(() => void refresh(), 60_000)
    return () => clearInterval(timer)
  }, [refresh])

  useEffect(() => {
    const onRequired = (event: Event) => {
      const detail = (event as CustomEvent<{ message?: string }>).detail
      setNotice(detail?.message ?? 'The workstation is locked.')
      setOpen(true)
      setMode('unlock')
      void refresh()
    }
    window.addEventListener(OPERATOR_REQUIRED_EVENT, onRequired)
    return () => window.removeEventListener(OPERATOR_REQUIRED_EVENT, onRequired)
  }, [refresh])

  const submit = async () => {
    setBusy(true)
    setError(null)
    try {
      if (mode === 'setup' || mode === 'add') {
        if (!name.trim()) throw new Error('An operator needs a name.')
        if (pin.length < 6) throw new Error('The identification number needs at least 6 characters.')
        if (pin !== confirm) throw new Error('The two identification numbers are not the same.')
        if (mode === 'setup') {
          await setupOperator(name.trim(), pin)
        } else {
          await addOperator(name.trim(), pin)
        }
      } else {
        if (!chosen) throw new Error('Choose who is unlocking the workstation.')
        await login(chosen, pin)
      }
      setPin('')
      setConfirm('')
      setName('')
      setOpen(false)
      setNotice(null)
      await refresh()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setBusy(false)
    }
  }

  const lockNow = () => {
    lockWorkstation()
    setState(lockState())
    setOperator(null)
    setNotice(null)
    setOpen(false)
  }

  const label =
    state === 'unlocked'
      ? operator?.display_name || 'signed in'
      : state === 'locked'
        ? 'locked'
        : 'not locked'

  return (
    <>
      <button
        type="button"
        onClick={() => {
          setMode(state === 'unattended' ? 'setup' : 'unlock')
          setOpen((value) => !value)
          setError(null)
          setNotice(null)
        }}
        className={`px-2 py-1 text-[10.5px] border rounded-[3px] transition-colors ${
          state === 'unlocked'
            ? 'bg-[var(--inset)] border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--text)]'
            : state === 'locked'
              ? 'bg-[var(--warn-bg,rgba(245,158,11,0.14))] border-[var(--warn)] text-[var(--warn)]'
              : 'bg-[var(--inset)] border-[var(--border)] text-[var(--text-faint)] hover:text-[var(--text)]'
        }`}
        title={
          state === 'unlocked'
            ? `Signed in as ${label}. Click to lock the workstation.`
            : state === 'locked'
              ? 'The workstation is locked. Every write of patient data is refused until somebody signs in.'
              : 'This workstation has no operator yet. It is usable, and every row of the audit trail records an empty operator.'
        }
      >
        {state === 'unlocked' ? (
          <User className="w-3.5 h-3.5 mr-1.5 inline" strokeWidth={1.8} aria-hidden="true" />
        ) : state === 'locked' ? (
          <Lock className="w-3.5 h-3.5 mr-1.5 inline" strokeWidth={1.8} aria-hidden="true" />
        ) : (
          <LockOpen className="w-3.5 h-3.5 mr-1.5 inline" strokeWidth={1.8} aria-hidden="true" />
        )}
        {label}
      </button>

      {open && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ background: 'rgba(0,0,0,0.55)' }}
          role="dialog"
          aria-modal="true"
          aria-label="The lock of the workstation"
        >
          <div className="panel w-full max-w-sm" style={{ background: 'var(--panel)' }}>
            <div className="panel-header">
              <h2 className="panel-title">
                {mode === 'setup' ? 'Set up this workstation' : mode === 'add' ? 'Add an operator' : 'Unlock the workstation'}
              </h2>
              <button className="btn-ghost p-1" onClick={() => setOpen(false)} aria-label="Close">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 space-y-3">
              {notice && (
                <p
                  className="text-[11.5px]"
                  style={{ color: 'var(--warn)' }}
                  role="status"
                >
                  {notice}
                </p>
              )}

              {mode === 'unlock' && state === 'unattended' && (
                <p className="text-[11.5px] text-[var(--text-muted)]">
                  This workstation has no operator yet. It is usable, and every row
                  of the audit trail records an empty operator. Setting up the first
                  operator makes the trail name the person who wrote it.
                </p>
              )}

              {mode === 'unlock' && state === 'locked' && (
                <>
                  <label className="block">
                    <span className="text-[11px] text-[var(--text-faint)]">Operator</span>
                    <select
                      className="input mt-1"
                      value={chosen}
                      onChange={(event) => setChosen(event.target.value)}
                    >
                      <option value="">Choose…</option>
                      {operators.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.display_name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block">
                    <span className="text-[11px] text-[var(--text-faint)]">Identification number</span>
                    <input
                      className="input mt-1"
                      type="password"
                      autoComplete="off"
                      value={pin}
                      onChange={(event) => setPin(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') void submit()
                      }}
                    />
                  </label>
                </>
              )}

              {(mode === 'setup' || mode === 'add') && (
                <>
                  <label className="block">
                    <span className="text-[11px] text-[var(--text-faint)]">Name</span>
                    <input
                      className="input mt-1"
                      value={name}
                      onChange={(event) => setName(event.target.value)}
                      placeholder="the name that goes into the audit trail"
                    />
                  </label>
                  <label className="block">
                    <span className="text-[11px] text-[var(--text-faint)]">Identification number</span>
                    <input
                      className="input mt-1"
                      type="password"
                      autoComplete="off"
                      value={pin}
                      onChange={(event) => setPin(event.target.value)}
                    />
                  </label>
                  <label className="block">
                    <span className="text-[11px] text-[var(--text-faint)]">Again</span>
                    <input
                      className="input mt-1"
                      type="password"
                      autoComplete="off"
                      value={confirm}
                      onChange={(event) => setConfirm(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') void submit()
                      }}
                    />
                  </label>
                </>
              )}

              {error && (
                <p className="text-[11.5px]" style={{ color: 'var(--bad)' }} role="alert">
                  {error}
                </p>
              )}

              <div className="flex items-center gap-2 pt-1">
                <button className="btn-primary" onClick={() => void submit()} disabled={busy}>
                  {mode === 'setup' ? 'Set up' : mode === 'add' ? 'Add' : 'Unlock'}
                </button>
                {mode === 'unlock' && state === 'locked' && operators.length > 0 && (
                  <button
                    className="btn-secondary"
                    onClick={() => setMode('add')}
                    disabled={busy}
                  >
                    <UserPlus className="w-3.5 h-3.5" strokeWidth={1.8} aria-hidden="true" />
                    Add an operator
                  </button>
                )}
                {state === 'unlocked' && (
                  <button className="btn-secondary" onClick={lockNow}>
                    <Lock className="w-3.5 h-3.5" strokeWidth={1.8} aria-hidden="true" />
                    Lock
                  </button>
                )}
              </div>

              {state === 'unattended' && mode === 'unlock' && (
                <button className="btn-secondary" onClick={() => setMode('setup')} disabled={busy}>
                  <UserPlus className="w-3.5 h-3.5" strokeWidth={1.8} aria-hidden="true" />
                  Set up the first operator
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  )
}

/** The operators of the workstation, read from the sidecar. */
async function fetchOperators(): Promise<Operator[]> {
  const { insideTauri, SIDECAR_URL, sessionHeaders } = await import('../lib/sidecar')
  if (insideTauri()) {
    const { invoke } = await import('@tauri-apps/api/core')
    const answer = await invoke<{ operators: Operator[] }>('sidecar_request', {
      method: 'GET',
      path: '/session/operators',
      body: null,
      operator: null,
    })
    return answer?.operators ?? []
  }
  const response = await fetch(`${SIDECAR_URL}/session/operators`, {
    headers: { 'Content-Type': 'application/json', ...sessionHeaders() },
  })
  if (!response.ok) return []
  const answer = await response.json()
  return answer?.operators ?? []
}
