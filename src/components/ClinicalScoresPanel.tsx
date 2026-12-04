import { useEffect, useMemo, useState } from 'react'
import { Calculator, CheckCircle, Info, Trash2, AlertCircle, Search } from 'lucide-react'

import {
  computeClinicalScore,
  deleteClinicalScore,
  listClinicalScores,
  saveClinicalScore,
  scoreCatalogue,
  type ScoreField,
  type ScoreSpec,
  type StoredClinicalScore,
} from '../lib/records'
import {
  defaultFormValues,
  missingRequiredFields,
  toScoreInputs,
  type FormValues,
} from '../lib/clinicalScores'

/**
 * The clinical scores of one patient.
 *
 * Every score is a **published rule**, not a model: the form is drawn
 * from the description the sidecar sends, the number is computed from
 * the inputs, and the citation of the rule travels with it. A score that
 * is kept in the record carries its inputs too, so a reader can check
 * the arithmetic instead of trusting a number.
 *
 * The panel never suggests a treatment. The band is the one the authors
 * of the score published, and the clinician decides what to do with it.
 */
export function ClinicalScoresPanel({ patientId }: { patientId: string }) {
  const [catalogue, setCatalogue] = useState<ScoreSpec[] | null>(null)
  const [catalogueError, setCatalogueError] = useState(false)
  const [selectedId, setSelectedId] = useState<string>('')
  const [values, setValues] = useState<FormValues>({})
  const [result, setResult] = useState<Record<string, any> | null>(null)
  const [error, setError] = useState<string>('')
  const [busy, setBusy] = useState(false)
  const [savedNote, setSavedNote] = useState('')
  const [stored, setStored] = useState<StoredClinicalScore[]>([])
  const [query, setQuery] = useState('')

  useEffect(() => {
    let cancelled = false
    void scoreCatalogue().then((scores) => {
      if (cancelled) return
      if (!scores || scores.length === 0) {
        setCatalogueError(true)
        return
      }
      setCatalogue(scores)
      setSelectedId((current) => current || scores[0].id)
    })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    if (!patientId) {
      setStored([])
      return () => {
        cancelled = true
      }
    }
    void listClinicalScores(patientId).then((scores) => {
      if (!cancelled) setStored(scores ?? [])
    })
    return () => {
      cancelled = true
    }
  }, [patientId, savedNote])

  const selected = useMemo(
    () => catalogue?.find((score) => score.id === selectedId) ?? null,
    [catalogue, selectedId],
  )

  useEffect(() => {
    if (!selected) {
      setValues({})
      return
    }
    setValues(defaultFormValues(selected))
    setResult(null)
    setError('')
  }, [selected])

  const grouped = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const groups = new Map<string, ScoreSpec[]>()
    for (const score of catalogue ?? []) {
      if (
        needle &&
        !`${score.name} ${score.category} ${score.summary}`
          .toLowerCase()
          .includes(needle)
      ) {
        continue
      }
      const list = groups.get(score.category) ?? []
      list.push(score)
      groups.set(score.category, list)
    }
    return Array.from(groups.entries())
  }, [catalogue, query])

  const missing = selected ? missingRequiredFields(selected, values) : []

  const calculate = async () => {
    if (!selected) return
    if (missing.length > 0) {
      setError(`fill in: ${missing.join(', ')}`)
      setResult(null)
      return
    }
    setBusy(true)
    setError('')
    setSavedNote('')
    try {
      const answer = await computeClinicalScore(
        selected.id,
        toScoreInputs(selected, values),
      )
      if (!answer) {
        setError('the sidecar did not answer — is it running?')
        setResult(null)
        return
      }
      setResult(answer)
    } finally {
      setBusy(false)
    }
  }

  const keep = async () => {
    if (!selected || !result) return
    if (!patientId) {
      setError('select a patient before keeping a score')
      return
    }
    setBusy(true)
    setError('')
    try {
      const record = await saveClinicalScore(patientId, {
        score_id: selected.id,
        inputs: toScoreInputs(selected, values),
      })
      if (!record) {
        setError('the record store did not take the score')
        return
      }
      setSavedNote(
        'Kept in the record with its inputs — the calculation can be checked later.',
      )
      setStored((current) => [record, ...current])
    } finally {
      setBusy(false)
    }
  }

  const remove = async (recordId: string) => {
    if (!patientId) return
    const removed = await deleteClinicalScore(patientId, recordId)
    if (removed) {
      setStored((current) => current.filter((record) => record.id !== recordId))
    }
  }

  if (catalogueError) {
    return (
      <div className="max-w-4xl mx-auto">
        <div className="panel p-8">
          <p className="text-[12px] text-[var(--text-muted)]">
            the clinical scores are served by the sidecar, and it did not answer — start it and try again.
          </p>
        </div>
      </div>
    )
  }

  if (!catalogue) {
    return (
      <div className="max-w-4xl mx-auto">
        <div className="panel p-10 text-center">
          <p className="text-[12px] text-[var(--text-muted)]">loading the score catalogue…</p>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4 max-w-5xl">
      <div className="panel">
        <div className="panel-header">
          <div className="flex items-center gap-2">
            <Calculator className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <h3 className="panel-title">Clinical scores</h3>
          </div>
          <span className="badge">{catalogue.length} published rules</span>
        </div>

        <div className="grid md:grid-cols-[220px_1fr] gap-0">
          {/* the catalogue */}
          <nav
            className="p-2 md:border-r space-y-2 max-h-[70vh] overflow-y-auto"
            style={{ borderColor: 'var(--border-soft)' }}
            aria-label="Clinical scores"
          >
            <label className="flex items-center gap-1.5 px-1 pb-1">
              <Search
                className="w-3 h-3 flex-shrink-0"
                style={{ color: 'var(--text-faint)' }}
                aria-hidden="true"
              />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="find a score"
                aria-label="Find a clinical score"
                className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1 text-[11px] text-[var(--text)]"
              />
            </label>
            {grouped.length === 0 && (
              <p className="px-2 py-1 text-[11px] text-[var(--text-faint)]">
                no score matches that name.
              </p>
            )}
            {grouped.map(([category, scores]) => (
              <div key={category}>
                <p className="px-2 py-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">
                  {category}
                </p>
                {scores.map((score) => (
                  <button
                    key={score.id}
                    onClick={() => setSelectedId(score.id)}
                    aria-current={score.id === selectedId}
                    className="w-full text-left px-2 py-1.5 rounded-[3px] text-[11.5px] transition-colors"
                    style={{
                      background:
                        score.id === selectedId ? 'var(--chrome-2)' : 'transparent',
                      color:
                        score.id === selectedId
                          ? 'var(--text)'
                          : 'var(--text-muted)',
                    }}
                  >
                    {score.name}
                  </button>
                ))}
              </div>
            ))}
          </nav>

          {/* the form */}
          <div className="p-4 min-w-0">
            {selected && (
              <>
                <div className="mb-3">
                  <h4 className="text-[13px] text-[var(--text)]">{selected.name}</h4>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5">{selected.summary}</p>
                </div>

                <div className="grid sm:grid-cols-2 gap-3">
                  {selected.inputs.map((field) => (
                    <ScoreFieldInput
                      key={field.id}
                      field={field}
                      value={values[field.id]}
                      onChange={(value) =>
                        setValues((current) => ({ ...current, [field.id]: value }))
                      }
                    />
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-2 mt-4">
                  <button
                    onClick={() => void calculate()}
                    disabled={busy}
                    className="btn-primary px-3 disabled:opacity-40"
                  >
                    {busy ? 'Calculating…' : 'Calculate'}
                  </button>
                  <button
                    onClick={() => void keep()}
                    disabled={busy || !result || !patientId}
                    className="btn-secondary px-3 disabled:opacity-40"
                  >
                    Keep in the record
                  </button>
                  <button
                    onClick={() => {
                      setValues(defaultFormValues(selected))
                      setResult(null)
                      setError('')
                      setSavedNote('')
                    }}
                    className="btn-secondary px-3"
                  >
                    Clear
                  </button>
                  {!patientId && (
                    <span className="text-[10.5px] text-[var(--text-faint)]">
                      select a patient to keep a score
                    </span>
                  )}
                </div>

                {error && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 mt-3 p-2.5 text-[11.5px]"
                    style={{
                      border: '1px solid rgba(209,85,85,0.3)',
                      borderRadius: 3,
                      background: 'rgba(209,85,85,0.06)',
                      color: 'var(--text)',
                    }}
                  >
                    <AlertCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" style={{ color: 'var(--bad)' }} aria-hidden="true" />
                    <span>{error}</span>
                  </div>
                )}

                {savedNote && (
                  <p className="flex items-center gap-1.5 mt-3 text-[11px] text-[var(--text-muted)]">
                    <CheckCircle className="w-3.5 h-3.5" style={{ color: 'var(--good)' }} aria-hidden="true" />
                    {savedNote}
                  </p>
                )}

                <div aria-live="polite">
                  {result && <ScoreResult result={result} />}
                </div>
              </>
            )}
          </div>
        </div>

        <div className="px-4 py-2.5 text-[10.5px] text-[var(--text-faint)] flex items-start gap-2" style={{ borderTop: '1px solid var(--border-soft)' }}>
          <Info className="w-3 h-3 mt-0.5 flex-shrink-0" aria-hidden="true" />
          <p>
            A score is the published rule applied to the inputs. It is not a
            measurement, it is not a diagnosis and it does not decide treatment.
            Confirm the inputs and the band before acting on them.
          </p>
        </div>
      </div>

      {/* the scores of this patient */}
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Scores in the record</h3>
          <span className="badge">{stored.length}</span>
        </div>
        <div className="p-3 space-y-2">
          {stored.length === 0 ? (
            <p className="text-[12px] text-[var(--text-faint)]">
              no score kept for this patient yet — calculate one above and keep it.
            </p>
          ) : (
            stored.map((record) => (
              <div key={record.id} className="inset-well p-2.5 flex items-start gap-2">
                <div className="flex-1 min-w-0">
                  <div className="flex flex-wrap items-baseline gap-2">
                    <p className="text-[12px] text-[var(--text)]">{record.name}</p>
                    <span className="badge mono">
                      {record.result?.score_display ?? '—'}
                    </span>
                    {record.result?.band && <span className="badge">{record.result.band}</span>}
                    <span className="text-[10px] text-[var(--text-faint)] mono">
                      {(record.computed_at ?? '').slice(0, 10)}
                    </span>
                  </div>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5">
                    {record.result?.detail ?? '—'}
                  </p>
                  <p className="text-[10px] text-[var(--text-faint)] mt-1 break-words">
                    inputs: {JSON.stringify(record.inputs)}
                  </p>
                </div>
                <button
                  onClick={() => void remove(record.id)}
                  className="p-1.5 rounded-[3px] hover:bg-[var(--chrome-2)]"
                  aria-label={`remove ${record.name} from the record`}
                  title="Remove from the record"
                >
                  <Trash2 className="w-3.5 h-3.5" style={{ color: 'var(--text-faint)' }} />
                </button>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  )
}

function ScoreFieldInput({
  field,
  value,
  onChange,
}: {
  field: ScoreField
  value: FormValues[string] | undefined
  onChange: (value: string | boolean) => void
}) {
  const label = (
    <span className="block text-[10.5px] text-[var(--text-muted)] mb-1">
      {field.label}
      {field.unit ? <span className="text-[var(--text-faint)]"> ({field.unit})</span> : null}
      {!field.optional && field.type !== 'bool' ? (
        <span style={{ color: 'var(--bad)' }}> *</span>
      ) : null}
    </span>
  )

  if (field.type === 'bool') {
    return (
      <label className="flex items-start gap-2 text-[11.5px] text-[var(--text)] py-1">
        <input
          type="checkbox"
          checked={value === true}
          onChange={(event) => onChange(event.target.checked)}
          className="mt-0.5"
        />
        <span>
          {field.label}
          {field.help ? (
            <span className="block text-[10px] text-[var(--text-faint)]">{field.help}</span>
          ) : null}
        </span>
      </label>
    )
  }

  if (field.type === 'choice') {
    return (
      <label className="block">
        {label}
        <select
          value={String(value ?? '')}
          onChange={(event) => onChange(event.target.value)}
          className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1 text-[11.5px] text-[var(--text)]"
        >
          {(field.options ?? []).map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </label>
    )
  }

  return (
    <label className="block">
      {label}
      <input
        type="number"
        value={String(value ?? '')}
        min={field.min}
        max={field.max}
        step={field.step ?? 'any'}
        onChange={(event) => onChange(event.target.value)}
        className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1 text-[11.5px] text-[var(--text)] mono"
      />
    </label>
  )
}

const STANDARD_KEYS = new Set([
  'id',
  'name',
  'category',
  'available',
  'score',
  'score_display',
  'max_score',
  'score_unit',
  'band',
  'detail',
  'components',
  'inputs',
  'notes',
  'citation',
])

function ScoreResult({ result }: { result: Record<string, any> }) {
  const extras = Object.entries(result).filter(([key]) => !STANDARD_KEYS.has(key))
  return (
    <div className="mt-4 inset-well p-3">
      <div className="flex flex-wrap items-baseline gap-2">
        <p className="text-[18px] mono text-[var(--text)]">{result.score_display ?? '—'}</p>
        <span className="badge" style={{ color: 'var(--accent)' }}>{result.band}</span>
      </div>
      <p className="text-[11.5px] text-[var(--text)] mt-1">{result.detail}</p>

      {Array.isArray(result.components) && result.components.length > 0 && (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-[10.5px]">
            <thead>
              <tr className="text-left text-[var(--text-faint)]">
                <th className="py-1 pr-2 font-medium">component</th>
                <th className="py-1 pr-2 font-medium">points</th>
                <th className="py-1 font-medium">detail</th>
              </tr>
            </thead>
            <tbody>
              {result.components.map((component: any, index: number) => (
                <tr key={index} className="text-[var(--text-muted)]" style={{ borderTop: '1px solid var(--border-soft)' }}>
                  <td className="py-1 pr-2">{component.label}</td>
                  <td className="py-1 pr-2 mono">{component.points ?? '—'}</td>
                  <td className="py-1">{component.detail ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {extras.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[10.5px] text-[var(--text-muted)]">
          {extras.map(([key, value]) => (
            <span key={key}>
              <span className="text-[var(--text-faint)]">{key.replace(/_/g, ' ')}</span>{' '}
              <span className="mono">{String(value)}</span>
            </span>
          ))}
        </div>
      )}

      {Array.isArray(result.notes) && result.notes.length > 0 && (
        <ul className="mt-2 space-y-1 text-[10.5px] text-[var(--text-faint)] list-disc pl-4">
          {result.notes.map((note: string, index: number) => (
            <li key={index}>{note}</li>
          ))}
        </ul>
      )}

      <p className="mt-2 text-[9.5px] text-[var(--text-faint)]">{result.citation}</p>
    </div>
  )
}
