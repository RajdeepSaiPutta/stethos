import { useEffect, useMemo, useState } from 'react'
import { Activity, Database, FileText, TrendingUp } from 'lucide-react'

import {
  timeline,
  timelineHasContent,
  seriesFor,
  type StoredCarePlan,
  type StoredClinicalScore,
  type StoredObservation,
  type StoredStudy,
  type Timeline,
} from '../lib/records'

/** The lines of the timeline, and how they are labelled. */
const TRACKS = [
  { code: '19905-7', label: 'FEV₁', unit: 'L', digits: 2 },
  { code: '19900-8', label: 'FVC', unit: 'L', digits: 2 },
  { code: '19898-4', label: 'FEV₁/FVC', unit: '%', digits: 0 },
] as const

const MODALITY_LABEL: Record<string, string> = {
  breath: 'breath',
  cxr: 'x-ray',
  spirometry: 'spirometry',
  ct_emphysema: 'CT emphysema',
  ct_quant: 'CT quantification',
  sleep_staging: 'sleep staging',
  adherence: 'inhaler adherence',
  prognostication: 'survival prognosis',
  classical_cv: 'CT measurements',
}

/**
 * The timeline of a patient (W2-04).
 *
 * The lines are the values the devices **measured**, in the order they
 * were measured. Nothing here is a forecast: the longitudinal
 * trajectory model was removed from the project because it had no
 * trained weights (W7-22), and a line that a model made up would be
 * worse than no line at all.
 *
 * The record comes from the store of the machine (the sidecar's SQLite
 * file). When the store cannot be reached the panel says so — the
 * history of the browser profile is still there, in the History view.
 */
export function TimelinePanel({ patientId }: { patientId: string }) {
  const [data, setData] = useState<Timeline | null>(null)
  const [state, setState] = useState<'loading' | 'ready' | 'unreachable' | 'empty'>('loading')

  useEffect(() => {
    let cancelled = false
    if (!patientId) {
      setState('empty')
      setData(null)
      return () => { cancelled = true }
    }
    setState('loading')
    timeline(patientId).then((answer) => {
      if (cancelled) return
      if (!answer) {
        setState('unreachable')
        return
      }
      setData(answer)
      // A plan is part of the record too. A patient with a care plan and
      // no examination yet is not a patient with nothing recorded, and
      // the panel must not say so.
      setState(timelineHasContent(answer) ? 'ready' : 'empty')
    })
    return () => { cancelled = true }
  }, [patientId])

  const measured = useMemo(
    () => (data?.observations ?? []).filter((observation) => observation.measured),
    [data],
  )

  if (state === 'loading') {
    return (
      <div className="max-w-4xl mx-auto">
        <div className="panel p-10 text-center">
          <p className="text-[12px] text-[var(--text-muted)]">reading the record of this patient…</p>
        </div>
      </div>
    )
  }

  if (state === 'unreachable') {
    return (
      <div className="max-w-4xl mx-auto">
        <div className="panel p-10 text-center space-y-2">
          <Database className="w-6 h-6 mx-auto text-[var(--text-faint)]" strokeWidth={1.6} />
          <p className="text-[12.5px] text-[var(--text-muted)]">the record store of this machine did not answer</p>
          <p className="text-[11.5px] text-[var(--text-faint)] max-w-md mx-auto leading-relaxed">
            the timeline is read from the SQLite file of the machine, which the sidecar
            writes. the history of this browser profile is still in the History view.
          </p>
        </div>
      </div>
    )
  }

  if (state === 'empty' || !data) {
    return (
      <div className="max-w-4xl mx-auto">
        <div className="panel p-10 text-center space-y-2">
          <Activity className="w-6 h-6 mx-auto text-[var(--text-faint)]" strokeWidth={1.6} />
          <p className="text-[12.5px] text-[var(--text-muted)]">nothing recorded for this patient yet</p>
          <p className="text-[11.5px] text-[var(--text-faint)] max-w-md mx-auto leading-relaxed">
            every examination that is run for this patient is written to the record of
            the machine, and every value that a device measured becomes a point of the
            timeline.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="max-w-4xl mx-auto space-y-3 animate-fade-in">
      {data.observations.length > 0 ? (
        <div className="panel">
          <div className="panel-header" style={{ background: 'var(--panel)' }}>
            <span className="flex items-center gap-2">
              <TrendingUp className="w-3.5 h-3.5 text-[var(--accent)]" />
              <span className="panel-title">Timeline · {patientId}</span>
            </span>
            <span className="mono text-[10px] text-[var(--text-faint)]">
              {data.studies.length} examinations · {measured.length} measured values
            </span>
          </div>

          <div className="p-3.5 grid grid-cols-1 sm:grid-cols-3 gap-3">
            {TRACKS.map((track) => (
              <Track
                key={track.code}
                label={track.label}
                unit={track.unit}
                digits={track.digits}
                points={seriesFor(data.observations, track.code)}
              />
            ))}
          </div>

          <p className="px-3.5 pb-3 text-[10.5px] text-[var(--text-faint)]">
            the values the devices measured, in the order they were measured. this is the
            record of the patient, not a forecast — the model that was supposed to predict
            the trajectory had no trained weights and was removed.
          </p>
        </div>
      ) : (
        <div className="panel p-3.5">
          <p className="text-[11.5px] text-[var(--text-muted)]">
            no examination has been recorded for this patient yet, so there is no line to
            draw.
          </p>
        </div>
      )}

      <MeasurementTable observations={data.observations} />

      <ClinicalScoreList scores={data.clinical_scores ?? []} />

      <CarePlanList plans={data.care_plans ?? []} />

      <StudyList studies={data.studies} />
    </div>
  )
}

/**
 * The clinical scores of the patient.
 *
 * A score is **derived**, not measured: it is a published rule applied
 * to the inputs of the patient. The card says so, and the inputs are
 * printed with the number so that the reader can check the arithmetic.
 */
function ClinicalScoreList({ scores }: { scores: StoredClinicalScore[] }) {
  if (scores.length === 0) return null
  return (
    <div className="panel p-3.5 space-y-2">
      <p className="section-title">clinical scores</p>
      {scores.map((record) => (
        <div key={record.id} className="inset-well p-2.5 space-y-1">
          <div className="flex flex-wrap items-baseline gap-2">
            <p className="text-[12px] text-[var(--text)]">{record.name}</p>
            <span className="badge mono">{record.result?.score_display ?? '—'}</span>
            {record.result?.band && <span className="badge">{record.result.band}</span>}
            <span className="mono text-[10px] text-[var(--text-faint)] ml-auto">
              {(record.computed_at ?? '').slice(0, 10)}
            </span>
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            {record.result?.detail ?? '—'}
          </p>
        </div>
      ))}
      <p className="text-[10.5px] text-[var(--text-faint)]">
        derived from published rules — not measurements, and not treatment decisions.
      </p>
    </div>
  )
}

/**
 * The care plan of the patient.
 *
 * A plan states clinical intent, and the app does not infer intent: the
 * text below is the one the clinician wrote, printed as it was written.
 * A withdrawn plan stays in the record and is shown as withdrawn - it
 * does not go into the export, and the card says so, because a plan
 * that quietly disappeared would look like a plan that never existed.
 */
function CarePlanList({ plans }: { plans: StoredCarePlan[] }) {
  if (plans.length === 0) return null

  const active = plans.filter((plan) => plan.status !== 'revoked')
  const withdrawn = plans.filter((plan) => plan.status === 'revoked')

  return (
    <div className="panel p-3.5 space-y-3">
      <p className="section-title">care plan</p>

      {active.length === 0 && (
        <p className="text-[11.5px] text-[var(--text-muted)]">
          every plan written for this patient has been withdrawn. a withdrawn plan stays in
          the record and does not go into the export.
        </p>
      )}

      {active.map((plan) => (
        <div key={plan.id} className="inset-well p-3 space-y-1.5">
          <div className="flex items-baseline justify-between gap-3">
            <p className="text-[12px] text-[var(--text)] font-medium">
              {plan.title || 'care plan'}
            </p>
            <span className="mono text-[10px] text-[var(--text-faint)] shrink-0">
              {plan.author ? `${plan.author} · ` : ''}
              {(plan.updated_at || plan.created_at || '').slice(0, 10)}
            </span>
          </div>
          <p className="text-[11.5px] text-[var(--text-muted)] whitespace-pre-wrap">
            {plan.intent}
          </p>
        </div>
      ))}

      {withdrawn.length > 0 && (
        <details className="text-[11px] text-[var(--text-faint)]">
          <summary className="cursor-pointer">
            {withdrawn.length} withdrawn {withdrawn.length === 1 ? 'plan' : 'plans'}
          </summary>
          <div className="space-y-2 mt-2">
            {withdrawn.map((plan) => (
              <div key={plan.id} className="inset-well p-2.5 space-y-1 opacity-70">
                <p className="text-[11.5px] text-[var(--text-muted)]">
                  {plan.title || 'care plan'}{' '}
                  <span className="mono text-[10px]">· withdrawn</span>
                </p>
                <p className="text-[11px] text-[var(--text-faint)] whitespace-pre-wrap">
                  {plan.intent}
                </p>
              </div>
            ))}
          </div>
        </details>
      )}

      <p className="text-[10.5px] text-[var(--text-faint)] flex items-start gap-1.5">
        <FileText className="w-3 h-3 mt-0.5 shrink-0" aria-hidden="true" />
        written by the clinician — the app does not propose a plan, and the export carries
        it as a FHIR CarePlan exactly as it was written.
      </p>
    </div>
  )
}

/** One line of the timeline. */
function Track({
  label,
  unit,
  digits,
  points,
}: {
  label: string
  unit: string
  digits: number
  points: Array<{ at: string; value: number }>
}) {
  const width = 220
  const height = 56
  const padding = 6

  const path = useMemo(() => {
    if (points.length === 0) return ''
    if (points.length === 1) {
      const y = height / 2
      return `M ${padding} ${y} L ${width - padding} ${y}`
    }
    const values = points.map((point) => point.value)
    const min = Math.min(...values)
    const max = Math.max(...values)
    const span = max - min || 1
    return points
      .map((point, index) => {
        const x = padding + (index / (points.length - 1)) * (width - 2 * padding)
        const y = height - padding - ((point.value - min) / span) * (height - 2 * padding)
        return `${index === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
      })
      .join(' ')
  }, [points])

  const last = points[points.length - 1]

  return (
    <div className="inset-well p-2.5" style={{ borderRadius: 3 }}>
      <div className="flex items-baseline justify-between">
        <span className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">{label}</span>
        <span className="mono text-[12px] text-white">
          {last ? `${last.value.toFixed(digits)} ${unit}` : '—'}
        </span>
      </div>
      {points.length > 0 ? (
        <>
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full mt-1.5"
            role="img"
            aria-label={`${label}: ${points.length} measurements`}
            preserveAspectRatio="none"
          >
            <path d={path} fill="none" stroke="var(--accent)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
            {points.map((point, index) => {
              const values = points.map((p) => p.value)
              const min = Math.min(...values)
              const max = Math.max(...values)
              const span = max - min || 1
              const x = padding + (index / Math.max(1, points.length - 1)) * (width - 2 * padding)
              const y = height - padding - ((point.value - min) / span) * (height - 2 * padding)
              return (
                <circle
                  key={`${point.at}-${index}`}
                  cx={x}
                  cy={y}
                  r={2}
                  fill="var(--accent)"
                />
              )
            })}
          </svg>
          <p className="mono text-[9px] text-[var(--text-faint)] mt-0.5">
            {points.length} measurement{points.length === 1 ? '' : 's'}
            {points.length > 1 ? ` · ${formatDay(points[0].at)} → ${formatDay(points[points.length - 1].at)}` : ''}
          </p>
        </>
      ) : (
        <p className="text-[10.5px] text-[var(--text-faint)] mt-2">nothing measured yet</p>
      )}
    </div>
  )
}

/** Every value of the record, newest first. */
function MeasurementTable({ observations }: { observations: StoredObservation[] }) {
  if (observations.length === 0) return null
  const rows = [...observations].reverse()

  return (
    <div className="panel">
      <div className="panel-header" style={{ background: 'var(--panel)' }}>
        <span className="panel-title">Measurements</span>
        <span className="mono text-[10px] text-[var(--text-faint)]">{rows.length}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse">
          <thead>
            <tr>
              <th className="text-left px-3.5 py-2 text-[10px] uppercase tracking-wider text-[var(--text-faint)] font-normal">when</th>
              <th className="text-left px-3.5 py-2 text-[10px] uppercase tracking-wider text-[var(--text-faint)] font-normal">value</th>
              <th className="text-right px-3.5 py-2 text-[10px] uppercase tracking-wider text-[var(--text-faint)] font-normal">number</th>
              <th className="text-right px-3.5 py-2 text-[10px] uppercase tracking-wider text-[var(--text-faint)] font-normal">kind</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((observation) => (
              <tr key={observation.id} className="table-row-hover">
                <td className="px-3.5 py-1.5 mono text-[10.5px] text-[var(--text-faint)]">
                  {formatDay(observation.observed_at ?? '')}
                </td>
                <td className="px-3.5 py-1.5 text-[11px] text-[var(--text-muted)]">
                  {observation.display ?? observation.code}
                </td>
                <td className="px-3.5 py-1.5 text-right mono text-[11.5px] text-[var(--text)]">
                  {observation.value != null ? `${observation.value.toFixed(2)} ${observation.unit ?? ''}` : '—'}
                </td>
                <td className="px-3.5 py-1.5 text-right">
                  <span className={`badge ${observation.measured ? 'badge-success' : 'badge-warning'}`}>
                    {observation.measured ? 'measured' : "model's estimate"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** The examinations of the patient, newest first. */
function StudyList({ studies }: { studies: StoredStudy[] }) {
  if (studies.length === 0) return null

  return (
    <div className="panel">
      <div className="panel-header" style={{ background: 'var(--panel)' }}>
        <span className="panel-title">Examinations</span>
        <span className="mono text-[10px] text-[var(--text-faint)]">{studies.length}</span>
      </div>
      {studies.map((study) => (
        <div
          key={study.id}
          className="table-row-hover flex items-center gap-3 px-3.5 py-2"
          style={{ borderTop: '1px solid var(--border-soft)' }}
        >
          <span className="mono text-[10.5px] text-[var(--text-faint)] w-28 flex-shrink-0">
            {formatDay(study.performed_at ?? '')}
          </span>
          <span className="badge badge-neutral flex-shrink-0">
            {MODALITY_LABEL[study.modality] ?? study.modality}
          </span>
          <span className="flex-1 min-w-0 text-[11.5px] text-[var(--text-muted)] truncate">
            {study.summary ?? 'summary not recorded'}
          </span>
        </div>
      ))}
    </div>
  )
}

function formatDay(iso: string): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso.slice(0, 10)
  return date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}
