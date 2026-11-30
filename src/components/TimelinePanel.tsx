import { useEffect, useMemo, useState } from 'react'
import { Activity, Database, TrendingUp } from 'lucide-react'

import {
  timeline,
  seriesFor,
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
      const hasSomething =
        answer.studies.length > 0 || answer.observations.length > 0
      setState(hasSomething ? 'ready' : 'empty')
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

      <MeasurementTable observations={data.observations} />

      <StudyList studies={data.studies} />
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
            {study.summary ?? '—'}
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
