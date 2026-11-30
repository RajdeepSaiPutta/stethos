import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Check, FileUp, Play, Square, Usb, X } from 'lucide-react'

import {
  detectManeuvers,
  type FlowSample,
  type Maneuver,
} from '../lib/spirometry/flow.ts'
import {
  buildSpirometryRecord,
  coachingLine,
  currentEffort,
  summariseSession,
  trailingQuiet,
  QUIET_SEC,
  type PatientInfo,
} from '../lib/spirometry/session.ts'
import {
  createDemoSource,
  createReplaySource,
  parseFlowFile,
  type CaptureSettings,
  type FlowSource,
  type PortInfo,
} from '../lib/device/flowSource.ts'
import { DEMO_PORT } from '../lib/device/deviceConstants.ts'
import { spirometryValue } from '../lib/format.ts'
import { SpirometryBalloon } from './SpirometryBalloon.tsx'
import type { DeviceProbe } from '../lib/device/sidecar.ts'

type Mode = 'device' | 'demo' | 'replay'

interface LoopShape {
  volumes: number[]
  flows: number[]
}

/**
 * The live spirometry session.
 *
 * This is where the workstation *conducts* the test: the flow comes
 * from a spirometer (or from a recorded file, or from the synthetic
 * signal), the maneuvers are found and graded while the patient blows,
 * and the technician accepts or rejects each of them.  The result is
 * the record the spirometry plugin reads.
 */
export function SpirometrySession({
  patient,
  onSave,
  onCancel,
}: {
  patient?: PatientInfo
  onSave: (record: Record<string, unknown>) => void
  onCancel: () => void
}) {
  const [mode, setMode] = useState<Mode>('demo')
  const [ports, setPorts] = useState<PortInfo[]>([])
  const [settings, setSettings] = useState<CaptureSettings>({
    port: DEMO_PORT,
    baud: 9600,
    column: null,
    pattern: null,
    scale: 1,
    sample_rate: 100,
  })
  const [status, setStatus] = useState<'idle' | 'running' | 'stopped'>('idle')
  const [error, setError] = useState<string | null>(null)
  const [maneuvers, setManeuvers] = useState<Maneuver[]>([])
  const [rejected, setRejected] = useState<boolean[]>([])
  const [live, setLive] = useState<LoopShape>({ volumes: [], flows: [] })
  const [sampleCount, setSampleCount] = useState(0)
  const [showSettings, setShowSettings] = useState(false)
  const [replayLabel, setReplayLabel] = useState<string | null>(null)
  const [probe, setProbe] = useState<DeviceProbe | null>(null)
  const [probing, setProbing] = useState(false)
  // A port that the machine does not list can still be typed in: some
  // serial ports are not enumerated, and a technician who knows the
  // path of the port should not be told that the device does not exist.
  const [typedPort, setTypedPort] = useState('')

  const samplesRef = useRef<FlowSample[]>([])
  const sourceRef = useRef<FlowSource | null>(null)
  const lastAnalysisRef = useRef(0)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  // -- the sources --------------------------------------------------------

  const listPorts = useCallback(async () => {
    try {
      const { listSpirometerPorts } = await import('../lib/device/sidecar.ts')
      setPorts(await listSpirometerPorts())
    } catch {
      // The sidecar is not there (the browser dev server, for instance).
      // The synthetic signal still works.
      setPorts([])
    }
  }, [])

  useEffect(() => {
    void listPorts()
  }, [listPorts])

  const stopSource = useCallback(async () => {
    const source = sourceRef.current
    sourceRef.current = null
    if (source) await source.stop()
  }, [])

  const analyse = useCallback((force = false) => {
    const samples = samplesRef.current
    if (!samples.length) return
    const now = Date.now()
    if (!force && now - lastAnalysisRef.current < 150) return
    lastAnalysisRef.current = now

    const found = detectManeuvers(samples)
    const quiet = trailingQuiet(samples)
    // While the patient is still blowing the last effort is not a
    // maneuver yet - it becomes one when the signal goes quiet.
    const complete = quiet >= QUIET_SEC ? found : found.slice(0, -1)

    setManeuvers((previous) => {
      if (previous.length === complete.length) return previous
      return complete
    })
    setRejected((previous) => {
      const next = [...previous]
      while (next.length < complete.length) next.push(false)
      return next.slice(0, complete.length)
    })

    const current = found[found.length - 1]
    setLive(
      current
        ? { volumes: current.volumes, flows: current.flows }
        : { volumes: [], flows: [] },
    )
  }, [])

  const onSample = useCallback(
    (sample: FlowSample) => {
      samplesRef.current.push(sample)
      setSampleCount(samplesRef.current.length)
      analyse()
    },
    [analyse],
  )

  /**
   * The settings the device is read with.
   *
   * The port that was typed in wins over the one that was picked from
   * the list.
   */
  const deviceSettings = useMemo<CaptureSettings>(
    () => ({ ...settings, port: typedPort.trim() || settings.port }),
    [settings, typedPort],
  )

  const start = useCallback(async () => {
    setError(null)
    samplesRef.current = []
    setManeuvers([])
    setRejected([])
    setLive({ volumes: [], flows: [] })
    setSampleCount(0)
    lastAnalysisRef.current = 0

    const handlers = {
      onSample,
      onStatus: (value: string) =>
        // "connecting" is not "stopped": the capture is being opened.
        setStatus(value === 'stopped' ? 'stopped' : 'running'),
      onError: (message: string) => setError(message),
      onEnd: () => {
        analyse(true)
        setStatus('stopped')
      },
    }

    try {
      let source: FlowSource
      if (mode === 'demo') {
        source = createDemoSource(handlers, { rate: settings.sample_rate })
      } else if (mode === 'device') {
        const { createDeviceSource } = await import('../lib/device/sidecar.ts')
        source = createDeviceSource(deviceSettings, handlers)
      } else {
        throw new Error('choose a recorded file first')
      }
      sourceRef.current = source
      setStatus('running')
      await source.start()
    } catch (cause) {
      setStatus('stopped')
      setError(cause instanceof Error ? cause.message : String(cause))
    }
  }, [analyse, deviceSettings, mode, onSample])

  const stop = useCallback(async () => {
    await stopSource()
    analyse(true)
    setStatus('stopped')
  }, [analyse, stopSource])

  /**
   * Check the device before the patient blows into it.
   *
   * The port is opened for a few seconds and the answer says what the
   * device sent.  The flow column, the unit factor and the baud rate
   * are then set from what the device really sends, and not from a
   * guess at the bedside.
   */
  const checkDevice = useCallback(async () => {
    setProbing(true)
    setProbe(null)
    try {
      const { probeSpirometer } = await import('../lib/device/sidecar.ts')
      setProbe(await probeSpirometer(deviceSettings, 3))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setProbing(false)
    }
  }, [deviceSettings])

  const playFile = useCallback(
    async (file: File) => {
      setError(null)
      try {
        const text = await file.text()
        const samples = parseFlowFile(text)
        samplesRef.current = []
        setManeuvers([])
        setRejected([])
        setSampleCount(0)
        setReplayLabel(file.name)
        const handlers = {
          onSample,
          onStatus: (value: string) => setStatus(value === 'running' ? 'running' : 'stopped'),
          onError: (message: string) => setError(message),
          onEnd: () => {
            analyse(true)
            setStatus('stopped')
          },
        }
        const source = createReplaySource(samples, file.name, handlers)
        sourceRef.current = source
        setMode('replay')
        setStatus('running')
        await source.start()
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : String(cause))
        setStatus('idle')
      }
    },
    [analyse, onSample],
  )

  useEffect(() => {
    return () => {
      void stopSource()
    }
  }, [stopSource])

  // -- the result ---------------------------------------------------------

  const summary = useMemo(
    () => summariseSession(maneuvers, rejected),
    [maneuvers, rejected],
  )

  const save = useCallback(() => {
    if (!summary.best) {
      setError('there is no maneuver to save yet')
      return
    }
    onSave(
      buildSpirometryRecord(summary, patient ?? {}, {
        source: mode,
        device: mode === 'device' ? deviceSettings.port : null,
      }),
    )
  }, [deviceSettings.port, mode, onSave, patient, summary])

  const coaching = useMemo(
    () =>
      coachingLine(
        samplesRef.current,
        currentEffort(samplesRef.current),
        maneuvers.length,
      ),
    [live, maneuvers.length, sampleCount],
  )

  const toggleRejected = (index: number) => {
    setRejected((previous) => {
      const next = [...previous]
      next[index] = !next[index]
      return next
    })
  }

  // The balloon is filled from the measured volume of the effort that
  // is running - and from nothing else.
  const balloonVolume = live.volumes.length
    ? live.volumes[live.volumes.length - 1]
    : 0

  // -- the view -----------------------------------------------------------

  const running = status === 'running'

  return (
    <div className="flex-1 flex flex-col max-w-5xl mx-auto p-4">
      <div className="mb-4 flex items-start justify-between gap-4">
        <div>
          <h2 className="text-[13px] font-medium text-white">Spirometry session</h2>
          <p className="text-[11.5px] text-[var(--text-faint)] mt-0.5">
            Conduct the test here: the flow is measured live, every effort is graded, and the
            best one is reported.
          </p>
        </div>
        <button onClick={onCancel} className="btn-ghost text-[11px]">
          Cancel
        </button>
      </div>

      <div className="flex-1 flex flex-col overflow-hidden panel" style={{ minHeight: 0 }}>
        {/* The source */}
        <div className="p-3 border-b border-[var(--border-soft)] flex flex-wrap items-center gap-2">
          <div
            className="flex gap-1 p-1 bg-[var(--inset)]"
            style={{ borderRadius: 4 }}
            role="tablist"
            aria-label="Where the flow comes from"
          >
            {(
              [
                { id: 'device', label: 'Device', icon: Usb },
                { id: 'demo', label: 'Test signal', icon: Activity },
                { id: 'replay', label: 'Recorded file', icon: FileUp },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={mode === tab.id}
                onClick={() => setMode(tab.id)}
                className={`px-2.5 py-1 text-[11px] rounded-[3px] transition-colors flex items-center gap-1.5 ${
                  mode === tab.id
                    ? 'bg-[var(--panel)] text-white shadow-sm'
                    : 'text-[var(--text-muted)] hover:text-[var(--text)]'
                }`}
              >
                <tab.icon className="w-3.5 h-3.5" aria-hidden="true" />
                {tab.label}
              </button>
            ))}
          </div>

          {mode === 'device' && (
            <>
              <select
                aria-label="The spirometer"
                value={settings.port}
                onChange={(event) =>
                  setSettings((previous) => ({ ...previous, port: event.target.value }))
                }
                className="input-field text-[11px] py-1"
              >
                {ports.length === 0 && <option value={DEMO_PORT}>no device found</option>}
                {ports.map((port) => (
                  <option key={port.device} value={port.device}>
                    {port.device} — {port.description}
                  </option>
                ))}
              </select>
              <input
                aria-label="The port of the spirometer, if it is not listed"
                value={typedPort}
                placeholder="/dev/ttyUSB0"
                onChange={(event) => setTypedPort(event.target.value)}
                className="input-field text-[11px] py-1 w-[150px] font-mono"
                title="Not every serial port is listed. Type the path of the port of the spirometer."
              />
              <button
                onClick={() => setShowSettings((value) => !value)}
                className="btn-ghost text-[11px]"
                aria-expanded={showSettings}
              >
                Device settings
              </button>
              <button
                onClick={() => void checkDevice()}
                disabled={probing}
                className="btn-secondary text-[11px]"
              >
                {probing ? 'Reading the device…' : 'Check the device'}
              </button>
            </>
          )}

          {mode === 'replay' && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,.csv,.txt"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0]
                  if (file) void playFile(file)
                  event.target.value = ''
                }}
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                className="btn-secondary text-[11px]"
              >
                <FileUp className="w-3.5 h-3.5 mr-1.5" aria-hidden="true" />
                {replayLabel ?? 'Choose a flow file'}
              </button>
            </>
          )}

          <div className="flex-1" />

          {!running ? (
            <button onClick={() => void start()} className="btn-primary text-[11px]">
              <Play className="w-3.5 h-3.5 mr-1.5" aria-hidden="true" />
              Start
            </button>
          ) : (
            <button onClick={() => void stop()} className="btn-secondary text-[11px]">
              <Square className="w-3.5 h-3.5 mr-1.5" aria-hidden="true" />
              Stop
            </button>
          )}
        </div>

        {mode === 'device' && probe && (
          <div className="p-3 border-b border-[var(--border-soft)]">
            <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide mb-1.5">
              What the device sent
            </h3>
            <p className="text-[11.5px] text-[var(--text)]">{probe.message}</p>
            <p className="text-[11px] text-[var(--text-faint)] mt-1 font-mono">
              {probe.port} · {probe.baud} baud · {probe.lines} lines · {probe.parsed} with a
              flow · {probe.rejected} skipped
            </p>
            {probe.raw.length > 0 && (
              <pre className="mt-2 p-2 text-[10.5px] font-mono text-[var(--text-muted)] overflow-x-auto"
                style={{ background: 'var(--inset)', borderRadius: 3 }}
              >
                {probe.raw.slice(0, 8).join('\n')}
              </pre>
            )}
            {probe.samples.length > 0 && (
              <p className="text-[11px] text-[var(--text-faint)] mt-1.5 font-mono">
                read as:{' '}
                {probe.samples
                  .slice(0, 4)
                  .map((sample) => `${sample.flow.toFixed(2)} L/s`)
                  .join(' · ')}
              </p>
            )}
          </div>
        )}

        {showSettings && mode === 'device' && (
          <div className="p-3 border-b border-[var(--border-soft)] grid grid-cols-2 md:grid-cols-4 gap-3">
            <label className="text-[11px] text-[var(--text-muted)]">
              Baud rate
              <input
                type="number"
                value={settings.baud}
                onChange={(event) =>
                  setSettings((previous) => ({ ...previous, baud: Number(event.target.value) }))
                }
                className="input-field mt-1 w-full"
              />
            </label>
            <label className="text-[11px] text-[var(--text-muted)]">
              Flow column
              <input
                type="number"
                value={settings.column ?? ''}
                placeholder="guess"
                onChange={(event) =>
                  setSettings((previous) => ({
                    ...previous,
                    column: event.target.value === '' ? null : Number(event.target.value),
                  }))
                }
                className="input-field mt-1 w-full"
              />
            </label>
            <label className="text-[11px] text-[var(--text-muted)]">
              Unit factor (→ L/s)
              <input
                type="number"
                step="0.001"
                value={settings.scale}
                onChange={(event) =>
                  setSettings((previous) => ({ ...previous, scale: Number(event.target.value) }))
                }
                className="input-field mt-1 w-full"
              />
            </label>
            <label className="text-[11px] text-[var(--text-muted)]">
              Sample rate (Hz)
              <input
                type="number"
                value={settings.sample_rate}
                onChange={(event) =>
                  setSettings((previous) => ({
                    ...previous,
                    sample_rate: Number(event.target.value),
                  }))
                }
                className="input-field mt-1 w-full"
              />
            </label>
            <label className="text-[11px] text-[var(--text-muted)] md:col-span-4">
              Sample pattern (regular expression, named group “flow”, optional “time”)
              <input
                type="text"
                value={settings.pattern ?? ''}
                placeholder="t=(?P<time>[\d.]+) f=(?P<flow>[-[\d.]+)"
                onChange={(event) =>
                  setSettings((previous) => ({
                    ...previous,
                    pattern: event.target.value === '' ? null : event.target.value,
                  }))
                }
                className="input-field mt-1 w-full font-mono text-[11px]"
              />
            </label>
          </div>
        )}

        {/* The live part */}
        <div className="flex-1 overflow-y-auto p-4 grid grid-cols-1 lg:grid-cols-[1.4fr_1fr] gap-4">
          <section className="space-y-3">
            <div className="panel-inset p-3">
              <div className="flex items-baseline justify-between mb-2">
                <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide">
                  Flow-volume loop
                </h3>
                <span className="text-[11px] font-mono text-[var(--text-faint)]">
                  {sampleCount} samples
                </span>
              </div>
              <LoopChart shape={live} />
            </div>

            <div className="panel-inset p-3">
              <div className="flex items-baseline justify-between mb-2">
                <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide">
                  The balloon
                </h3>
                <span className="text-[11px] font-mono text-[var(--text-faint)]">
                  the air the patient expired
                </span>
              </div>
              <SpirometryBalloon
                volumeL={balloonVolume}
                caption={
                  running
                    ? 'It fills while the patient blows and holds the volume of the last effort.'
                    : 'It holds the volume of the last effort.'
                }
              />
            </div>

            <div
              className="panel-inset p-3"
              role="status"
              aria-live="polite"
              aria-atomic="true"
            >
              <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide mb-1.5">
                Coaching
              </h3>
              <p className="text-[13px] text-white">{coaching}</p>
            </div>

            {error && (
              <div
                className="p-3 rounded-[3px] text-[11.5px]"
                style={{ background: 'rgba(209, 85, 85, 0.12)', color: 'var(--bad)' }}
                role="alert"
              >
                {error}
              </div>
            )}
          </section>

          <section className="space-y-3">
            <div className="panel-inset p-3">
              <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide mb-2">
                Maneuvers
              </h3>
              {maneuvers.length === 0 ? (
                <p className="text-[11.5px] text-[var(--text-faint)]">
                  No effort yet. The patient should breathe in fully and blow out as hard and as
                  fast as they can.
                </p>
              ) : (
                <ul className="space-y-1.5">
                  {maneuvers.map((maneuver, index) => (
                    <li
                      key={maneuver.index}
                      className="flex items-center gap-2 text-[11.5px] font-mono"
                    >
                      <span className="text-[var(--text-faint)] w-8">#{index + 1}</span>
                      <span className="text-white w-16">
                        {maneuver.fvc.toFixed(2)} L
                      </span>
                      <span className="text-[var(--text-muted)] w-16">
                        {maneuver.fev1.toFixed(2)} L
                      </span>
                      <GradeBadge grade={maneuver.quality.grade} />
                      <button
                        onClick={() => toggleRejected(index)}
                        className="ml-auto btn-ghost text-[11px] px-1.5 py-0.5"
                        aria-pressed={rejected[index] === true}
                        title={rejected[index] ? 'Use this maneuver' : 'Reject this maneuver'}
                      >
                        {rejected[index] ? (
                          <X className="w-3.5 h-3.5" aria-hidden="true" />
                        ) : (
                          <Check className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                        <span className="sr-only">
                          {rejected[index]
                            ? `Use maneuver ${index + 1}`
                            : `Reject maneuver ${index + 1}`}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {maneuvers.some((maneuver) => maneuver.quality.issues.length > 0) && (
                <ul className="mt-2 space-y-0.5">
                  {maneuvers.flatMap((maneuver, index) =>
                    maneuver.quality.issues.map((issue) => (
                      <li key={`${index}-${issue}`} className="text-[11px] text-[var(--warn)]">
                        #{index + 1}: {issue}
                      </li>
                    )),
                  )}
                </ul>
              )}
            </div>

            <div className="panel-inset p-3">
              <h3 className="text-[11px] font-medium text-[var(--text-muted)] uppercase tracking-wide mb-2">
                Repeatability
              </h3>
              <p
                className="text-[11.5px]"
                style={{ color: summary.repeatability.pass ? 'var(--good)' : 'var(--text-muted)' }}
              >
                {summary.repeatability.message}
              </p>
              {summary.repeatability.issues.length > 0 && (
                <ul className="mt-1 space-y-0.5">
                  {summary.repeatability.issues.map((issue) => (
                    <li key={issue} className="text-[11px] text-[var(--warn)]">
                      {issue}
                    </li>
                  ))}
                </ul>
              )}
              {summary.best && (
                <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11.5px] font-mono">
                  <dt className="text-[var(--text-faint)]">FVC</dt>
                  <dd className="text-white">{spirometryValue('FVC', summary.parameters.FVC)}</dd>
                  <dt className="text-[var(--text-faint)]">FEV₁</dt>
                  <dd className="text-white">{spirometryValue('FEV1', summary.parameters.FEV1)}</dd>
                  <dt className="text-[var(--text-faint)]">FEV₁/FVC</dt>
                  <dd className="text-white">
                    {spirometryValue('FEV1_FVC', summary.parameters.FEV1_FVC)}
                  </dd>
                  <dt className="text-[var(--text-faint)]">PEF</dt>
                  <dd className="text-white">{spirometryValue('PEF', summary.parameters.PEF)}</dd>
                </dl>
              )}
            </div>
          </section>
        </div>

        <div className="p-4 border-t border-[var(--border-soft)] flex items-center justify-between">
          <p className="text-[11px] text-[var(--text-faint)]">
            The values are measured, not estimated. The obstruction pattern that comes back is
            from a model trained on synthetic traces and is not clinically validated.
          </p>
          <div className="flex gap-2">
            <button
              onClick={save}
              disabled={!summary.best}
              className="btn-primary text-[11px]"
            >
              Save the session
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// the small parts
// ---------------------------------------------------------------------------

function GradeBadge({ grade }: { grade: string }) {
  const color =
    grade === 'A' || grade === 'B'
      ? 'var(--good)'
      : grade === 'C' || grade === 'D'
        ? 'var(--warn)'
        : 'var(--bad)'
  return (
    <span
      className="px-1.5 py-0.5 rounded-[2px] text-[10.5px] font-mono"
      style={{ background: 'var(--inset)', color }}
      title={`Grade ${grade} (ATS/ERS 2019)`}
    >
      {grade}
    </span>
  )
}

/** The flow-volume loop, drawn as it is measured. */
function LoopChart({ shape }: { shape: LoopShape }) {
  const width = 420
  const height = 220
  const padding = { left: 34, right: 12, top: 12, bottom: 26 }

  const maxVolume = Math.max(...shape.volumes, 1)
  const maxFlow = Math.max(...shape.flows.map((flow) => Math.abs(flow)), 1)

  const x = (volume: number) =>
    padding.left + (volume / maxVolume) * (width - padding.left - padding.right)
  const y = (flow: number) =>
    height -
    padding.bottom -
    (Math.abs(flow) / maxFlow) * (height - padding.top - padding.bottom)

  const path = shape.volumes
    .map((volume, index) => {
      const flow = shape.flows[index] ?? 0
      return `${index === 0 ? 'M' : 'L'}${x(volume).toFixed(1)},${y(flow).toFixed(1)}`
    })
    .join(' ')

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full"
      style={{ maxHeight: 260 }}
      role="img"
      aria-label="The flow-volume loop of the current effort"
    >
      <line
        x1={padding.left}
        y1={height - padding.bottom}
        x2={width - padding.right}
        y2={height - padding.bottom}
        stroke="var(--border-bright)"
        strokeWidth="1"
      />
      <line
        x1={padding.left}
        y1={padding.top}
        x2={padding.left}
        y2={height - padding.bottom}
        stroke="var(--border-bright)"
        strokeWidth="1"
      />
      {path && (
        <path d={path} fill="none" stroke="var(--accent)" strokeWidth="1.75" strokeLinejoin="round" />
      )}
      <text
        x={padding.left}
        y={height - padding.bottom + 14}
        fontSize="10"
        fill="var(--text-faint)"
      >
        0
      </text>
      <text
        x={width - padding.right}
        y={height - padding.bottom + 14}
        fontSize="10"
        fill="var(--text-faint)"
        textAnchor="end"
      >
        {maxVolume.toFixed(1)} L
      </text>
      <text x={4} y={padding.top + 4} fontSize="10" fill="var(--text-faint)">
        {maxFlow.toFixed(1)}
      </text>
      <text
        x={4}
        y={height - padding.bottom}
        fontSize="10"
        fill="var(--text-faint)"
      >
        0
      </text>
    </svg>
  )
}

/** The flow-volume loop, drawn as it is measured. */
