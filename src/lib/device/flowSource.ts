/**
 * Where the flow signal comes from.
 *
 * Three sources, one interface:
 *
 *   * **device** - a spirometer that is plugged into the machine.  The
 *     sidecar owns the serial port and streams the samples over
 *     server-sent events (see `sidecar.ts`).
 *   * **replay** - a flow file that was recorded earlier, played back
 *     at its original speed.  This is how a test from another clinic is
 *     looked at, and how the workstation is tested without a device on
 *     the desk.
 *   * **demo** - a synthetic signal, so the app can be tried out.
 *
 * The interface is the same for all three, which is what lets the
 * session component treat them alike: it only ever sees samples with a
 * time and a flow.
 */

import type { FlowSample } from '../spirometry/flow.ts'

export type { FlowSample }

export type SourceKind = 'device' | 'replay' | 'demo'

export interface PortInfo {
  /** The name of the port, or ``demo`` for the synthetic signal. */
  device: string
  description: string
  kind: string
}

/** How to read the device.  The names match the sidecar's request. */
export interface CaptureSettings {
  port: string
  baud: number
  /** The index of the flow in the line; ``null`` means "guess". */
  column: number | null
  /** A regular expression with a named group ``flow``. */
  pattern: string | null
  /** The factor that brings the value of the device into L/s. */
  scale: number
  /** The sampling rate, used when the device sends no timestamps. */
  sample_rate: number
  label?: string
}

export interface FlowSourceHandlers {
  onSample?: (sample: FlowSample) => void
  onStatus?: (status: string) => void
  onError?: (message: string) => void
  onEnd?: () => void
}

export interface FlowSource {
  readonly kind: SourceKind
  readonly label: string
  start(): Promise<void>
  stop(): Promise<void>
}

/** The settings the sidecar expects, in the spelling it uses. */
export function toSidecarSettings(settings: CaptureSettings): Record<string, unknown> {
  return {
    port: settings.port,
    baud: settings.baud,
    column: settings.column,
    pattern: settings.pattern,
    scale: settings.scale,
    sample_rate: settings.sample_rate,
    label: settings.label ?? '',
  }
}

// ---------------------------------------------------------------------------
// the flow file
// ---------------------------------------------------------------------------

interface NumberedRow {
  time: number
  flow: number
}

/**
 * Read a recorded flow file.
 *
 * Three shapes are understood, because that is what the devices and the
 * export buttons produce:
 *
 *   * JSON with a ``samples`` array of ``{t, flow}`` (or ``{time,
 *     flow}``) objects,
 *   * JSON with an array of ``[time, flow]`` pairs,
 *   * CSV with a ``time`` and a ``flow`` column, or with the two
 *     columns side by side.
 *
 * A file that holds none of these raises an error that says so - a
 * silent empty array would look like a patient who did not blow.
 */
export function parseFlowFile(text: string): FlowSample[] {
  const trimmed = text.trim()
  if (!trimmed) throw new Error('the file is empty')

  const rows = trimmed.startsWith('{') || trimmed.startsWith('[')
    ? rowsFromJson(JSON.parse(trimmed))
    : rowsFromCsv(trimmed)
  if (!rows.length) throw new Error('the file holds no flow samples')
  return rows.map(({ time, flow }) => ({ t: time, flow }))
}

function rowsFromJson(payload: unknown): NumberedRow[] {
  let list: unknown = payload
  if (payload && typeof payload === 'object' && !Array.isArray(payload)) {
    const record = payload as Record<string, unknown>
    list = record.samples ?? record.flow ?? record.data ?? record.records
    if (Array.isArray(list) && list.length && Array.isArray(list[0])) {
      // already pairs
    } else if (list && typeof list === 'object' && !Array.isArray(list)) {
      const nested = list as Record<string, unknown>
      list = nested.samples ?? nested.flow ?? nested.data
    }
  }
  if (!Array.isArray(list)) return []

  const rows: NumberedRow[] = []
  list.forEach((item, index) => {
    if (Array.isArray(item) && item.length >= 2) {
      const time = Number(item[0])
      const flow = Number(item[1])
      if (Number.isFinite(time) && Number.isFinite(flow)) rows.push({ time, flow })
      return
    }
    if (item && typeof item === 'object') {
      const record = item as Record<string, unknown>
      const flow = Number(record.flow ?? record.value ?? record.flow_lps)
      const time = Number(record.t ?? record.time ?? record.timestamp ?? index / 100)
      if (Number.isFinite(time) && Number.isFinite(flow)) rows.push({ time, flow })
    }
  })
  return rows
}

function rowsFromCsv(text: string): NumberedRow[] {
  const lines = text.split(/\r?\n/).filter((line) => line.trim().length > 0)
  if (!lines.length) throw new Error('the file is empty')

  const first = lines[0].split(',').map((part) => part.trim().toLowerCase())
  const timeIndex = first.findIndex((name) => name === 'time' || name === 't' || name === 'seconds')
  const flowIndex = first.findIndex(
    (name) => name === 'flow' || name === 'flow_lps' || name === 'flow_l_per_s' || name === 'value',
  )
  const hasHeader = timeIndex >= 0 && flowIndex >= 0

  const rows: NumberedRow[] = []
  const body = hasHeader ? lines.slice(1) : lines
  body.forEach((line) => {
    const parts = line.split(',').map((part) => part.trim())
    const time = hasHeader
      ? Number(parts[timeIndex])
      : Number(parts[0])
    const flow = hasHeader ? Number(parts[flowIndex]) : Number(parts[1])
    if (!Number.isFinite(time) || !Number.isFinite(flow)) return
    rows.push({ time, flow })
  })
  if (!rows.length) throw new Error('the file holds no flow samples')
  return rows
}

// ---------------------------------------------------------------------------
// the synthetic signal
// ---------------------------------------------------------------------------

/**
 * The synthetic signal: three inspirations, pauses and forced expirations.
 *
 * It is the same shape as the one the sidecar plays, so the analysis
 * sees a real flow-volume loop in both cases.  There are **three**
 * efforts, because the repeatability rule of the ATS/ERS standard needs
 * three maneuvers of grade A or B before it can say anything - and the
 * values differ a little, the way two good expirations do.
 */
export function demoSignal(rate = 100): FlowSample[] {
  const step = 1 / rate
  const rise = 0.11
  const samples: FlowSample[] = []
  let t = 0

  const efforts = [
    { pef: 7.4, tau: 0.85 },
    { pef: 7.2, tau: 0.88 },
    { pef: 7.6, tau: 0.83 },
  ]

  for (const { pef, tau } of efforts) {
    // The inspiration before the blow: a slow sine, negative flow.
    const inspirationStart = t
    while (t - inspirationStart < 1.6) {
      const phase = (t - inspirationStart) / 1.6
      samples.push({ t, flow: -5.6 * Math.sin(Math.PI * phase) })
      t += step
    }
    // The pause between the inspiration and the blow.
    samples.push({ t, flow: 0 })
    t += step

    // The forced expiration.
    const onset = t
    while (t - onset < 6.0) {
      const elapsed = t - onset
      const flow =
        elapsed < rise ? (pef * elapsed) / rise : pef * Math.exp(-(elapsed - rise) / tau)
      samples.push({ t, flow })
      t += step
      if (elapsed > 0.3 && flow < 0.05) break
    }
    // The rest before the next inspiration.
    samples.push({ t, flow: 0 })
    t += step
  }
  return samples
}

// ---------------------------------------------------------------------------
// the sources
// ---------------------------------------------------------------------------

/**
 * A source that plays a list of samples back at the speed they were
 * recorded at.  Both the replay file and the synthetic signal use it.
 */
export function createPlaybackSource(
  samples: FlowSample[],
  kind: SourceKind,
  label: string,
  handlers: FlowSourceHandlers,
  options: { speed?: number } = {},
): FlowSource {
  const speed = options.speed ?? 1
  let timer: ReturnType<typeof setTimeout> | null = null
  let index = 0
  let running = false

  const step = (): void => {
    if (!running) return
    if (index >= samples.length) {
      running = false
      handlers.onEnd?.()
      return
    }
    const sample = samples[index]
    index += 1
    handlers.onSample?.(sample)

    // The pause before the next sample, shortened by the speed factor.
    const next = samples[index]
    let delay = 0
    if (next) {
      delay = Math.max(0, (next.t - sample.t) * 1000) / speed
    } else {
      delay = 1000 / 100 / speed
    }
    timer = setTimeout(step, delay)
  }

  return {
    kind,
    label,
    async start() {
      if (running) return
      running = true
      index = 0
      handlers.onStatus?.('running')
      step()
    },
    async stop() {
      running = false
      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }
      handlers.onStatus?.('stopped')
    },
  }
}

/** The synthetic signal, played back in real time. */
export function createDemoSource(
  handlers: FlowSourceHandlers,
  options: { rate?: number; speed?: number } = {},
): FlowSource {
  const samples = demoSignal(options.rate ?? 100)
  return createPlaybackSource(samples, 'demo', 'synthetic test signal', handlers, {
    speed: options.speed ?? 1,
  })
}

/** A recorded flow file, played back at its original speed. */
export function createReplaySource(
  samples: FlowSample[],
  label: string,
  handlers: FlowSourceHandlers,
  options: { speed?: number } = {},
): FlowSource {
  return createPlaybackSource(samples, 'replay', label, handlers, options)
}
