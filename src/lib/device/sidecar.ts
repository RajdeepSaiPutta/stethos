/**
 * The spirometer that is plugged into the machine.
 *
 * The sidecar owns the serial port - it is a local process that is
 * already running and that speaks every serial port the three desktop
 * platforms have - and streams the samples.  The shell forwards them to
 * the window as Tauri events, which the window always receives.
 *
 * Nothing here leaves the machine: the samples go from the device to the
 * sidecar to the window and nowhere else.
 */

import { invoke } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'

import { insideTauri, SIDECAR_URL } from '../sidecar.ts'
import {
  toSidecarSettings,
  type CaptureSettings,
  type FlowSource,
  type FlowSourceHandlers,
  type PortInfo,
} from './flowSource.ts'

export { DEMO_PORT } from './deviceConstants.ts'

/**
 * What the device check found.
 *
 * The check opens the port for a few seconds and reports what the
 * device sent - the raw lines and the flows that were read out of
 * them.  It is how the flow column, the unit factor and the baud rate
 * are set from what the device really sends.
 */
export interface DeviceProbe {
  port: string
  baud: number
  /** True when the synthetic signal was played instead of hardware. */
  demo: boolean
  seconds: number
  /** The lines the device sent. */
  lines: number
  /** The lines that carried a flow. */
  parsed: number
  /** The lines that were skipped (a header, a status line). */
  rejected: number
  /** A sample of the raw lines. */
  raw: string[]
  /** The flows that were read out of those lines. */
  samples: { t: number; flow: number }[]
  /** What the check found, in words. */
  message: string
}

/** The serial ports of this machine, plus the synthetic test signal. */
export async function listSpirometerPorts(): Promise<PortInfo[]> {
  if (insideTauri()) {
    const result = await invoke<{ ports?: PortInfo[] }>('spirometry_ports')
    return result.ports ?? []
  }
  // Outside the shell the sidecar is reached over its own loopback
  // HTTP API - the browser preview has to be able to see the ports of
  // the machine too, or the device cannot be chosen there at all.
  const response = await fetch(`${SIDECAR_URL}/spirometry/ports`)
  if (!response.ok) {
    throw new Error(`the sidecar answered ${response.status} for the port list`)
  }
  const result = (await response.json()) as { ports?: PortInfo[] }
  return result.ports ?? []
}

/**
 * Check a device: read it for a few seconds and report what it sent.
 */
export async function probeSpirometer(
  settings: CaptureSettings,
  seconds = 3,
): Promise<DeviceProbe> {
  const payload = { ...toSidecarSettings(settings), seconds }
  if (insideTauri()) {
    return (await invoke<DeviceProbe>('spirometry_probe', {
      settings: payload,
      seconds,
    })) as DeviceProbe
  }
  const response = await fetch(`${SIDECAR_URL}/spirometry/probe`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(
      typeof body?.detail === 'string'
        ? body.detail
        : `the sidecar answered ${response.status} for the device check`,
    )
  }
  return body as DeviceProbe
}

interface SampleEvent {
  event?: string
  t?: number
  flow?: number
  message?: string
}

/**
 * A source that reads the samples of a spirometer.
 *
 * Inside the Tauri shell the samples come through the shell: the Rust
 * side opens the stream of the sidecar and forwards every sample as an
 * event of the window.  Outside the shell - the browser preview - the
 * window opens the stream of the sidecar itself, over the loopback.
 * Both ways read the same device with the same settings; the only
 * difference is the way the samples travel.
 */
export function createDeviceSource(
  settings: CaptureSettings,
  handlers: FlowSourceHandlers,
): FlowSource {
  let unlisten: UnlistenFn[] = []
  let running = false
  let stream: EventSource | null = null

  const cleanup = async (): Promise<void> => {
    for (const stop of unlisten) {
      try {
        await stop()
      } catch {
        // the window may already be gone
      }
    }
    unlisten = []
    if (stream) {
      stream.close()
      stream = null
    }
  }

  const handlePayload = (payload: SampleEvent | null): void => {
    if (!payload) return
    if (payload.event === 'stopped' || payload.event === 'error') {
      if (payload.event === 'error') {
        handlers.onError?.(payload.message ?? 'the capture failed')
      }
      return
    }
    if (typeof payload.t !== 'number' || typeof payload.flow !== 'number') return
    handlers.onSample?.({ t: payload.t, flow: payload.flow })
  }

  return {
    kind: 'device',
    label: settings.label || settings.port,
    async start() {
      if (running) return
      running = true
      handlers.onStatus?.('connecting')

      try {
        if (!insideTauri()) {
          // The browser preview: the sidecar is reached over its own
          // loopback HTTP API, exactly like every other call.
          const response = await fetch(`${SIDECAR_URL}/spirometry/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(toSidecarSettings(settings)),
          })
          const info = await response.json().catch(() => null)
          if (!response.ok) {
            throw new Error(
              typeof info?.detail === 'string'
                ? info.detail
                : `the sidecar refused the capture: ${response.status}`,
            )
          }
          handlers.onStatus?.('running')
          if (info?.demo) {
            handlers.onStatus?.('running (synthetic signal - no device is reading)')
          }
          stream = new EventSource(`${SIDECAR_URL}/spirometry/stream`)
          stream.onmessage = (event) => {
            try {
              handlePayload(JSON.parse(event.data) as SampleEvent)
            } catch {
              // a line that is not JSON is not a sample
            }
          }
          stream.onerror = () => {
            running = false
            handlers.onEnd?.()
          }
          return
        }

        // The listeners have to be in place before the stream starts,
        // or the first samples are lost.
        unlisten.push(
          await listen<SampleEvent>('spirometry-sample', (event) => {
            handlePayload(event.payload)
          }),
        )
        unlisten.push(
          await listen<string>('spirometry-error', (event) => {
            handlers.onError?.(String(event.payload))
          }),
        )
        unlisten.push(
          await listen('spirometry-ended', () => {
            running = false
            handlers.onEnd?.()
          }),
        )

        const info = await invoke<{ port?: string; demo?: boolean }>('spirometry_start', {
          settings: toSidecarSettings(settings),
        })
        handlers.onStatus?.('running')
        if (info?.demo) {
          handlers.onStatus?.('running (synthetic signal - no device is reading)')
        }
        await invoke('spirometry_stream')
      } catch (error) {
        running = false
        await cleanup()
        handlers.onError?.(error instanceof Error ? error.message : String(error))
        throw error
      }
    },
    async stop() {
      if (!running) return
      running = false
      try {
        if (insideTauri()) {
          await invoke('spirometry_stop')
        } else {
          await fetch(`${SIDECAR_URL}/spirometry/stop`, { method: 'POST' })
        }
      } catch {
        // the sidecar may already have stopped
      }
      await cleanup()
      handlers.onStatus?.('stopped')
    },
  }
}
