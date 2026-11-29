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

import {
  toSidecarSettings,
  type CaptureSettings,
  type FlowSource,
  type FlowSourceHandlers,
  type PortInfo,
} from './flowSource.ts'

export { DEMO_PORT } from './deviceConstants.ts'

/** The serial ports of this machine, plus the synthetic test signal. */
export async function listSpirometerPorts(): Promise<PortInfo[]> {
  const result = await invoke<{ ports?: PortInfo[] }>('spirometry_ports')
  return result.ports ?? []
}

interface SampleEvent {
  event?: string
  t?: number
  flow?: number
  message?: string
}

/**
 * A source that reads the samples of a spirometer.
 */
export function createDeviceSource(
  settings: CaptureSettings,
  handlers: FlowSourceHandlers,
): FlowSource {
  let unlisten: UnlistenFn[] = []
  let running = false

  const cleanup = async (): Promise<void> => {
    for (const stop of unlisten) {
      try {
        await stop()
      } catch {
        // the window may already be gone
      }
    }
    unlisten = []
  }

  return {
    kind: 'device',
    label: settings.label || settings.port,
    async start() {
      if (running) return
      running = true
      handlers.onStatus?.('connecting')

      try {
        // The listeners have to be in place before the stream starts,
        // or the first samples are lost.
        unlisten.push(
          await listen<SampleEvent>('spirometry-sample', (event) => {
            const payload = event.payload
            if (!payload) return
            if (payload.event === 'stopped' || payload.event === 'error') {
              if (payload.event === 'error') {
                handlers.onError?.(payload.message ?? 'the capture failed')
              }
              return
            }
            if (typeof payload.t !== 'number' || typeof payload.flow !== 'number') return
            handlers.onSample?.({ t: payload.t, flow: payload.flow })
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
        await invoke('spirometry_stop')
      } catch {
        // the sidecar may already have stopped
      }
      await cleanup()
      handlers.onStatus?.('stopped')
    },
  }
}
