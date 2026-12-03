import { useCallback, useEffect, useRef, useState } from 'react'
import { Mic, MicOff, AlertTriangle } from 'lucide-react'

import { inferData, insideTauri } from '../lib/sidecar'
import { breathInterpretation } from '../lib/breath'

/** What the sidecar answers for one window of breath sound. */
interface WindowResult {
  prediction: string
  probabilities: Record<string, number>
  interpretation?: string
  /** The context of the finding, as the sidecar wrote it. */
  clinicalNote?: string
  /** The answer of the sidecar, in milliseconds. */
  latencyMs?: number
}

/**
 * Live breath-sound capture with the **real** model (W7-40).
 *
 * The microphone is captured through an `AudioWorklet`, which cuts it into
 * windows of two seconds. Every window is classified by the same trained
 * ONNX model the file analysis uses, running in the sidecar on this
 * machine: the samples travel over the loopback, nothing leaves it.
 *
 * The panel used to show a "result" that was made up — a class drawn from
 * `Math.random()` with a random confidence, under the heading *Latest
 * Result*, on a live recording of a patient. That is the one thing this
 * project must never do. If the sidecar cannot answer, the panel says so
 * and shows nothing else.
 *
 * The model was trained on **synthetic** waveforms; its findings are not
 * clinical. The panel says that too, in its own words, and does not
 * dress the number up.
 */
export function StreamingInference({
  onResult,
  config,
  autoStart = false,
}: {
  modality?: 'breath'
  onResult?: (result: WindowResult) => void
  config?: Partial<{ sampleRate: number; windowDuration: number; hopDuration: number }>
  autoStart?: boolean
}) {
  const [isRecording, setIsRecording] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastResult, setLastResult] = useState<WindowResult | null>(null)
  const [running, setRunning] = useState(false)

  const configRef = useRef({
    sampleRate: 16000,
    windowDuration: 2.0,
    hopDuration: 1.0,
    ...config,
  })

  const contextRef = useRef<AudioContext | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const workletRef = useRef<AudioWorkletNode | null>(null)
  // One window at a time: a model that takes longer than the hop drops
  // the windows it cannot keep up with instead of queueing them behind
  // each other and showing a result that is already minutes old.
  const busyRef = useRef(false)
  const resultCallbackRef = useRef(onResult)
  resultCallbackRef.current = onResult

  const classify = useCallback(async (samples: Float32Array) => {
    if (busyRef.current) return
    busyRef.current = true
    setRunning(true)
    const started = performance.now()
    try {
      // The samples travel as a JSON array: the sidecar's breath plugin
      // takes them inline, exactly as it takes the samples of a file.
      const payload = Array.from(samples)
      const options = { sample_rate: configRef.current.sampleRate }
      const answer = insideTauri()
        ? await (async () => {
            const { invoke } = await import('@tauri-apps/api/core')
            return invoke<{ success: boolean; error?: string; results?: any }>(
              'run_inference_data',
              { modality: 'breath', data: payload, options },
            )
          })()
        : await inferData('breath', payload, options)

      if (!answer?.success) {
        setError(answer?.error ?? 'the sidecar did not classify the window')
        return
      }
      const results = answer.results ?? {}
      const result: WindowResult = {
        prediction: String(results.prediction ?? 'not predicted'),
        probabilities: results.probabilities ?? {},
        interpretation: results.interpretation,
        clinicalNote: results.clinical_note,
        latencyMs: Math.round(performance.now() - started),
      }
      setError(null)
      setLastResult(result)
      resultCallbackRef.current?.(result)
    } catch (cause) {
      // A failed window is shown as a failure. It is never replaced by a
      // made-up answer.
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      busyRef.current = false
      setRunning(false)
    }
  }, [])

  const stopRecording = useCallback(() => {
    workletRef.current?.disconnect()
    workletRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    void contextRef.current?.close()
    contextRef.current = null
    setIsRecording(false)
  }, [])

  const startRecording = useCallback(async () => {
    try {
      setError(null)
      const { sampleRate, windowDuration, hopDuration } = configRef.current
      const context = new AudioContext({ sampleRate })
      contextRef.current = context
      await context.audioWorklet.addModule('/streaming-worker.js')

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate,
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      })
      streamRef.current = stream

      const worklet = new AudioWorkletNode(context, 'streaming-processor', {
        processorOptions: {
          windowSize: Math.round(sampleRate * windowDuration),
          hopSize: Math.round(sampleRate * hopDuration),
          sampleRate,
        },
      })
      workletRef.current = worklet

      const source = context.createMediaStreamSource(stream)
      // The worklet reads the microphone; it is not connected to the
      // speakers, so the patient is not played their own breath back.
      source.connect(worklet)

      worklet.port.onmessage = (event: MessageEvent) => {
        if (event.data?.type === 'window') {
          void classify(event.data.data as Float32Array)
        }
      }

      setIsRecording(true)
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'the microphone could not be opened',
      )
      stopRecording()
    }
  }, [classify, stopRecording])

  useEffect(() => () => stopRecording(), [stopRecording])

  useEffect(() => {
    if (autoStart) void startRecording()
  }, [autoStart, startRecording])

  return (
    <div className="p-4 border border-[var(--border)] rounded-[4px] bg-[var(--chrome)]">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="font-medium text-white">Breath Sounds · live</h3>
          <p className="text-[11px] text-[var(--text-faint)]">
            every 2 s window is classified by the trained model on this machine
          </p>
        </div>
        <span
          className={`px-2 py-1 text-xs rounded ${
            isRecording
              ? 'bg-green-500/20 text-green-400'
              : 'bg-gray-500/20 text-gray-400'
          }`}
        >
          {isRecording ? (running ? 'analysing' : 'recording') : 'stopped'}
        </span>
      </div>

      {error && (
        <div className="mb-3 p-2 bg-red-500/10 border border-red-500/30 rounded text-red-400 text-sm flex items-center gap-2" role="alert">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span className="min-w-0 break-words">{error}</span>
        </div>
      )}

      <button
        onClick={() => (isRecording ? stopRecording() : void startRecording())}
        className={`w-full px-4 py-2 rounded transition-colors ${
          isRecording
            ? 'bg-red-500 hover:bg-red-600 text-white'
            : 'bg-[var(--accent)] hover:bg-[var(--accent)]/80 text-white'
        }`}
      >
        <span className="flex items-center justify-center gap-2">
          {isRecording ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
          {isRecording ? 'Stop recording' : 'Start recording'}
        </span>
      </button>

      {lastResult && (
        <div className="space-y-2 mt-4">
          <div className="flex items-baseline justify-between">
            <h4 className="font-medium text-sm text-[var(--text-muted)]">
              Latest window
            </h4>
            {lastResult.latencyMs != null && (
              <span className="mono text-[10px] text-[var(--text-faint)]">
                {lastResult.latencyMs} ms
              </span>
            )}
          </div>
          <div className="p-3 bg-[var(--inset)] rounded">
            <div className="flex items-baseline justify-between">
              <span className="font-mono text-lg capitalize">{lastResult.prediction}</span>
              <span className="text-sm text-[var(--text-faint)]">
                {lastResult.probabilities?.[lastResult.prediction] != null
                  ? `${Math.round(lastResult.probabilities[lastResult.prediction] * 100)} % probability`
                  : 'no probability'}
              </span>
            </div>
            <div className="mt-2 space-y-1">
              {Object.entries(lastResult.probabilities).map(([label, probability]) => (
                <div key={label} className="flex items-center gap-2 text-xs">
                  <span className="w-16 capitalize text-[var(--text-muted)]">{label}</span>
                  <div className="flex-1 h-1.5 bg-[var(--border)] rounded">
                    <div
                      className="h-full rounded"
                      style={{
                        width: `${probability * 100}%`,
                        background:
                          label === lastResult.prediction
                            ? 'var(--accent)'
                            : 'var(--border-bright)',
                      }}
                    />
                  </div>
                  <span className="w-10 text-right font-mono">
                    {Math.round(probability * 100)} %
                  </span>
                </div>
              ))}
            </div>
          </div>
          <p className="text-[10.5px] text-[var(--text-faint)] leading-relaxed">
            {/* The same sentence the file panel says, from the same
             * place: the classifier was trained on paediatric recordings,
             * so its finding on an adult is not clinically validated. */}
            {breathInterpretation(lastResult.interpretation, lastResult.clinicalNote)}
          </p>
        </div>
      )}
    </div>
  )
}
