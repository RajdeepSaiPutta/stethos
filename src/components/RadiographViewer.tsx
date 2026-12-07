import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { open as openDialog } from '@tauri-apps/plugin-dialog'
import { Image as ImageIcon, Loader2, ZoomIn, ZoomOut, Maximize2, FlipHorizontal2 } from 'lucide-react'
import { Xray3DViewer } from './Xray3DViewer'
import * as sidecar from '../lib/sidecar'
import {
  INSIDE_TAURI,
  basenameOfPath,
  subscribeTauriDragDrop,
} from '../lib/dragdrop'
import {
  RADIOGRAPH_EXTENSIONS,
  THE_VIEWER_DOES_NOT_READ,
  VOLUME_IS_NOT_A_RECONSTRUCTION,
  formatNumber,
  headerRows,
  isRadiograph,
  windowPresets,
  windowText,
  type RadiographAnswer,
  type RadiographWindow,
} from '../lib/radiograph'

/** The panes the viewer shows. */
type Pane = 'film' | 'both' | 'volume'

interface RadiographViewerProps {
  /** The patient of the session.  It is shown so that the reader knows
   *  whose session the film was opened in: the header of the file
   *  carries its own identifiers, and those are not shown. */
  patientLabel?: string
}

interface Loaded {
  path: string
  name: string
  answer: RadiographAnswer
}

/**
 * The radiograph viewer.
 *
 * It reads the pixels of a radiograph and shows them.  It does not run
 * a model and it does not read the film: the chest X-ray models live
 * in the research panel, they were trained on synthetic radiographs,
 * and they are not clinically validated.
 *
 * The window of the picture is the pair of numbers of the DICOM
 * standard, and the reader may move it.  The sidecar applies it and
 * sends the picture back, so what is on the screen is the window that
 * is written down under it.
 */
export function RadiographViewer({ patientLabel }: RadiographViewerProps) {
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [dragActive, setDragActive] = useState(false)

  // The window the reader has chosen.  It is applied to the picture by
  // the sidecar, so the picture and the numbers under it always agree.
  const [chosen, setChosen] = useState<RadiographWindow | null>(null)
  const [applied, setApplied] = useState<RadiographWindow | null>(null)

  // The picture on the screen: how far it is zoomed and where it sits.
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [inverted, setInverted] = useState(false)
  const [pane, setPane] = useState<Pane>('both')

  // The drag of the picture.
  const dragging = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null)

  const answer = loaded?.answer ?? null

  /** Read a file and show it. */
  const openPath = useCallback(async (path: string) => {
    const name = basenameOfPath(path)
    if (!isRadiograph(name)) {
      setError(
        `${name || 'That file'} is not a radiograph the viewer reads. ` +
          `The viewer reads ${RADIOGRAPH_EXTENSIONS.join(', ')}.`,
      )
      return
    }
    setBusy(true)
    setError(null)
    try {
      const read = await sidecar.radiograph(path)
      const next = read as RadiographAnswer
      setLoaded({ path, name, answer: next })
      setChosen(next.window)
      setApplied(next.window)
      setZoom(1)
      setPan({ x: 0, y: 0 })
      setInverted(false)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }, [])

  /** Read the bytes of a file that the browser holds. */
  const openBytes = useCallback(async (file: File) => {
    setBusy(true)
    setError(null)
    try {
      const buffer = await file.arrayBuffer()
      let binary = ''
      const bytes = new Uint8Array(buffer)
      for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i])
      const read = (await sidecar.radiographBytes(
        btoa(binary),
        file.name,
      )) as RadiographAnswer
      setLoaded({ path: '', name: file.name, answer: read })
      setChosen(read.window)
      setApplied(read.window)
      setZoom(1)
      setPan({ x: 0, y: 0 })
      setInverted(false)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }, [])

  // The window of the reader travels to the sidecar, and the picture
  // comes back with it.  The wait is short so that the sliders feel
  // like a handle on the picture, and long enough that a drag does not
  // send a request for every pixel of movement.
  useEffect(() => {
    if (!loaded || !chosen) return
    if (applied && applied.center === chosen.center && applied.width === chosen.width) return
    const timer = setTimeout(async () => {
      try {
        const read = (await sidecar.radiograph(loaded.path, chosen)) as RadiographAnswer
        setLoaded({ ...loaded, answer: read })
        setApplied(read.window)
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      }
    }, 140)
    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chosen?.center, chosen?.width, loaded?.path])

  // The native drag and drop.  In the shell it carries a real path; in
  // the browser the file itself arrives through the DOM event below.
  useEffect(() => {
    return subscribeTauriDragDrop((paths) => {
      void openPath(paths[0])
    }, setDragActive)
  }, [openPath])

  const browse = useCallback(async () => {
    try {
      if (INSIDE_TAURI) {
        const file = await openDialog({
          filters: [
            {
              name: 'Radiograph',
              extensions: RADIOGRAPH_EXTENSIONS.map((extension) => extension.replace('.', '')),
            },
          ],
          multiple: false,
        })
        if (file && !Array.isArray(file)) await openPath(file)
        return
      }
      // The browser preview has no file dialog of its own: the file is
      // dropped on the panel.
      const input = document.createElement('input')
      input.type = 'file'
      input.accept = RADIOGRAPH_EXTENSIONS.map((extension) => `.${extension}`).join(',')
      input.onchange = () => {
        const file = input.files?.[0]
        if (file) void openBytes(file)
      }
      input.click()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [openBytes, openPath])

  const handleDrop = (event: React.DragEvent) => {
    event.preventDefault()
    event.stopPropagation()
    setDragActive(false)
    const file = event.dataTransfer.files?.[0]
    if (!file) return
    if (!isRadiograph(file.name)) {
      setError(
        `${file.name} is not a radiograph the viewer reads. ` +
          `The viewer reads ${RADIOGRAPH_EXTENSIONS.join(', ')}.`,
      )
      return
    }
    if (INSIDE_TAURI) {
      const path = (file as any).path
      if (path) {
        void openPath(path)
        return
      }
    }
    void openBytes(file)
  }

  // The drag of the picture.  The reader pushes the film around to
  // look at a corner of it.
  const onPointerDown = (event: React.PointerEvent) => {
    dragging.current = { x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y }
    ;(event.target as Element).setPointerCapture?.(event.pointerId)
  }
  const onPointerMove = (event: React.PointerEvent) => {
    const drag = dragging.current
    if (!drag) return
    setPan({
      x: drag.panX + (event.clientX - drag.x),
      y: drag.panY + (event.clientY - drag.y),
    })
  }
  const onPointerUp = (event: React.PointerEvent) => {
    dragging.current = null
    ;(event.target as Element).releasePointerCapture?.(event.pointerId)
  }

  const presets = useMemo(() => (answer ? windowPresets(answer) : []), [answer])
  const rows = useMemo(() => (answer ? headerRows(answer.metadata) : []), [answer])
  const range = answer?.pixel_range

  return (
    <div className="flex-1 flex flex-col" style={{ maxWidth: 1180 }}>
      <div className="mb-3">
        <div className="flex items-center gap-2 flex-wrap">
          <h2 className="text-[13px] font-medium text-white">Radiograph viewer</h2>
          <span className="badge">no model runs here</span>
        </div>
        <p className="text-[11.5px] leading-relaxed text-[var(--text-faint)] mt-1 max-w-3xl">
          {THE_VIEWER_DOES_NOT_READ}
        </p>
      </div>

      {!loaded && !busy && (
        <div
          className="w-full border border-dashed p-10"
          style={{
            borderRadius: 4,
            borderColor: dragActive ? 'var(--accent)' : 'var(--border-bright)',
            background: dragActive ? 'var(--accent-dim)' : 'transparent',
          }}
          onDragEnter={(e) => {
            e.preventDefault()
            setDragActive(true)
          }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
        >
          <div className="flex flex-col items-center gap-3 text-center">
            <ImageIcon className="w-6 h-6 text-[var(--text-faint)]" strokeWidth={1.6} aria-hidden="true" />
            <div>
              <p className="text-[12.5px] text-[var(--text-muted)]">Drop a radiograph here, or</p>
              <button
                onClick={() => void browse()}
                className="text-[12.5px] text-[var(--accent)] hover:underline mt-0.5"
              >
                browse
              </button>
              <p className="text-[10px] text-[var(--text-faint)] mt-2">
                {RADIOGRAPH_EXTENSIONS.join(' · ')}
              </p>
            </div>
          </div>
        </div>
      )}

      {busy && !loaded && (
        <div className="w-full text-center py-10" role="status" aria-live="polite">
          <Loader2 className="w-5 h-5 mx-auto animate-spin text-[var(--text-faint)] mb-3" aria-hidden="true" />
          <p className="text-[11px] text-[var(--text-faint)]">reading the film…</p>
        </div>
      )}

      {error && (
        <div
          className="w-full mb-3 p-3"
          role="alert"
          style={{ border: '1px solid rgba(209, 85, 85, 0.4)', borderRadius: 4, background: 'rgba(209, 85, 85, 0.08)' }}
        >
          <p className="text-[12px]" style={{ color: 'var(--bad)' }}>{error}</p>
        </div>
      )}

      {loaded && answer && (
        <>
          {/* What is on the screen and how it was made. */}
          <div className="panel p-3 mb-3">
            <div className="flex items-center gap-3 flex-wrap">
              <p className="text-[12px] text-white truncate" title={loaded.path || loaded.name}>
                {loaded.name}
              </p>
              <span className="badge">
                {answer.width} × {answer.height}
              </span>
              <span className="badge">{answer.source === 'dicom' ? 'DICOM' : 'picture'}</span>
              {patientLabel && <span className="badge">session: {patientLabel}</span>}
              <span className="badge" title="the window that is on the screen">
                {windowText(applied ?? answer.window)}
              </span>
              <span className="badge">{answer.window_source}</span>
            </div>
            {range && (
              <p className="text-[10.5px] text-[var(--text-faint)] mt-1.5">
                the pixels of the file run from {formatNumber(range.minimum)} to{' '}
                {formatNumber(range.maximum)}
              </p>
            )}
          </div>

          <div className="flex items-center gap-2 mb-3 flex-wrap">
            <div
              className="flex items-center gap-1"
              style={{ border: '1px solid var(--border)', borderRadius: 3 }}
              role="group"
              aria-label="What is shown"
            >
              {(['film', 'both', 'volume'] as Pane[]).map((option) => (
                <button
                  key={option}
                  onClick={() => setPane(option)}
                  aria-pressed={pane === option}
                  className={`px-2 py-1 text-[10.5px] ${
                    pane === option
                      ? 'bg-[var(--accent)] text-white'
                      : 'text-[var(--text-faint)] hover:text-[var(--text)]'
                  }`}
                  style={{ border: 'none', background: pane === option ? undefined : 'transparent' }}
                >
                  {option === 'film' ? 'the film' : option === 'both' ? 'film and 3-D' : '3-D'}
                </button>
              ))}
            </div>
            <button onClick={() => void browse()} className="btn-secondary text-[11px]">
              another film
            </button>
          </div>

          <div
            className={
              pane === 'both'
                ? 'grid grid-cols-1 xl:grid-cols-2 gap-3 items-start'
                : 'grid grid-cols-1 gap-3 items-start'
            }
          >
            {(pane === 'film' || pane === 'both') && (
              <section aria-label="The film">
                <div className="panel p-3">
                  <div
                    className="relative overflow-hidden select-none"
                    style={{
                      borderRadius: 4,
                      background: '#05070b',
                      height: 520,
                      cursor: pan.x || pan.y ? 'grabbing' : 'grab',
                      touchAction: 'none',
                    }}
                    onPointerDown={onPointerDown}
                    onPointerMove={onPointerMove}
                    onPointerUp={onPointerUp}
                    onPointerCancel={onPointerUp}
                  >
                    <img
                      src={answer.image}
                      alt="The radiograph, windowed"
                      draggable={false}
                      className="absolute inset-0 w-full h-full object-contain"
                      style={{
                        transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                        transformOrigin: 'center center',
                        filter: inverted ? 'invert(1)' : undefined,
                      }}
                    />
                    <div className="absolute bottom-2 left-2 right-2 flex items-center gap-1.5 flex-wrap">
                      <button
                        onClick={() => setZoom((z) => Math.min(8, z * 1.25))}
                        className="px-1.5 py-0.5 text-[10px] bg-black/70 text-gray-300"
                        style={{ borderRadius: 3 }}
                        aria-label="Zoom in"
                      >
                        <ZoomIn className="w-3 h-3" aria-hidden="true" />
                      </button>
                      <button
                        onClick={() => setZoom((z) => Math.max(0.25, z / 1.25))}
                        className="px-1.5 py-0.5 text-[10px] bg-black/70 text-gray-300"
                        style={{ borderRadius: 3 }}
                        aria-label="Zoom out"
                      >
                        <ZoomOut className="w-3 h-3" aria-hidden="true" />
                      </button>
                      <button
                        onClick={() => {
                          setZoom(1)
                          setPan({ x: 0, y: 0 })
                        }}
                        className="px-1.5 py-0.5 text-[10px] bg-black/70 text-gray-300"
                        style={{ borderRadius: 3 }}
                        aria-label="Fit the film to the panel"
                      >
                        <Maximize2 className="w-3 h-3" aria-hidden="true" />
                      </button>
                      <button
                        onClick={() => setInverted((value) => !value)}
                        aria-pressed={inverted}
                        className={`px-1.5 py-0.5 text-[10px] bg-black/70 ${
                          inverted ? 'text-white' : 'text-gray-300'
                        }`}
                        style={{ borderRadius: 3 }}
                        aria-label="Invert the greys"
                      >
                        <FlipHorizontal2 className="w-3 h-3" aria-hidden="true" />
                      </button>
                      <span className="text-[10px] text-gray-400 bg-black/70 px-1.5 py-0.5" style={{ borderRadius: 3 }}>
                        {Math.round(zoom * 100)}%
                      </span>
                    </div>
                  </div>

                  {/* The window of the picture. */}
                  <div className="mt-3 space-y-2.5">
                    <p className="section-title">window</p>
                    {presets.length > 0 && (
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {presets.map((preset) => (
                          <button
                            key={preset.label}
                            onClick={() => setChosen(preset.window)}
                            className="px-2 py-1 text-[10.5px] border"
                            style={{
                              borderRadius: 3,
                              borderColor: 'var(--border)',
                              color: 'var(--text-muted)',
                            }}
                          >
                            {preset.label}
                          </button>
                        ))}
                      </div>
                    )}
                    {chosen && range && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <label className="block">
                          <span className="flex items-baseline justify-between">
                            <span className="text-[10px] uppercase tracking-wider text-[var(--text-faint)]">
                              centre
                            </span>
                            <span className="text-[11px] text-white">{formatNumber(chosen.center)}</span>
                          </span>
                          <input
                            type="range"
                            min={range.minimum}
                            max={range.maximum}
                            step={Math.max((range.maximum - range.minimum) / 500, 1)}
                            value={chosen.center}
                            onChange={(event) =>
                              setChosen({ ...chosen, center: Number(event.target.value) })
                            }
                            className="w-full mt-1"
                            aria-label="the centre of the window"
                          />
                        </label>
                        <label className="block">
                          <span className="flex items-baseline justify-between">
                            <span className="text-[10px] uppercase tracking-wider text-[var(--text-faint)]">
                              width
                            </span>
                            <span className="text-[11px] text-white">{formatNumber(chosen.width)}</span>
                          </span>
                          <input
                            type="range"
                            min={1}
                            max={Math.max(range.maximum - range.minimum, 1)}
                            step={Math.max((range.maximum - range.minimum) / 500, 1)}
                            value={chosen.width}
                            onChange={(event) =>
                              setChosen({ ...chosen, width: Number(event.target.value) })
                            }
                            className="w-full mt-1"
                            aria-label="the width of the window"
                          />
                        </label>
                      </div>
                    )}
                    <p className="text-[10px] leading-relaxed text-[var(--text-faint)]">
                      The window is the pair of numbers of the DICOM standard: the centre is the
                      value in the middle of the grey scale and the width is the span of values the
                      grey scale covers. The picture above is the file with this window on it.
                    </p>
                  </div>
                </div>

                {rows.length > 0 && (
                  <div className="panel p-3 mt-3">
                    <p className="section-title">the header of the file</p>
                    <dl className="mt-1.5 grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1">
                      {rows.map((row) => (
                        <div key={row.label} className="flex items-baseline gap-2">
                          <dt className="text-[10.5px] text-[var(--text-faint)]">{row.label}</dt>
                          <dd className="m-0 text-[11.5px] text-white truncate">{row.value}</dd>
                        </div>
                      ))}
                    </dl>
                    <p className="text-[10px] leading-relaxed text-[var(--text-faint)] mt-2">
                      The identifiers of the patient are not shown: the workstation keeps its
                      patients in a registry of its own, and the file may belong to another study.
                      The patient of this session is {patientLabel || 'the one in the sidebar'}.
                    </p>
                  </div>
                )}
              </section>
            )}

            {(pane === 'volume' || pane === 'both') && (
              <section aria-label="The three-dimensional view">
                <div className="panel p-3">
                  <Xray3DViewer src={answer.image} height={520} />
                  <p className="text-[10px] leading-relaxed text-[var(--text-faint)] mt-2">
                    {VOLUME_IS_NOT_A_RECONSTRUCTION}
                  </p>
                </div>
              </section>
            )}
          </div>
        </>
      )}
    </div>
  )
}
