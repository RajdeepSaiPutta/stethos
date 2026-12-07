import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Upload, Loader2, Download, Edit, Radio } from 'lucide-react'
import { ConfidenceBadge } from './ConfidenceBadge'
import { Xray3DViewer } from './Xray3DViewer'
import { SpirometryRecorder } from './SpirometryRecorder'
import { SpirometrySession } from './SpirometrySession'
import { ClinicalResult } from './ClinicalResults'
import {
  ClinicalOptionsForm,
  EMPTY_CLINICAL_OPTIONS,
  toOptionPayload,
  type ClinicalOptionState,
} from './ClinicalOptions'
import {
  INSIDE_TAURI,
  isDuplicateDrop,
  basenameOfPath,
  subscribeTauriDragDrop,
} from '../lib/dragdrop'
import { spirometryValue } from '../lib/format'
import { breathInterpretation } from '../lib/breath'
import {
  estimatesForMeasured,
  hiddenEstimateCount,
} from '../lib/spirometry/values'
import {
  referenceCitation,
  referenceReason,
  referenceRows as buildReferenceRows,
  type ReferenceBlock,
} from '../lib/spirometry/reference'
import {
  changeSentence,
  changeSummary,
  type ChangeBlock,
} from '../lib/spirometry/change'
import { evidenceLabel, type PanelEvidence } from '../lib/evidence'
import { VOLUME_IS_NOT_A_RECONSTRUCTION } from '../lib/radiograph'

interface ModalityPanelProps {
  modality: string
  icon: React.ComponentType<{ className?: string; strokeWidth?: number | string }>
  color?: string
  title: string
  description: string
  result?: any
  patientContext?: { age?: number; sex?: string; height_cm?: number; weight_kg?: number; bmi?: number }
  /** What is known about this panel: the rule, the validation or nothing. */
  evidence?: PanelEvidence
  /**
   * Is the research switch on?
   *
   * The panel of the spirometry holds two different things: the
   * measurements and the reference values of the GLI, which are
   * published rules, and the pattern that a model trained on synthetic
   * traces found.  The second one is behind this switch.
   */
  research?: boolean
  onRun: (modality: string, filePath?: string, options?: Record<string, any>) => void
  /**
   * Runs a modality on data that the front end already has - the live
   * spirometry session measures the test itself and hands the numbers
   * over without writing a file first.
   */
  onRunData?: (modality: string, data: Record<string, any>, options?: Record<string, any>) => void
  isProcessing: boolean
}

export function ModalityPanel({ modality, icon: Icon, title, description, result, patientContext, evidence, research = false, onRun, onRunData, isProcessing }: ModalityPanelProps) {
  const [dragActive, setDragActive] = useState(false)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [show3D, setShow3D] = useState(true)
  const [showRecorder, setShowRecorder] = useState(false)
  const [liveSession, setLiveSession] = useState(false)
  const [clinicalOptions, setClinicalOptions] = useState<ClinicalOptionState>(EMPTY_CLINICAL_OPTIONS)

  const handleRecorderSave = async (data: any, format: 'json' | 'csv') => {
    // Build the record, offer it as a file, and hand the numbers to the
    // sidecar directly.  A blob URL is not a path the sidecar can read,
    // so the inference runs on the data itself.
    const parameters: Record<string, number | undefined> = {
      FVC: parseFloat(data.FVC),
      FEV1: parseFloat(data.FEV1),
      FEV1_FVC: parseFloat(data.FEV1_FVC),
      PEF: parseFloat(data.PEF),
      FEF25_75: parseFloat(data.FEF25_75),
      FEF25: parseFloat(data.FEF25) || undefined,
      FEF50: parseFloat(data.FEF50) || undefined,
      FEF75: parseFloat(data.FEF75) || undefined,
      PIF: parseFloat(data.PIF) || undefined,
      FIVC: parseFloat(data.FIVC) || undefined,
      TLC: parseFloat(data.TLC) || undefined,
      RV: parseFloat(data.RV) || undefined,
      DLCO: parseFloat(data.DLCO) || undefined,
    }
    // Filter undefined
    Object.keys(parameters).forEach((key: string) => {
      if (parameters[key] === undefined) delete parameters[key]
    })
    
    const jsonData = {
      date: new Date().toISOString().split('T')[0],
      age: parseInt(data.age),
      sex: data.sex,
      height_cm: parseFloat(data.height_cm),
      weight_kg: parseFloat(data.weight_kg),
      pattern: 'normal',
      flow_volume: {
        volume_exp: [] as number[],
        flow_exp: [] as number[],
        volume_insp: [] as number[],
        flow_insp: [] as number[],
      },
      parameters,
      source: 'entered by hand',
    }

    let blob: Blob
    if (format === 'json') {
      blob = new Blob([JSON.stringify(jsonData, null, 2)], { type: 'application/json' })
    } else {
      const rows = [
        ['Parameter', 'Value', 'Unit'],
        ['Age', jsonData.age.toString(), 'years'],
        ['Sex', jsonData.sex, ''],
        ['Height', jsonData.height_cm.toString(), 'cm'],
        ['Weight', jsonData.weight_kg.toString(), 'kg'],
        ...Object.entries(jsonData.parameters).map(([key, value]) => [
          key,
          value != null ? value.toString() : '',
          ['FVC', 'FEV1', 'FIVC', 'TLC', 'RV'].includes(key) ? 'L' :
          ['FEV1_FVC'].includes(key) ? 'ratio' :
          ['DLCO'].includes(key) ? 'mL/min/mmHg' : 'L/s',
        ]),
      ]
      const csv = rows.map(r => r.join(',')).join('\n')
      blob = new Blob([csv], { type: 'text/csv' })
    }
    const objectUrl = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = objectUrl
    anchor.download = `spirometry_${jsonData.date}.${format}`
    anchor.click()
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)

    setShowRecorder(false)
    if (onRunData) {
      onRunData(modality, jsonData, toOptionPayload(modality, clinicalOptions))
    } else {
      onRun(modality, objectUrl, toOptionPayload(modality, clinicalOptions))
    }
  }

  /** The live session: the test is measured in the app and handed over. */
  const handleSessionSave = (record: Record<string, any>) => {
    setLiveSession(false)
    if (onRunData) {
      onRunData(modality, record, toOptionPayload(modality, clinicalOptions))
    }
  }

  const handleRecorderCancel = () => {
    setShowRecorder(false)
    setLiveSession(false)
  }

  // extension allow-list per modality — the source of truth for both the
  // native drag-drop path (paths only, no File object) and the DOM drop path
  const allowedExtensions: Record<string, string[]> = {
    breath: ['wav', 'mp3', 'flac'],
    cxr: ['dcm', 'dicom', 'png', 'jpg', 'jpeg'],
    spirometry: ['json', 'csv'],
    ct_emphysema: ['dcm', 'dicom', 'nii', 'gz', 'npy', 'png', 'jpg', 'jpeg', 'tif', 'tiff'],
    ct_quant: ['nii', 'gz', 'npy'],
    sleep_staging: ['edf', 'csv', 'npy'],
    adherence: ['wav', 'mp3', 'flac', 'npy'],
    prognostication: ['nii', 'gz', 'npy', 'dcm', 'dicom', 'zip'],
    classical_cv: ['nii', 'gz', 'npy', 'dcm', 'dicom'],
  }
  const extOf = (name: string) => name.slice(name.lastIndexOf('.') + 1).toLowerCase()
  const isAllowedName = useCallback(
    (name: string) => (allowedExtensions[modality] || []).includes(extOf(name)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [modality],
  )

  // the clinical options travel with every run of this modality
  const runWithOptions = useCallback(
    (path?: string) => onRun(modality, path, toOptionPayload(modality, clinicalOptions)),
    [modality, clinicalOptions, onRun]
  )

  const runFile = (name: string, path: string) => {
    if (!isAllowedName(name)) {
      alert(`Invalid file type for ${title}`)
      return
    }
    runWithOptions(path)
  }

  // keep the latest run callback in a ref so the native-drag subscription
  // below is created once per mount instead of re-subscribing on every App
  // re-render (mode of the active panel's inference callback)
  const runRef = useRef(runWithOptions)
  runRef.current = runWithOptions

  // NATIVE drag and drop — the authoritative path in Tauri. The webview does
  // not inject File.path into DOM drop events on WebKitGTK (linux), so dropped
  // files are handled through the webview drag-drop event, which always
  // carries real absolute paths.
  useEffect(() => {
    return subscribeTauriDragDrop((paths) => {
      const name = basenameOfPath(paths[0])
      if (!(allowedExtensions[modality] || []).includes(extOf(name))) {
        alert(`Invalid file type for ${title}`)
        return
      }
      runRef.current(paths[0])
    }, setDragActive)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modality])

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true)
    else if (e.type === 'dragleave') setDragActive(false)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    const file = e.dataTransfer.files[0]
    if (!file) return
    handleFile(file)
  }

  const handleFile = (file: File) => {
    console.log('[ModalityPanel.handleFile] called with file:', file.name, 'type:', file.type, 'path:', (file as any).path)
    const path = (file as any).path
    if (INSIDE_TAURI) {
      // inside Tauri the native drag-drop event (above) is the source of
      // truth; the DOM drop is only honored for a File with an injected path
      // (deduped so one gesture can never run twice)
      setPreviewUrl(URL.createObjectURL(file))
      if (!path) {
        console.log('[ModalityPanel.handleFile] no injected path (WebKitGTK) — native drag-drop event handles this drop')
        return
      }
      if (isDuplicateDrop(basenameOfPath(path))) {
        console.log('[ModalityPanel.handleFile] duplicate of native drop, skipping')
        return
      }
      runFile(file.name, path)
      return
    }
    // browser preview: show a preview only — there is no sidecar bridge here
    console.log('[ModalityPanel.handleFile] browser preview: no Tauri bridge, file not runnable')
  }

  // The time the inference took.  A time that was not measured is
  // absent: "0 ms" says the model was instant.
  const formatTime = (ms?: number) =>
    typeof ms === 'number' && isFinite(ms) ? `${ms.toFixed(0)} ms` : '—'

  const renderResult = () => {
    if (!result?.success) return null
    const r = result.results
    if (!r) return null

    // The spirometry panel shows two different sets of numbers: the
    // ones the spirometer measured and the ones the model's regression
    // head produced.  Only the first ones are measurements.
    const measuredValues = (r.measured_values ?? {}) as Record<string, number>
    const allPredictedValues = (r.predicted_values ?? {}) as Record<string, number>
    // The model estimates every parameter it knows - eleven of them.
    // The ones that were never measured are not estimates of anything
    // the patient has, so only the measured ones are shown.
    const predictedValues = estimatesForMeasured(allPredictedValues, measuredValues)
    const hiddenEstimates = hiddenEstimateCount(allPredictedValues, measuredValues)
    const hasMeasured = Object.keys(measuredValues).length > 0
    const hasPredicted = Object.keys(predictedValues).length > 0

    // The reference values of the GLI-2012 equations.  They are only
    // there when the record holds the age, the sex and the height of
    // the patient; when they are not, the panel says why.
    const reference = (r.reference_values ?? null) as ReferenceBlock | null
    const referenceRows = buildReferenceRows(reference)

    // The change since the last measured visit.  It is absent when
    // there is no previous visit: the first visit of a patient has no
    // change, and the panel does not call it "stable".
    const change = changeSummary((r.change ?? null) as ChangeBlock | null)

    switch (modality) {
      case 'breath':
        return (
          <div className="space-y-4 animate-fade-in">
            <div className="flex items-baseline gap-3 flex-wrap">
              <span className="mono text-sm text-white">{r.prediction ?? 'not predicted'}</span>
              <span className="badge">{formatTime(result.inference_time_ms)}</span>
              <ConfidenceBadge modality={modality} result={result} />
            </div>
            <div className="space-y-2.5">
              {Object.entries(r.probabilities || {}).map(([cls, prob]) => (
                <div key={cls} className="flex items-center gap-3">
                  <span className="w-24 text-[11px] text-[var(--text-muted)] capitalize">{cls}</span>
                  <div className="flex-1 h-1 bg-[var(--inset)] overflow-hidden" style={{ borderRadius: 1 }}>
                    <div className="h-full" style={{ width: `${(prob as number) * 100}%`, background: cls === r.prediction ? 'var(--accent)' : 'var(--border-bright)' }} />
                  </div>
                  <span className="mono text-right text-[11px] text-[var(--text)]">{((prob as number) * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
            <div className="p-3 inset-well">
              {/* The interpretation of the model and the caveat behind
               * it: the classifier was trained on paediatric recordings,
               * so its finding on an adult is not clinically validated. The
               * sentence lives in `src/lib/breath.ts`, because the live
               * panel says the same thing and the two must not drift. */}
              <p className="text-[12px] text-[var(--text-muted)]">
                {breathInterpretation(r.interpretation, r.clinical_note)}
              </p>
            </div>
          </div>
        )

      case 'cxr':
        return (
          <div className="space-y-4 animate-fade-in">
            <div className="flex items-baseline gap-3 flex-wrap">
              {/* A count of findings that was not made is not a count of
                  zero: "no positive findings" says the film is normal. */}
              <span className="mono text-sm text-white">
                {Array.isArray(r.positive_findings)
                  ? r.positive_findings.length
                    ? `${r.positive_findings.length} finding${r.positive_findings.length === 1 ? '' : 's'}`
                    : 'no positive findings'
                  : 'findings not measured'}
              </span>
              <span className="badge">{formatTime(result.inference_time_ms)}</span>
              <ConfidenceBadge modality={modality} result={result} />
            </div>
            {r.positive_findings?.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {r.positive_findings.map((f: string, i: number) => (
                  <span key={i} className="badge">{f}</span>
                ))}
              </div>
            )}
            {r.measurements && (
              // The hairline is drawn by the cells and not by the
              // background of the grid, so a measurement that is not
              // there leaves no empty block that reads like a value.
              <div
                className="stat-grid"
                style={{ '--stat-cols': Math.min(Object.keys(r.measurements).length, 4) } as React.CSSProperties}
              >
                {Object.entries(r.measurements).map(([k, v]) => (
                  <div key={k} className="bg-[var(--panel)] p-2.5">
                    <p className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">{k.replace(/_/g, ' ')}</p>
                    <p className="mono text-[13px] text-white mt-0.5">{typeof v === 'number' ? v.toFixed(3) : String(v)}</p>
                  </div>
                ))}
              </div>
            )}
            {Array.isArray(r.warnings) && r.warnings.length > 0 && (
              // A measurement that could not be taken is absent, and the
              // reason is here - the panel never leaves a reader to
              // wonder whether a missing number is zero.
              <div className="space-y-1.5" role="alert">
                <p className="section-title">warnings</p>
                {r.warnings.map((warning: string, index: number) => (
                  <p key={index} className="text-[11.5px]" style={{ color: 'var(--warn)' }}>
                    {warning}
                  </p>
                ))}
              </div>
            )}
            {r.clinical_note && (
              // Both chest X-ray models were trained on synthetic
              // radiographs. The panel says so, because a finding without
              // this line reads like a reading of the film.
              <div className="p-3 inset-well">
                <p className="text-[12px] text-[var(--text-muted)] leading-relaxed">{r.clinical_note}</p>
              </div>
            )}
            {r.segmentation_overlay && r.xray_image && (
              <div className="relative aspect-square overflow-hidden" style={{ border: '1px solid var(--border)', borderRadius: 4, maxWidth: 420 }}>
                <img src={r.xray_image} alt="Radiograph" className="w-full h-full object-cover" style={{ opacity: 0.7 }} />
                <img src={r.segmentation_overlay} alt="Segmentation" className="absolute inset-0 w-full h-full object-cover" style={{ opacity: 0.5, mixBlendMode: 'screen' }} />
                <div className="absolute bottom-2 left-2 right-2 bg-black/75 px-2.5 py-1 text-[10px] font-mono text-gray-300">
                  green lungs · red heart · yellow trachea
                </div>
              </div>
            )}
            {r.xray_image && !show3D && (
              <div className="relative overflow-hidden" style={{ border: '1px solid var(--border)', borderRadius: 4, maxWidth: 520, background: '#05070b' }}>
                <img src={r.xray_image} alt="Radiograph" className="w-full h-auto object-contain" style={{ display: 'block' }} />
                <div className="absolute bottom-2 left-2 bg-black/75 px-2 py-0.5 mono text-[9.5px] text-gray-300" style={{ borderRadius: 3 }}>
                  windowed radiograph
                </div>
              </div>
            )}
            {r.xray_image && show3D && (
              <>
                <Xray3DViewer src={r.xray_image} maskSrc={r.segmentation_mask} height={520} />
                {/* The 3-D view is a rendering of the pixels of the film
                    and not a reconstruction of the chest, and the meshes
                    of the lungs come from a segmenter that was trained
                    on synthetic radiographs.  The panel says so, because
                    a picture of a chest reads like a chest. */}
                <p className="text-[10px] leading-relaxed text-[var(--text-faint)] mt-1.5">
                  {VOLUME_IS_NOT_A_RECONSTRUCTION}
                </p>
              </>
            )}
            {r.xray_image && (
              <button
                onClick={() => setShow3D(!show3D)}
                className="mono text-[10.5px] self-start px-2.5 py-1"
                style={{
                  color: show3D ? 'var(--accent)' : 'var(--text)',
                  border: '1px solid ' + (show3D ? 'var(--accent)' : 'var(--border)'),
                  borderRadius: 3,
                  background: show3D ? 'var(--accent-dim)' : 'transparent',
                }}
              >
                {show3D ? 'close 3d viewer −' : 'open 3d viewer +'}
              </button>
            )}
          </div>
        )

      case 'spirometry':
        return (
          <div className="space-y-4 animate-fade-in">
            <div className="flex items-baseline gap-3 flex-wrap">
              {/* The pattern is what the model found.  It was trained
                  on synthetic traces, so it is behind the research
                  switch; the measurements and the reference values
                  below are not. */}
              {research && <span className="mono text-sm text-white">{r.pattern}</span>}
              {research && r.gold_stage && <span className="badge">{r.gold_stage}</span>}
              <span className="badge">{formatTime(result.inference_time_ms)}</span>
              <ConfidenceBadge modality={modality} result={result} />
              {patientContext?.bmi != null && (
                <span className="badge" style={{ background: 'var(--accent-dim)', color: 'var(--accent)' }}>
                  bmi {patientContext.bmi.toFixed(1)}
                </span>
              )}
            </div>

            {!research && (
              <p className="text-[10.5px] leading-relaxed text-[var(--text-faint)]">
                The pattern and the estimates of the model are not shown: the
                model was trained on synthetic traces and is not clinically
                validated. The measurements and the reference values of the GLI
                below are published rules. The GOLD grade computed from the
                measured FEV1 is in the clinical scores.
              </p>
            )}

            {/* The numbers the spirometer measured.
             *
             * They come first and they carry the biggest type: the
             * values the model's regression head produced are a
             * different thing entirely, and a reader must never take
             * them for the measurement. */}
            {hasMeasured && (
              <section aria-label="Measured values">
                <h4 className="text-[10px] uppercase tracking-wider text-[var(--text-faint)] mb-1.5">
                  measured at the spirometer
                </h4>
                <div
                  className="stat-grid"
                  style={{ '--stat-cols': Math.min(Object.keys(measuredValues).length, 4) } as React.CSSProperties}
                >
                  {Object.entries(measuredValues).map(([k, v]) => (
                    <div key={k} className="bg-[var(--panel)] p-2.5">
                      <p className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">{k}</p>
                      <p className="mono text-[15px] text-white mt-0.5">
                        {spirometryValue(k, v)}
                      </p>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* What the model says.  It was trained on synthetic traces,
             * so its numbers are an estimate and not a measurement, and
             * they are behind the research switch. */}
            {hasPredicted && research && (
              <section aria-label="Values the model estimated">
                <h4 className="text-[10px] uppercase tracking-wider text-[var(--text-faint)] mb-1.5">
                  the model&rsquo;s estimate (not measured)
                </h4>
                <div
                  className="stat-grid"
                  style={{ '--stat-cols': Math.min(Object.keys(predictedValues).length, 4) } as React.CSSProperties}
                >
                  {Object.entries(predictedValues).map(([k, v]) => (
                    <div key={k} className="bg-[var(--panel)] p-2.5">
                      <p className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">{k}</p>
                      <p className="mono text-[13px] mt-0.5" style={{ color: 'var(--text-muted)' }}>
                        {spirometryValue(k, v)}
                      </p>
                    </div>
                  ))}
                </div>
                {hiddenEstimates > 0 && (
                  <p className="mt-1.5 text-[10.5px] text-[var(--text-faint)]">
                    {hiddenEstimates} further parameter{hiddenEstimates === 1 ? '' : 's'} were
                    estimated by the model but not measured, so they are not shown.
                  </p>
                )}
              </section>
            )}

            {/* The reference values.
             *
             * They come from the published equations of the GLI-2012 and
             * they say what a measurement means for the person it was
             * made in.  They are not the estimate of the model, and
             * they are only there when the record holds the age, the
             * sex and the height of the patient - when they are not,
             * the panel says why instead of showing a zero. */}
            {referenceRows.length > 0 && (
              <section aria-label="Reference values">
                <h4 className="text-[10px] uppercase tracking-wider text-[var(--text-faint)] mb-1.5">
                  reference values ({r.reference_values?.equations ?? 'GLI-2012'})
                </h4>
                <div
                  className="stat-grid"
                  style={{ '--stat-cols': Math.min(referenceRows.length, 2) } as React.CSSProperties}
                >
                  {referenceRows.map((row) => (
                    <div key={row.name} className="bg-[var(--panel)] p-2.5">
                      <p className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">
                        {row.label}
                        {row.below && (
                          <span className="badge badge-warning ml-1.5">below LLN</span>
                        )}
                        {row.above && (
                          <span className="badge badge-warning ml-1.5">above ULN</span>
                        )}
                      </p>
                      {/* The label and its value stay together: the
                          card may be as wide as the panel when there is
                          only one reference value, and a value that
                          sits in the middle of a wide card is a value
                          nobody reads. */}
                      <dl className="mono text-[11px] mt-1 grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-3 gap-y-0.5 m-0">
                        <dt className="text-[var(--text-faint)]">measured</dt>
                        <dd className="m-0 text-white">{row.measured}</dd>
                        <dt className="text-[var(--text-faint)]">predicted</dt>
                        <dd className="m-0 text-[var(--text-muted)]">{row.predicted}</dd>
                        <dt className="text-[var(--text-faint)]">% predicted</dt>
                        <dd className="m-0 text-[var(--text-muted)]">{row.percentPredicted}</dd>
                        <dt className="text-[var(--text-faint)]">z-score</dt>
                        <dd className="m-0 text-[var(--text-muted)]">{row.zScore}</dd>
                        <dt className="text-[var(--text-faint)]">normal range</dt>
                        <dd className="m-0 text-[var(--text-muted)]">
                          {row.lowerLimit} – {row.upperLimit}
                        </dd>
                      </dl>
                    </div>
                  ))}
                </div>
                {referenceCitation(r.reference_values) && (
                  <p className="mt-1.5 text-[9.5px] leading-relaxed text-[var(--text-faint)]">
                    {referenceCitation(r.reference_values)}
                  </p>
                )}
              </section>
            )}

            {referenceRows.length === 0 && referenceReason(r.reference_values) && (
              <p className="text-[10.5px] text-[var(--text-faint)]">
                No reference values: {referenceReason(r.reference_values)}.
              </p>
            )}

            <div className="p-3 inset-well">
              <p className="text-[12px] text-[var(--text-muted)] flex flex-wrap gap-x-4 gap-y-1">
                {/* The ratio is the **measured** one.  The estimate of
                    the model is in the table above, under the name of an
                    estimate, so it is not repeated here under the name of
                    a measurement. */}
                {r.fev1_fvc_ratio != null && (
                  <span>
                    <span className="text-[var(--text-faint)]">fev1/fvc measured</span>{' '}
                    <span className="mono">{spirometryValue('FEV1_FVC', r.fev1_fvc_ratio)}</span>
                  </span>
                )}
                {patientContext?.bmi != null && (
                  <span>
                    <span className="text-[var(--text-faint)]">bmi</span>{' '}
                    <span className="mono">{patientContext.bmi.toFixed(1)}</span>
                  </span>
                )}
              </p>
            </div>

            {/* The change since the last measured visit.
              *
              * The standard of 2022 has no number below which a change
              * is significant, so the panel shows the change and its
              * direction - and never a verdict about it. */}
            {change && (
              <section aria-label="Change since the last measured visit">
                <h4 className="text-[10px] uppercase tracking-wider text-[var(--text-faint)] mb-1.5">
                  since the last measured visit
                </h4>
                <p className="text-[12px] text-[var(--text-muted)]">{changeSentence(change)}</p>
                <p className="text-[10.5px] text-[var(--text-faint)] mt-0.5">
                  FEV1Q {change.fev1q} · the index of the ERS/ATS standard of 2022; it has no
                  threshold below which a change is significant, so the interpretation is yours.
                </p>
                {change.citation && (
                  <p className="text-[9.5px] leading-relaxed text-[var(--text-faint)] mt-1">
                    {change.citation}
                  </p>
                )}
              </section>
            )}

            {r.clinical_note && (
              <p
                className="text-[11.5px]"
                style={{ color: 'var(--text-muted)', borderLeft: '2px solid var(--border-bright)', paddingLeft: 8 }}
              >
                {r.clinical_note}
              </p>
            )}
          </div>
        )

      case 'ct_emphysema':
      case 'ct_quant':
      case 'sleep_staging':
      case 'adherence':
      case 'prognostication':
      case 'classical_cv':
        return <ClinicalResult modality={modality} result={result} />

      default:
        return null
    }
  }

  return (
    <div className="flex-1 flex flex-col max-w-3xl">
      <div className="mb-4">
        <div className="flex items-center gap-2 flex-wrap">
          <h2 className="text-[13px] font-medium text-white">{title}</h2>
          {evidence && (
            <span
              className={`evidence-badge evidence-${evidence.level}`}
              title={evidence.limitations.join(' ')}
            >
              {evidenceLabel(evidence.level)}
            </span>
          )}
        </div>
        <p className="text-[11.5px] text-[var(--text-faint)] mt-0.5">{description}</p>
        {evidence && evidence.validation && (
          <p className="text-[11px] text-[var(--text-faint)] mt-1">{evidence.validation}</p>
        )}
      </div>

      {/* Drop zone / result */}
      <div className={`flex-1 ${result?.success ? '' : 'flex flex-col items-center justify-center'}`}>
        {result?.success ? (
          <div className="w-full">
            <div className="panel p-4">{renderResult()}</div>
            <div className="flex gap-2 mt-4 flex-wrap">
              <button onClick={() => runWithOptions()} className="btn-secondary">
                <Upload className="w-3.5 h-3.5" aria-hidden="true" /> New file
              </button>
              {modality === 'spirometry' && (
                <button onClick={() => setShowRecorder(true)} className="btn-secondary">
                  <Edit className="w-3.5 h-3.5" aria-hidden="true" /> Record test
                </button>
              )}
              <button className="btn-ghost">
                <Download className="w-3.5 h-3.5" aria-hidden="true" /> Export
              </button>
            </div>
          </div>
        ) : (
          <div
            className={`w-full border border-dashed p-10 transition-colors duration-150 ${dragActive ? '' : ''}`}
            style={{
              borderRadius: 4,
              borderColor: dragActive ? 'var(--accent)' : 'var(--border-bright)',
              background: dragActive ? 'var(--accent-dim)' : 'transparent',
            }}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
          >
            <div className="flex flex-col items-center gap-3 text-center">
              <Icon className="w-6 h-6 text-[var(--text-faint)]" strokeWidth={1.6} aria-hidden="true" />
              <div>
                <p className="text-[12.5px] text-[var(--text-muted)]">Drop a file here, or</p>
                <button onClick={() => runWithOptions()} className="text-[12.5px] text-[var(--accent)] hover:underline mt-0.5">
                  browse
                </button>
                <p className="mono text-[10px] text-[var(--text-faint)] mt-2">
                  {(allowedExtensions[modality] || []).join(' · ')}
                </p>
              </div>
              {modality === 'spirometry' && (
                // The workstation can **conduct** the test itself, so
                // that path has to be reachable without a file: it is
                // the main way to use it, not a second way in.
                <button onClick={() => setLiveSession(true)} className="btn-secondary text-[11px]">
                  <Radio className="w-3.5 h-3.5 mr-1.5" aria-hidden="true" />
                  Conduct the test here
                </button>
              )}
              {previewUrl && (
                <div className="inset-well px-3 py-2 text-left max-w-sm w-full" style={{ borderRadius: 3 }}>
                  <p className="mono text-[10px] text-[var(--text-faint)]">selected</p>
                  <p className="mono text-[11px] text-[var(--text)] truncate">{previewUrl.split('/').pop()}</p>
                </div>
              )}
            </div>
          </div>
        )}

        {/* the extra clinical inputs the workstation needs */}
        <ClinicalOptionsForm
          modality={modality}
          state={clinicalOptions}
          onChange={setClinicalOptions}
        />

        {result?.error && (
          <div
            className="w-full mt-4 p-3"
            role="alert"
            style={{ border: '1px solid rgba(209, 85, 85, 0.4)', borderRadius: 4, background: 'rgba(209, 85, 85, 0.08)' }}
          >
            <p className="text-[12px]" style={{ color: 'var(--bad)' }}>{result.error}</p>
          </div>
        )}

        {isProcessing && !result && (
          <div className="w-full text-center py-10" role="status" aria-live="polite">
            <Loader2 className="w-5 h-5 mx-auto animate-spin text-[var(--text-faint)] mb-3" aria-hidden="true" />
            <p className="mono text-[11px] text-[var(--text-faint)]">processing…</p>
          </div>
        )}

        {showRecorder && modality === 'spirometry' && (
          <div className="w-full mt-4 animate-fade-in">
            <SpirometryRecorder
              onSave={handleRecorderSave}
              onCancel={handleRecorderCancel}
              onStartLive={() => setLiveSession(true)}
              initialData={patientContext ? {
                age: patientContext.age?.toString() || '',
                sex: (patientContext.sex as 'M' | 'F' | 'O') || 'M',
                height_cm: patientContext.height_cm?.toString() || '',
                weight_kg: patientContext.weight_kg?.toString() || '',
              } : undefined}
            />
          </div>
        )}

        {liveSession && modality === 'spirometry' && (
          <div className="w-full mt-4 animate-fade-in">
            <SpirometrySession
              patient={patientContext}
              onSave={handleSessionSave}
              onCancel={() => setLiveSession(false)}
            />
          </div>
        )}
      </div>
    </div>
  )
}