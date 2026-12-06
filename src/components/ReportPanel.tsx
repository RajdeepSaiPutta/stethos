import { useCallback, useEffect, useState } from 'react'
import { Download, Info, AlertCircle, CheckCircle, ClipboardList, FolderDown, FileText } from 'lucide-react'
import type { ModalityResult, FusionResult, PatientContext } from '../lib/types'
import {
  listCarePlans,
  listVisitNotes,
  saveCarePlan,
  saveVisitNote,
  type StoredCarePlan,
  type StoredVisitNote,
} from '../lib/records'
import {
  exportPatientRecord,
  exportLabel,
  PATIENT_EXPORTS,
  type PatientExportKind,
} from '../lib/patientExport'
import { fusionAvailable } from '../lib/fusion'
import { prognosticationAvailable, prognosticationPercentileLabel } from '../lib/prognostication'
import { adherenceSummary } from '../lib/adherence'

type ExportFormat = 'pdf' | 'fhir' | 'dicom-sr' | 'json'

interface ReportPanelProps {
  patientContext: PatientContext
  modalityResults: Record<string, ModalityResult>
  fusionResult: FusionResult | null
  onExport: (format: ExportFormat) => Promise<void>
}

const FORMAT_LABELS: Record<ExportFormat, string> = {
  pdf: 'Clinical PDF',
  fhir: 'FHIR Bundle',
  'dicom-sr': 'DICOM SR',
  json: 'Raw JSON',
}

// The name of the modality the way a clinician writes it.  The CSS
// `capitalize` of the key turned "ct_emphysema" into "Ct Emphysema" and
// "classical_cv" into "Classical Cv", which are not names of anything.
const MODALITY_LABEL: Record<string, string> = {
  breath: 'Breath sounds',
  cxr: 'Chest X-ray',
  spirometry: 'Spirometry',
  ct_emphysema: 'CT emphysema',
  ct_quant: 'CT quantification',
  sleep_staging: 'Sleep staging',
  adherence: 'Inhaler adherence',
  prognostication: 'Survival prognosis',
  classical_cv: 'CT measurements',
  fusion: 'Multimodal fusion',
}

const modalityLabel = (modality: string): string =>
  MODALITY_LABEL[modality] ?? modality.replace(/_/g, ' ')

export function ReportPanel({ patientContext, modalityResults, fusionResult, onExport }: ReportPanelProps) {
  const completed = Object.entries(modalityResults).filter(([, r]) => r.success)
  const failed = Object.entries(modalityResults).filter(([, r]) => !r.success)
  const [exporting, setExportingName] = useState<ExportFormat | null>(null)
  const [exportNote, setExportNote] = useState('')
  const [patientExporting, setPatientExporting] = useState<PatientExportKind | null>(null)
  const [patientExportNote, setPatientExportNote] = useState('')

  // The care plan of the clinician. It is **not** written by the app:
  // the app cannot infer clinical intent, so the plan is whatever the
  // clinician typed, and it goes into the record and into the FHIR
  // bundle as it is.
  const patientId = patientContext.patient_id ?? ''
  const [plan, setPlan] = useState<StoredCarePlan | null>(null)
  const [intent, setIntent] = useState('')
  const [planNote, setPlanNote] = useState('')
  const [savingPlan, setSavingPlan] = useState(false)

  useEffect(() => {
    let cancelled = false
    if (!patientId) {
      setPlan(null)
      setIntent('')
      return
    }
    void listCarePlans(patientId).then((plans) => {
      if (cancelled) return
      const first = plans?.[0] ?? null
      setPlan(first)
      setIntent(first?.intent ?? '')
    })
    return () => {
      cancelled = true
    }
  }, [patientId])

  const writePlan = useCallback(async () => {
    const text = intent.trim()
    if (!patientId || !text) return
    setSavingPlan(true)
    try {
      const saved = await saveCarePlan(patientId, {
        intent: text,
        title: plan?.title ?? null,
        author: plan?.author ?? null,
        status: plan?.status ?? 'active',
        id: plan?.id ?? null,
      })
      if (saved) {
        setPlan(saved)
        setPlanNote('The plan is in the record of the patient and goes into the FHIR bundle.')
      } else {
        setPlanNote('The record store did not take the plan — it is not in the record.')
      }
    } finally {
      setSavingPlan(false)
    }
  }, [intent, patientId, plan])

  // The visit note. It is **written by the clinician**, exactly like the
  // care plan: the app cannot write a note, and it never offers to
  // complete one. It stores the text as it was typed and prints it.
  const [note, setNote] = useState<StoredVisitNote | null>(null)
  const [noteBody, setNoteBody] = useState('')
  const [noteTitle, setNoteTitle] = useState('')
  const [noteAuthor, setNoteAuthor] = useState('')
  const [noteStatus, setNoteStatus] = useState<'draft' | 'signed'>('signed')
  const [savingNote, setSavingNote] = useState(false)
  const [noteNote, setNoteNote] = useState('')

  useEffect(() => {
    let cancelled = false
    if (!patientId) {
      setNote(null)
      setNoteBody('')
      setNoteTitle('')
      return
    }
    void listVisitNotes(patientId).then((notes) => {
      if (cancelled) return
      const first = notes?.[0] ?? null
      setNote(first)
      setNoteBody(first?.body ?? '')
      setNoteTitle(first?.title ?? '')
      setNoteAuthor(first?.author ?? '')
      setNoteStatus(first?.signed_at ? 'signed' : 'draft')
    })
    return () => {
      cancelled = true
    }
  }, [patientId])

  const writeNote = useCallback(async () => {
    const text = noteBody.trim()
    if (!patientId || !text) return
    setSavingNote(true)
    try {
      const saved = await saveVisitNote(patientId, {
        body: text,
        title: noteTitle.trim() || null,
        author: noteAuthor.trim() || null,
        // A note that is not signed is a draft, and the record says so.
        signed_at: noteStatus === 'signed' ? new Date().toISOString() : null,
        id: note?.id ?? null,
      })
      if (saved) {
        setNote(saved)
        setNoteNote(
          'The note is in the record of the patient and can be printed from the button below.',
        )
      } else {
        setNoteNote('The record store did not take the note — it is not in the record.')
      }
    } finally {
      setSavingNote(false)
    }
  }, [note, noteAuthor, noteBody, noteStatus, noteTitle, patientId])

  const handleExport = async (format: ExportFormat) => {
    setExportingName(format)
    setExportNote('')
    try {
      await onExport(format)
    } catch (error) {
      // A refused export has to say why. The export carries the data of
      // a patient out of the app, so a locked workstation refuses it,
      // and the clinician has to be told that rather than shown a
      // button that did nothing.
      setExportNote(error instanceof Error ? error.message : String(error))
    } finally {
      setExportingName(null)
    }
  }

  const handlePatientExport = async (kind: PatientExportKind) => {
    if (!patientId) return
    setPatientExporting(kind)
    setPatientExportNote('')
    try {
      const where = await exportPatientRecord(patientId, kind)
      if (where) setPatientExportNote(`written to ${where}`)
    } catch (error) {
      setPatientExportNote(
        error instanceof Error ? error.message : String(error),
      )
    } finally {
      setPatientExporting(null)
    }
  }

  const breath = modalityResults.breath?.results
  const cxr = modalityResults.cxr?.results
  const spiro = modalityResults.spirometry?.results
  const fusion = fusionResult?.fused_results

  /**
   * A number with its unit, or the words that say it was not measured.
   *
   * "LAV —%" is an em dash with a unit after it: it reads like a
   * measurement that failed to print.  "LAV not reported" says what
   * happened.
   */
  const measured = (
    value: number | null | undefined,
    digits: number,
    unit: string,
  ): string =>
    typeof value === 'number' && isFinite(value)
      ? `${value.toFixed(digits)}${unit}`
      : 'not reported'

  // one line per modality — the summary the report shows next to the name
  const FINDING_LINE: Record<string, string> = {
    breath: (() => {
      // The percentage is the model's own probability for the class it
      // chose - not a clinical confidence, and nothing on this machine
      // calibrated it.
      const probability = breath?.probabilities?.[breath?.prediction]
      return `Prediction: ${breath?.prediction ?? 'not predicted'}${typeof probability === 'number' ? ` · ${Math.round(probability * 100)}% probability` : ''} · trained on a paediatric corpus, not clinically validated`
    })(),
    cxr: (() => {
      // A list of findings that was not computed is not an empty list:
      // "none significant" says the film is normal.
      const findings = cxr?.positive_findings
      const text = Array.isArray(findings)
        ? findings.length
          ? findings.join(', ')
          : 'none significant'
        : 'not measured'
      return `Findings: ${text} · synthetic model, not a clinical finding`
    })(),
    spirometry: (() => {
      // Two different numbers: the pattern comes from a network trained
      // on synthetic traces, and the GOLD stage is the measured FEV₁
      // against the GLI-2012 reference value.  One line that says only
      // "Obstructive · GOLD 2" reads as if the model had produced both.
      const pattern = spiro?.pattern ?? 'not predicted'
      const stage = spiro?.gold_stage
      return `Pattern: ${pattern} (synthetic model)${stage ? ` · GOLD stage ${stage} (measured FEV₁ vs GLI-2012)` : ''}`
    })(),
    ct_emphysema: `Pattern: ${modalityResults.ct_emphysema?.results?.pattern ?? 'not measured'}${modalityResults.ct_emphysema?.results?.severity_label ? ` · ${modalityResults.ct_emphysema.results.severity_label}` : ''} · of the slice, not of the whole lung`,
    ct_quant: (() => {
      const r = modalityResults.ct_quant?.results
      if (!r) return 'Lung volume: not reported · LAV not reported · GG not reported · mean not reported'
      // The lung volume is absent when the scan cuts the lung: the line
      // says so instead of printing an em dash with a unit after it.
      const volume =
        r.lung_volume_ml != null
          ? `Lung volume: ${r.lung_volume_ml.toFixed(0)} ml`
          : 'Lung volume: not reported (the scan cuts the lung)'
      return `${volume} · LAV ${measured(r.lav_percent, 1, '%')} · GG ${measured(r.gg_percent, 1, '%')} · mean ${measured(r.mean_hu, 0, ' HU')}`
    })(),
    sleep_staging: modalityResults.sleep_staging?.results?.stage
      ? `Stage: ${modalityResults.sleep_staging.results.stage_label ?? modalityResults.sleep_staging.results.stage} · no AHI: the model has no respiratory events`
      : `Sleep efficiency: ${measured(modalityResults.sleep_staging?.results?.summary?.sleep_efficiency_percent, 1, '%')} · ${measured(modalityResults.sleep_staging?.results?.summary?.total_sleep_time_minutes, 0, ' min')} asleep`,
    adherence: (() => {
      const r = modalityResults.adherence?.results
      if (!r) return 'Session: not measured'
      // The session in the compact form, and the count of the sounds the
      // model heard.  "Doses taken" would claim that the drug was
      // inhaled; the recording carries the sounds and nothing else.
      const flow = r.mean_peak_flow_lpm != null ? ` · ${r.mean_peak_flow_lpm.toFixed(0)} L/min` : ''
      return `Session: ${adherenceSummary(r)}${flow}`
    })(),
    prognostication: (() => {
      const r = modalityResults.prognostication?.results
      if (!r) return 'Risk: not measured'
      // The model could not answer: the report says so and carries no
      // risk number.
      if (!prognosticationAvailable(r)) return 'Risk: not available — the model could not answer'
      const percentile = prognosticationPercentileLabel(r)
      return `Risk band: ${r.risk_band ?? 'not measured'}${percentile ? ` · ${percentile}` : ''}${r.survival_probability?.['1_year'] != null ? ` · 1-year survival ${Math.round(r.survival_probability['1_year'] * 100)}% (model estimate for the cohort)` : ''}`
    })(),
    classical_cv: (() => {
      const r = modalityResults.classical_cv?.results
      if (!r) return 'Measurement: not measured'
      if (r.analysis === 'nodule') {
        const largest = r.nodules?.[0]?.diameter_mm
        // A count that was not measured is absent, not zero: "0 nodules"
        // is a finding, and the rule did not make one.
        const count =
          r.nodule_count != null
            ? `${r.nodule_count} nodule${r.nodule_count === 1 ? '' : 's'}`
            : 'nodule count not measured'
        return `Measurement: ${count}${largest != null ? ` · largest ${largest} mm` : ''} · rule-based, no model`
      }
      if (r.analysis === 'airway') {
        return `Measurement: Pi10 ${measured(r.pi10, 2, ' mm')} · wall thickness ${measured(r.wall_thickness_mm, 2, ' mm')} · rule-based, no model`
      }
      return `Measurement: RV/LV ${measured(r.rv_lv_ratio, 2, '')}${r.rv_overloaded ? ' · right ventricle overloaded' : ''} · rule-based, no model`
    })(),
  }

  return (
    <div className="space-y-6 animate-fade-in max-w-4xl">
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Report Summary</h3>
          <span className="badge">
            {completed.length} {completed.length === 1 ? 'modality' : 'modalities'} complete
          </span>
        </div>

        <div className="p-3.5 space-y-4">
          {/* patient block */}
          <div className="inset-well p-3">
            <p className="text-[9.5px] uppercase tracking-widest text-[var(--text-faint)] mb-2">Patient</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-[12px]">
              <div><span className="text-[var(--text-faint)]">id</span> <span className="mono text-[var(--text)]">{patientContext.patient_id || 'not recorded'}</span></div>
              <div><span className="text-[var(--text-faint)]">age</span> <span className="mono text-[var(--text)]">{patientContext.age ?? 'not recorded'}</span></div>
              <div><span className="text-[var(--text-faint)]">sex</span> <span className="mono text-[var(--text)]">{patientContext.sex || 'not recorded'}</span></div>
              <div><span className="text-[var(--text-faint)]">bmi</span> <span className="mono text-[var(--text)]">{patientContext.bmi ?? 'not recorded'}</span></div>
            </div>
            {patientContext.medications && patientContext.medications.length > 0 && (
              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {patientContext.medications.map((m) => (
                  <span key={m} className="badge">{m}</span>
                ))}
              </div>
            )}
          </div>

          {/* findings per modality */}
          <div className="space-y-2">
            {completed.map(([mod, r]) => (
              <div key={mod} className="flex items-start gap-2.5 inset-well p-3">
                <CheckCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" style={{ color: 'var(--good)' }} aria-hidden="true" />
                <div className="flex-1 min-w-0">
                  <p className="text-[12px] text-[var(--text)]">{modalityLabel(mod)}</p>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5 break-words">
                    {FINDING_LINE[mod] ?? 'not reported'}
                    {r.inference_time_ms ? ` · ${r.inference_time_ms.toFixed(0)} ms` : ''}
                  </p>
                  {/* The note of the modality travels with the number.
                      It is where the condition lives — the corpus the
                      model was trained on, the rule that produced the
                      value, what the value is not — and a report that
                      carried the number without it would turn a model
                      output into a statement about the patient. */}
                  {typeof r.results?.clinical_note === 'string' && r.results.clinical_note.trim() && (
                    <p className="text-[10.5px] text-[var(--text-faint)] mt-1 leading-relaxed break-words">
                      {r.results.clinical_note}
                    </p>
                  )}
                </div>
              </div>
            ))}

            {fusionResult?.success && fusion && (
              <div className="flex items-start gap-2.5 inset-well p-3">
                {fusionAvailable(fusionResult) ? (
                  <CheckCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                ) : (
                  <Info className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" style={{ color: 'var(--text-faint)' }} aria-hidden="true" />
                )}
                <div>
                  <p className="text-[12px] text-[var(--text)]">
                    Multimodal fusion{fusionAvailable(fusionResult) ? '' : ' — no finding'}
                  </p>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5">
                    {fusionAvailable(fusionResult)
                      ? fusionResult.explanation ||
                        `Risk level: ${fusion.risk_level ?? 'not reported'}`
                      : fusionResult.explanation ||
                        'The fusion head was never trained, so it reports no finding.'}
                  </p>
                </div>
              </div>
            )}

            {failed.map(([mod, r]) => (
              <div
                key={mod}
                role="alert"
                className="flex items-start gap-2.5 p-3"
                style={{ border: '1px solid rgba(209,85,85,0.3)', borderRadius: 3, background: 'rgba(209,85,85,0.06)' }}
              >
                <AlertCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" style={{ color: 'var(--bad)' }} aria-hidden="true" />
                <div>
                  <p className="text-[12px] text-[var(--text)]">{modalityLabel(mod)} failed</p>
                  <p className="text-[11px] text-[var(--text-faint)] mt-0.5">{r.error || 'Unknown error'}</p>
                </div>
              </div>
            ))}

            {completed.length === 0 && failed.length === 0 && (
              <p className="text-[12px] text-[var(--text-faint)]">No results yet — run a modality analysis first. The report fills itself as results arrive.</p>
            )}
          </div>

          {/* the care plan of the clinician */}
          <div className="inset-well p-3">
            <div className="flex items-center gap-2 mb-2">
              <ClipboardList className="w-3.5 h-3.5 flex-shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
              <p className="text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Care plan</p>
              {plan && (
                <span className="badge ml-auto">in the record</span>
              )}
            </div>
            <label className="block">
              <span className="sr-only">What is going to be done for this patient</span>
              <textarea
                value={intent}
                onChange={(event) => setIntent(event.target.value)}
                rows={3}
                placeholder="What is going to be done for this patient, and why. Written by the clinician — the app does not propose a treatment."
                className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1.5 text-[12px] text-[var(--text)] resize-y"
              />
            </label>
            <div className="flex items-center gap-2 mt-2">
              <button
                onClick={() => void writePlan()}
                disabled={savingPlan || !intent.trim() || !patientId}
                className="btn-secondary px-2.5 disabled:opacity-40"
              >
                {savingPlan ? 'Saving…' : plan ? 'Update the plan' : 'Save the plan'}
              </button>
              {planNote && (
                <p className="text-[10.5px] text-[var(--text-faint)]">{planNote}</p>
              )}
            </div>
          </div>

          {/* the visit note of the clinician */}
          <div className="inset-well p-3">
            <div className="flex items-center gap-2 mb-2">
              <FileText className="w-3.5 h-3.5 flex-shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
              <p className="text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Visit note</p>
              {note && (
                <span className="badge ml-auto">
                  {note.signed_at ? 'signed' : 'draft'} · in the record
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 mb-2">
              <label className="block">
                <span className="sr-only">What the visit was</span>
                <input
                  value={noteTitle}
                  onChange={(event) => setNoteTitle(event.target.value)}
                  placeholder="What the visit was"
                  className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1.5 text-[12px] text-[var(--text)]"
                />
              </label>
              <label className="block">
                <span className="sr-only">Who wrote the note</span>
                <input
                  value={noteAuthor}
                  onChange={(event) => setNoteAuthor(event.target.value)}
                  placeholder="Who wrote it"
                  className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1.5 text-[12px] text-[var(--text)]"
                />
              </label>
              <label className="block">
                <span className="sr-only">Draft or signed</span>
                <select
                  value={noteStatus}
                  onChange={(event) => setNoteStatus(event.target.value as 'draft' | 'signed')}
                  className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1.5 text-[12px] text-[var(--text)]"
                >
                  <option value="signed">signed</option>
                  <option value="draft">draft</option>
                </select>
              </label>
            </div>
            <label className="block">
              <span className="sr-only">The note of the visit</span>
              <textarea
                value={noteBody}
                onChange={(event) => setNoteBody(event.target.value)}
                rows={7}
                placeholder="The note of the visit. Written by the clinician — the app does not draft it, does not complete it and does not rewrite it."
                className="w-full bg-[var(--bg)] border border-[var(--border-soft)] rounded-[3px] px-2 py-1.5 text-[12px] text-[var(--text)] resize-y font-mono"
              />
            </label>
            <div className="flex items-center gap-2 mt-2 flex-wrap">
              <button
                onClick={() => void writeNote()}
                disabled={savingNote || !noteBody.trim() || !patientId}
                className="btn-secondary px-2.5 disabled:opacity-40"
              >
                {savingNote ? 'Saving…' : note ? 'Update the note' : 'Save the note'}
              </button>
              <button
                onClick={() => void handlePatientExport('visit-note')}
                disabled={!patientId || !note || patientExporting !== null}
                className="btn-secondary px-2.5 disabled:opacity-40"
                title={
                  note
                    ? 'The note as the clinician wrote it, with the measurements of the record as the context'
                    : 'Save a note first — there is nothing to print'
                }
              >
                <FileText className="w-3 h-3" aria-hidden="true" />
                {patientExporting === 'visit-note' ? 'Writing…' : 'Print the note'}
              </button>
              {noteNote && (
                <p className="text-[10.5px] text-[var(--text-faint)]">{noteNote}</p>
              )}
            </div>
            <p className="mt-2 text-[10px] text-[var(--text-faint)]">
              The printed note carries the text above and, underneath it, the
              measurements of the record as the context it was written in. The
              app does not write the note.
            </p>
          </div>

          {/* disclaimer */}
          <div className="flex items-start gap-2 text-[10.5px] text-[var(--text-faint)]">
            <Info className="w-3 h-3 flex-shrink-0 mt-0.5" aria-hidden="true" />
            <p>research tool, not a medical device — confirm findings with a clinician.</p>
          </div>
        </div>

        <div className="px-3.5 py-3 space-y-2" style={{ borderTop: '1px solid var(--border-soft)', background: 'var(--chrome)' }}>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[10.5px] text-[var(--text-faint)] mr-1 font-mono">whole record</span>
            {PATIENT_EXPORTS.map((kind) => (
              <button
                key={kind}
                onClick={() => void handlePatientExport(kind)}
                disabled={!patientId || patientExporting !== null}
                className="btn-secondary px-2.5 disabled:opacity-40"
                title={
                  kind === 'zip'
                    ? 'Summary PDF, both CSVs, the FHIR bundle and one report per examination'
                    : undefined
                }
              >
                <FolderDown className="w-3 h-3" aria-hidden="true" />
                {patientExporting === kind ? 'Writing…' : exportLabel(kind)}
              </button>
            ))}
          </div>
          <p className="text-[10px] text-[var(--text-faint)]">
            The longitudinal PDF, the measurement CSV and the ZIP are built from the
            record store of this machine — not from the results of this window.
          </p>
          {patientExportNote && (
            <p className="text-[10.5px] text-[var(--text-muted)] break-all">{patientExportNote}</p>
          )}
        </div>

        <div className="px-3.5 py-3 flex flex-wrap items-center gap-2" style={{ borderTop: '1px solid var(--border-soft)', background: 'var(--chrome)' }}>
          <span className="text-[10.5px] text-[var(--text-faint)] mr-1 font-mono">export</span>
          {(Object.keys(FORMAT_LABELS) as ExportFormat[]).map((fmt) => (
            <button
              key={fmt}
              onClick={() => handleExport(fmt)}
              disabled={exporting !== null}
              className="btn-secondary px-2.5 disabled:opacity-40"
            >
              <Download className="w-3 h-3" aria-hidden="true" />
              {exporting === fmt ? 'Saving…' : FORMAT_LABELS[fmt]}
            </button>
          ))}
          {exportNote && (
            <p className="text-[10.5px] text-[var(--bad)] break-all w-full">{exportNote}</p>
          )}
        </div>
      </div>
    </div>
  )
}
