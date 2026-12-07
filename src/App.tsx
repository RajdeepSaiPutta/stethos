import React, { useEffect, useState, useCallback, useRef } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { listen, Event } from '@tauri-apps/api/event'
import { open as openDialog, save as saveDialog } from '@tauri-apps/plugin-dialog'
import {
  Mic2, Image, Activity, FileText,
  Layers, Settings2, PanelLeftOpen, PanelLeftClose, History,
  Users, LayoutDashboard, Scan, Boxes, Moon, Pill, TrendingUp, Ruler,
  Calculator, Aperture,
} from 'lucide-react'
import { ModalityPanel } from './components/ModalityPanel'
import { RadiographViewer } from './components/RadiographViewer'
import { FusionPanel } from './components/FusionPanel'
import { PatientContextPanel } from './components/PatientContextPanel'
import { ReportPanel } from './components/ReportPanel'
import { ClinicalScoresPanel } from './components/ClinicalScoresPanel'
import { ModelManager } from './components/ModelManager'
import { StatusBar } from './components/StatusBar'
import { HistoryPanel } from './components/HistoryPanel'
import * as records from './lib/records'
import { TimelinePanel } from './components/TimelinePanel'
import { StreamingInference } from './components/StreamingInference'
import { OperatorLock } from './components/OperatorLock'
import { addStudy, basename, summarizeResult } from './lib/studies'
import { extractProbabilities } from './lib/confidence'
import * as sidecar from './lib/sidecar'
import { operatorToken } from './lib/operatorSession'
import { spirometryValue } from './lib/format'
import { fusionAvailable, fusionInputModalities, FUSION_INPUT_MODALITIES } from './lib/fusion'
import { prognosticationAvailable, prognosticationPercentileLabel } from './lib/prognostication'
import { adherenceSummary } from './lib/adherence'
import { modalityCondition, modalityMarker } from './lib/provenance'
import {
  isResearchOnly,
  researchMode,
  setResearchMode,
  type PanelEvidence,
} from './lib/evidence'
import type { FusionResult } from './lib/types'

interface ModalityResult {
  modality: string
  success: boolean
  results?: Record<string, any>
  metadata?: Record<string, any>
  error?: string
  inference_time_ms?: number
}

interface PatientContext {
  patient_id: string
  age?: number
  sex?: string
  height_cm?: number
  weight_kg?: number
  bmi?: number
  medications?: string[]
  allergies?: string[]
  comorbidities?: string[]
}

type View =
  | 'dashboard'
  | 'breath'
  | 'cxr'
  | 'cxr_viewer'
  | 'spirometry'
  | 'ct_emphysema'
  | 'ct_quant'
  | 'sleep_staging'
  | 'adherence'
  | 'prognostication'
  | 'classical_cv'
  | 'fusion'
  | 'history'
  | 'timeline'
  | 'scores'
  | 'report'
  | 'models'

const VIEW_TITLES: Record<View, string> = {
  dashboard: 'Session',
  breath: 'Breath Sounds',
  cxr: 'Chest X-Ray',
  cxr_viewer: 'X-Ray Imaging',
  spirometry: 'Spirometry',
  ct_emphysema: 'CT Emphysema',
  ct_quant: 'CT Quantification',
  sleep_staging: 'Sleep Staging',
  adherence: 'Inhaler Adherence',
  prognostication: 'Survival Prognosis',
  classical_cv: 'CT Measurements',
  fusion: 'Fusion',
  history: 'History & Compare',
  timeline: 'Timeline',
  scores: 'Clinical Scores',
  report: 'Report',
  models: 'Models',
}

const MODALITIES = [
  { id: 'breath', label: 'Breath Sounds', icon: Mic2, hint: 'wav · mp3 · flac' },
  { id: 'cxr', label: 'Chest X-Ray', icon: Image, hint: 'dcm · png · jpg' },
  { id: 'spirometry', label: 'Spirometry', icon: Activity, hint: 'json · csv' },
] as const

// The clinical workstations. They are separate from the three original
// modalities because they are separate products: a CT volume, a whole night
// of EEG and an inhaler recording are not variants of the same input.
const CLINICAL_MODALITIES = [
  { id: 'ct_emphysema', label: 'CT Emphysema', icon: Scan, hint: 'dcm · nii · npy' },
  { id: 'ct_quant', label: 'CT Quantification', icon: Boxes, hint: 'nii · npy' },
  { id: 'sleep_staging', label: 'Sleep Staging', icon: Moon, hint: 'edf · csv · npy' },
  { id: 'adherence', label: 'Inhaler Adherence', icon: Pill, hint: 'wav · mp3 · flac' },
  { id: 'prognostication', label: 'Survival Prognosis', icon: TrendingUp, hint: 'nii · dcm · zip' },
  { id: 'classical_cv', label: 'CT Measurements', icon: Ruler, hint: 'nii · npy' },
] as const

// The imaging section.
//
// The viewer reads the pixels of a radiograph and shows them.  It runs
// no model, so it is not behind the research switch and it produces no
// finding.  The chest X-ray **analysis** is in the modalities above,
// and it is behind the switch, because its weights were trained on
// synthetic radiographs.
const IMAGING_VIEWS = [
  { id: 'cxr_viewer', label: 'X-Ray Imaging', icon: Aperture, hint: 'dcm · png · jpg' },
] as const

// The three modalities the fusion head reads. The clinical workstations
// are deliberately outside of it — mixing a CT volume into a
// breath/x-ray/spirometry fusion would be a number without a model behind
// it. The list lives in `lib/fusion` so that the panel, the dashboard and
// the trigger below cannot drift apart.
const FUSION_MODALITIES = FUSION_INPUT_MODALITIES

// every view except the three modality workspaces
const OTHER_VIEWS: { id: View; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'dashboard', label: 'Session', icon: LayoutDashboard },
  { id: 'fusion', label: 'Fusion', icon: Layers },
  { id: 'history', label: 'History', icon: History },
  { id: 'timeline', label: 'Timeline', icon: TrendingUp },
  { id: 'scores', label: 'Clinical Scores', icon: Calculator },
  { id: 'report', label: 'Report', icon: FileText },
  { id: 'models', label: 'Models', icon: Settings2 },
]

export function App() {
  const [view, setView] = useState<View>('dashboard')

  // Load patient registry and current patient from localStorage
  const [patientRegistry, setPatientRegistry] = useState<Record<string, PatientContext>>(() => {
    try { return JSON.parse(localStorage.getItem('stethos.patients') || '{}') } catch { return {} }
  })
  const [patientContext, setPatientContext] = useState<PatientContext>(() => {
    try {
      const currentId = localStorage.getItem('stethos.currentPatient')
      const registry = JSON.parse(localStorage.getItem('stethos.patients') || '{}')
      if (currentId && registry[currentId]) return registry[currentId]
    } catch {}
    return { patient_id: '', age: undefined, sex: '' }
  })

  // Track whether a patient has been selected (for first-launch welcome screen)
  const [patientSelected, setPatientSelected] = useState(() => {
    try {
      return !!localStorage.getItem('stethos.currentPatient')
    } catch { return false }
  })

  // Session data is now per-patient: load from stethos.session.{patient_id}
  const [modalityResults, setModalityResults] = useState<Record<string, ModalityResult>>(() => {
    if (!patientContext.patient_id) return {}
    try {
      return JSON.parse(localStorage.getItem(`stethos.session.${patientContext.patient_id}`) || '{}').results || {}
    } catch { return {} }
  })
  const [fusionResult, setFusionResult] = useState<FusionResult | null>(() => {
    if (!patientContext.patient_id) return null
    try {
      return JSON.parse(localStorage.getItem(`stethos.session.${patientContext.patient_id}`) || '{}').fusion || null
    } catch { return null }
  })

  // Persist patient registry
  useEffect(() => {
    try { localStorage.setItem('stethos.patients', JSON.stringify(patientRegistry)) } catch {}
  }, [patientRegistry])

  // Read the patients of the machine.
  //
  // The registry of the browser profile is the copy the app works with;
  // the record store of the machine is the copy that belongs to the
  // clinic. The store is read once at the start and merged into the
  // registry: a patient that is only in the store is a patient the
  // clinician would otherwise not see. The store wins - it is the one
  // that is written by every session of every profile.
  useEffect(() => {
    let cancelled = false
    records.listPatients().then((stored) => {
      if (cancelled || !stored || stored.length === 0) return
      setPatientRegistry((previous) => {
        const next = { ...previous }
        for (const patient of stored) {
          next[patient.patient_id] = {
            patient_id: patient.patient_id,
            age: patient.age ?? undefined,
            sex: patient.sex ?? undefined,
            height_cm: patient.height_cm ?? undefined,
            weight_kg: patient.weight_kg ?? undefined,
            bmi: patient.bmi ?? undefined,
            medications: patient.medications ?? [],
            allergies: patient.allergies ?? [],
            comorbidities: patient.comorbidities ?? [],
          }
        }
        return next
      })
    })
    return () => { cancelled = true }
  }, [])

  // Write the current patient into the record of the machine.
  //
  // The write is delayed by a moment: the panel that edits the patient
  // fires on every keystroke, and a record store that is written twice
  // a second is a record store nobody trusts.
  useEffect(() => {
    if (!patientContext.patient_id) return
    const timer = setTimeout(() => {
      void records.savePatient({
        patient_id: patientContext.patient_id,
        age: patientContext.age,
        sex: patientContext.sex,
        height_cm: patientContext.height_cm,
        weight_kg: patientContext.weight_kg,
        bmi: patientContext.bmi,
        medications: patientContext.medications,
        allergies: patientContext.allergies,
        comorbidities: patientContext.comorbidities,
      })
    }, 800)
    return () => clearTimeout(timer)
  }, [patientContext])

  // Persist current patient selection
  useEffect(() => {
    localStorage.setItem('stethos.currentPatient', patientContext.patient_id || '')
    if (patientContext.patient_id) setPatientSelected(true)
  }, [patientContext.patient_id])

  // Persist session data per patient
  useEffect(() => {
    if (!patientContext.patient_id) return
    try {
      localStorage.setItem(`stethos.session.${patientContext.patient_id}`, JSON.stringify({
        at: Date.now(),
        results: modalityResults,
        fusion: fusionResult,
      }))
    } catch { /* storage full — session persistence is best-effort */ }
  }, [patientContext.patient_id, modalityResults, fusionResult])

  // When patientContext changes (switch patient), reload that patient's session
  useEffect(() => {
    if (!patientContext.patient_id) {
      setModalityResults({})
      setFusionResult(null)
      return
    }
    try {
      const session = JSON.parse(localStorage.getItem(`stethos.session.${patientContext.patient_id}`) || '{}')
      setModalityResults(session.results || {})
      setFusionResult(session.fusion || null)
    } catch {
      setModalityResults({})
      setFusionResult(null)
    }
  }, [patientContext.patient_id])

  // capture every js error into a local diagnostics ring so crashes that
  // reset ui state leave a trace we can inspect
  useEffect(() => {
    const record = (msg: string, stack: string) => {
      try {
        const list: any[] = JSON.parse(localStorage.getItem('stethos.errors') || '[]')
        list.push({ at: Date.now(), msg, stack: stack.slice(0, 400) })
        localStorage.setItem('stethos.errors', JSON.stringify(list.slice(-20)))
      } catch { /* ignore */ }
      // eslint-disable-next-line no-console
      console.error('[stethos diagnostics]', msg)
    }
    const onErr = (e: ErrorEvent) => record(e.message || 'error', ((e as any).error?.stack as string) || '')
    const onRej = (e: PromiseRejectionEvent) => record('unhandled rejection: ' + String(e.reason).slice(0, 300), '')
    window.addEventListener('error', onErr)
    window.addEventListener('unhandledrejection', onRej)
    return () => {
      window.removeEventListener('error', onErr)
      window.removeEventListener('unhandledrejection', onRej)
    }
  }, [])
  const [isProcessing, setIsProcessing] = useState(false)
  const [gpuInfo, setGpuInfo] = useState<any>(null)
  const [deviceBusy, setDeviceBusy] = useState(false)
  const [modelsLoaded, setModelsLoaded] = useState<Record<string, boolean>>({})
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [backendNote, setBackendNote] = useState<string | null>(null)
  // The research switch. It is off by default and it gates the panels
  // whose weights have no clinical validation and the head that was
  // never trained. The setting is kept for the session and in the
  // browser storage, so a reload does not quietly put a research panel
  // back in front of the clinician.
  const [researchOn, setResearchOn] = useState(() => researchMode())
  const [panelEvidence, setPanelEvidence] = useState<Record<string, PanelEvidence>>({})

  const toggleResearch = useCallback(() => {
    setResearchOn((on) => {
      const next = !on
      setResearchMode(next)
      return next
    })
  }, [])

  // The evidence of every panel, read once from the sidecar. It is the
  // same registry the export reads, so the badge on the panel and the
  // line in the report cannot disagree.
  useEffect(() => {
    let cancelled = false
    const read = async () => {
      try {
        const answer = await sidecar.evidence()
        if (!cancelled && answer?.panels) setPanelEvidence(answer.panels)
      } catch {
        // A sidecar that does not answer leaves the panels without a
        // badge. The badge is information, not a gate: the gate is the
        // switch itself.
      }
    }
    void read()
    return () => {
      cancelled = true
    }
  }, [])

  // A panel that needs the research switch cannot stay open when the
  // switch is turned off.
  useEffect(() => {
    if (!researchOn && isResearchOnly(view)) setView('dashboard')
  }, [researchOn, view])

  // always-current mirror of modalityResults for callbacks that fire long
  // after their render (slow inference resolving over a newer run otherwise
  // clobbers the other modality's result)
  const modalityResultsRef = useRef<Record<string, ModalityResult>>({})

  // The app runs either inside the Tauri shell (the packaged app) or in
  // a plain browser (the vite dev server).  Inside the shell the sidecar
  // is a command of the Rust side; in the browser it is the local HTTP
  // server the developer started.  Everything below asks this question
  // before it reaches for `invoke`.
  const insideTauri = sidecar.insideTauri()

  // returns true when the sidecar bridge is healthy. with recover=true a failed
  // probe triggers an actual restart: SidecarManager adopts an already-healthy
  // sidecar or spawns a fresh one, so a killed/crashed backend self-heals.
  const checkHealth = useCallback(async (recover = false): Promise<boolean> => {
    try {
      if (!insideTauri) {
        // Browser preview (the vite dev server): there is no Tauri shell,
        // so the sidecar is reached over its own HTTP API.  The sidecar
        // is a local process the developer started, and the answer is
        // the real one - not a guess, so that the panels and the
        // inference agree about what the machine can do.
        const health = await sidecar.health()
        setGpuInfo(health)
        const models = await sidecar.models()
        const loaded: Record<string, boolean> = {}
        models.plugins.forEach((p: { name: string; loaded: boolean }) => { loaded[p.name] = p.loaded })
        setModelsLoaded(loaded)
        setBackendNote(null)
        return true
      }
      let health: any
      try {
        health = await invoke('python_health_check')
      } catch (probeErr) {
        if (!recover) throw probeErr
        console.warn('sidecar probe failed, attempting restart:', probeErr)
        await invoke('start_sidecar')
        health = await invoke('python_health_check')
      }
      setGpuInfo(health)
      const models = (await invoke('list_models')) as { plugins: { name: string; loaded: boolean }[] }
      const loaded: Record<string, boolean> = {}
      models.plugins.forEach((p) => { loaded[p.name] = p.loaded })
      setModelsLoaded(loaded)
      setBackendNote(null)

      // sticky device mode: a sidecar restart/reset drops its device override,
      // re-pin gpu whenever the sidecar reports cpu while the user chose gpu
      const pinned = localStorage.getItem('stethos.device')
      if (pinned === 'gpu' && health.device === 'cpu' && health.cuda_available) {
        try {
          const h2 = await invoke('set_device', { device: 'auto' })
          setGpuInfo(h2)
        } catch (e) { console.warn('device re-pin failed (retries next poll):', e) }
      }
      return true
    } catch (e) {
      console.error('Health check failed:', e)
      return false
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    const boot = async () => {
      // first-run: the sidecar spawns and loads weights, which can take a
      // while. retry instead of leaving the ui in a dead-end state.
      for (let i = 0; i < 8 && !cancelled; i++) {
        if (await checkHealth(true)) return
        await new Promise((r) => setTimeout(r, 2000))
      }
      if (!cancelled) setBackendNote('unreachable')
    }
    boot()
    // keep-healing: if the sidecar dies later, the next poll restarts it
    const interval = setInterval(() => { checkHealth(true) }, 30000)
    return () => { cancelled = true; clearInterval(interval) }
  }, [checkHealth])

  // the cpu|gpu segmented control is a real switch: it pins the sidecar to
  // a device (cpu) or back to auto (its best accelerator) and re-loads the
  // plugins there. browser preview can't reach the bridge, so it stays a
  // read-only indicator there.
  const switchDevice = useCallback(async (want: 'cpu' | 'gpu') => {
    if (deviceBusy) return
    setDeviceBusy(true)
    try {
      localStorage.setItem('stethos.device', want) // survives app restarts
      const health = insideTauri
        ? await invoke('set_device', { device: want === 'gpu' ? 'auto' : 'cpu' })
        : await sidecar.setDevice(want === 'gpu' ? 'auto' : 'cpu')
      setGpuInfo(health)
    } catch (e) {
      console.error('Device switch failed:', e)
      checkHealth()
    } finally {
      setDeviceBusy(false)
    }
  }, [deviceBusy, checkHealth])

  useEffect(() => {
    // the tauri event bridge only exists inside the app shell; calling listen()
    // in browser preview throws an unhandled rejection at startup
    const insideTauri = typeof window !== 'undefined' && ('__TAURI_INTERNALS__' in window || '__TAURI__' in window)
    if (!insideTauri) return
    const unlisten = listen('python-output', (event: Event<string>) => {
      console.log('[Python]', event.payload)
    })
    return () => {
      unlisten.then(f => f())
    }
  }, [])

  /**
   * Write the run into the record of the machine: the examination, and
   * every value that a device measured.
   *
   * The record store is the copy that belongs to the machine (the
   * sidecar's SQLite file). The history of the browser profile stays
   * where it is; this is the other copy, the one a clinic keeps.
   */
  const recordInStore = async (
    modality: string,
    result: ModalityResult,
    label: string,
  ) => {
    const patientId = patientContext.patient_id
    if (!patientId || !result?.success) return
    try {
      const performedAt = new Date().toISOString()
      const studyId = await records.recordStudy({
        patient_id: patientId,
        modality,
        performed_at: performedAt,
        source: label,
        summary: summarizeResult(modality, result),
        result: result.results,
        duration_ms:
          typeof result.inference_time_ms === 'number'
            ? Math.round(result.inference_time_ms)
            : undefined,
      })
      const observations = records.observationsFromResult(
        modality,
        result,
        patientId,
        studyId,
        performedAt,
      )
      if (observations.length) await records.recordObservations(observations)
    } catch (e) {
      console.error('the record store did not answer', e)
    }
  }

  const runModalityInference = async (modality: string, filePath: string, options: Record<string, any> = {}) => {
    setIsProcessing(true)
    try {
      // Tauri v2 matches invoke args by camelCase of the rust parameter name
      // (input_path -> inputPath); snake_case keys silently fail with
      // "missing required key ..." from inside the dialog/drop flow.
      const result = insideTauri
        ? await invoke<ModalityResult>('run_inference', {
            modality,
            inputPath: filePath,
            options,
          })
        : (await sidecar.inferFile(modality, filePath, options)) as ModalityResult
      // functional update: never writes from a stale snapshot, so a slow run
      // finishing late can't wipe another modality's result
      setModalityResults(prev => {
        const next = { ...prev, [modality]: result }
        modalityResultsRef.current = next
        return next
      })

      // record the run in the local history timeline
      if (result?.success) {
        try {
          addStudy({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            at: Date.now(),
            modality: modality as any,
            patient_id: patientContext.patient_id || 'unassigned',
            file_name: basename(filePath),
            ok: true,
            summary: summarizeResult(modality, result),
            probabilities: ((): Record<string, number> | undefined => {
              const p = extractProbabilities(modality, result.results)
              return p ?? undefined
            })(),
            detail: result.results,
            duration_ms: result.inference_time_ms,
          })
        } catch (e) { console.error('history record failed', e) }
        // and into the record of the machine
        void recordInStore(modality, result, basename(filePath))
      }

      // Auto-run fusion once two of the three fused modalities have results.
      // The fusion head only knows breath, x-ray and spirometry, so the five
      // clinical workstations never trigger it.
      const newer = modalityResultsRef.current
      const successes = FUSION_MODALITIES.filter((m) => newer[m]?.success).length
      if (successes >= 2 && (FUSION_MODALITIES as readonly string[]).includes(modality)) {
        await runFusion(modality, result)
      }
      return result
    } catch (e) {
      console.error('Inference failed:', e)
      // surface the failure for this modality instead of silently doing
      // nothing — the panel renders result.error
      const err = e instanceof Error ? e.message : String(e)
      setModalityResults(prev => {
        const next = { ...prev, [modality]: { modality, success: false, error: err } as ModalityResult }
        modalityResultsRef.current = next
        return next
      })
      throw e
    } finally {
      setIsProcessing(false)
    }
  }

  /**
   * Runs a modality on data the front end already holds - the live
   * spirometry session measures the test itself and hands the numbers
   * over without a file in between.
   */
  const runModalityInferenceData = async (
    modality: string,
    data: Record<string, any>,
    options: Record<string, any> = {},
    label = 'live session',
  ) => {
    setIsProcessing(true)
    try {
      const result = insideTauri
        ? await invoke<ModalityResult>('run_inference_data', {
            modality,
            data,
            options,
          })
        : (await sidecar.inferData(modality, data, options)) as ModalityResult
      setModalityResults(prev => {
        const next = { ...prev, [modality]: result }
        modalityResultsRef.current = next
        return next
      })

      if (result?.success) {
        try {
          addStudy({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            at: Date.now(),
            modality: modality as any,
            patient_id: patientContext.patient_id || 'unassigned',
            file_name: label,
            ok: true,
            summary: summarizeResult(modality, result),
            probabilities: ((): Record<string, number> | undefined => {
              const p = extractProbabilities(modality, result.results)
              return p ?? undefined
            })(),
            detail: result.results,
            duration_ms: result.inference_time_ms,
          })
        } catch (e) { console.error('history record failed', e) }
        // and into the record of the machine
        void recordInStore(modality, result, label)
      }

      const newer = modalityResultsRef.current
      const successes = FUSION_MODALITIES.filter((m) => newer[m]?.success).length
      if (successes >= 2 && (FUSION_MODALITIES as readonly string[]).includes(modality)) {
        await runFusion(modality, result)
      }
      return result
    } catch (e) {
      console.error('Inference failed:', e)
      const err = e instanceof Error ? e.message : String(e)
      setModalityResults(prev => {
        const next = { ...prev, [modality]: { modality, success: false, error: err } as ModalityResult }
        modalityResultsRef.current = next
        return next
      })
      throw e
    } finally {
      setIsProcessing(false)
    }
  }

  const runFusion = async (newModality?: string, newResult?: ModalityResult) => {
    // read from the always-current ref, not a possibly-stale closure
    const merged = newModality && newResult
      ? { ...modalityResultsRef.current, [newModality]: newResult }
      : modalityResultsRef.current
    const successfulModalities = Object.entries(merged)
      .filter(([name, r]) => (FUSION_MODALITIES as readonly string[]).includes(name) && r?.success)
      .reduce<Record<string, ModalityResult>>((acc, [k, v]) => ({ ...acc, [k]: v as ModalityResult }), {})

    if (Object.keys(successfulModalities).length < 2) return

    setIsProcessing(true)
    try {
      // run_fusion_inference's rust signature is a single `inputs` object;
      // Tauri v2 arg casing also requires camelCase nested keys stay as the
      // python FusionRequest expects (snake_case fields inside the payload).
      const result = insideTauri
        ? await invoke<FusionResult>('run_fusion_inference', {
            inputs: {
              modalities: successfulModalities,
              patient_context: patientContext,
              fusion_options: {},
            },
          })
        : (await sidecar.fuse(successfulModalities, patientContext.patient_id)) as FusionResult
      setFusionResult(result)

      // fusion runs are timeline entries too
      if (result?.success) {
        try {
          addStudy({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            at: Date.now(),
            modality: 'fusion',
            patient_id: patientContext.patient_id || 'unassigned',
            ok: true,
            summary: summarizeResult('fusion', result),
            detail: {
              ...(result.fused_results || {}),
              explanation: result.explanation,
              // The record keeps the reason next to the explanation, so
              // the history says why there is no finding.
              available: result.available !== false,
              reason: result.reason,
            },
            duration_ms: undefined,
          })
        } catch (e) { console.error('history record failed', e) }
      }
    } catch (e) {
      console.error('Fusion failed:', e)
    } finally {
      setIsProcessing(false)
    }
  }

  /**
   * The options of a run, with the patient of the record.
   *
   * The sidecar reports a change over time by comparing the visits of
   * the **same** patient, and it can only know that when the request
   * names the patient - the machine serves one patient at a time, but
   * it serves many of them in a row.  The id travels in the options,
   * so that the native path and the sidecar path carry it alike.
   */
  const optionsForPatient = (options: Record<string, any>) => {
    const id = patientContext.patient_id?.trim()
    if (!id) return options
    return { ...options, patient_id: id }
  }

  const handleFileSelect = async (
    modality: string,
    filePath?: string,
    options: Record<string, any> = {}
  ) => {
    console.log('[handleFileSelect] called with modality:', modality, 'filePath:', filePath)
    options = optionsForPatient(options)
    // dropped files arrive with an absolute path (tauri injects it) — skip the
    // dialog and run directly on them
    if (filePath) {
      console.log('[handleFileSelect] using dropped file path')
      await runModalityInference(modality, filePath, options)
      return
    }
    const filters = {
      breath: [{ name: 'Audio', extensions: ['wav', 'mp3', 'flac'] }],
      cxr: [{ name: 'Images', extensions: ['dcm', 'dicom', 'png', 'jpg', 'jpeg'] }],
      spirometry: [{ name: 'Data', extensions: ['json', 'csv'] }],
      ct_emphysema: [{ name: 'CT', extensions: ['dcm', 'dicom', 'nii', 'gz', 'npy', 'png', 'jpg', 'jpeg', 'tif', 'tiff'] }],
      ct_quant: [{ name: 'CT volume', extensions: ['nii', 'gz', 'npy'] }],
      sleep_staging: [{ name: 'EEG', extensions: ['edf', 'csv', 'npy'] }],
      adherence: [{ name: 'Audio', extensions: ['wav', 'mp3', 'flac', 'npy'] }],
      prognostication: [{ name: 'CT', extensions: ['nii', 'gz', 'npy', 'dcm', 'dicom', 'zip'] }],
      classical_cv: [{ name: 'CT volume', extensions: ['nii', 'gz', 'npy', 'dcm', 'dicom'] }],
    }
    try {
      const file = await openDialog({ filters: filters[modality as keyof typeof filters], multiple: false })
      console.log('[handleFileSelect] openDialog returned:', file)
      if (file) {
        await runModalityInference(modality, Array.isArray(file) ? file[0] : file, options)
      }
    } catch (e) {
      console.error('[handleFileSelect] openDialog error:', e)
    }
  }

  const handleDataSelect = async (
    modality: string,
    data: Record<string, any>,
    options: Record<string, any> = {},
    label = 'live session',
  ) => {
    await runModalityInferenceData(modality, data, optionsForPatient(options), label)
  }

  const exportReport = async (format: 'pdf' | 'fhir' | 'dicom-sr' | 'json') => {
    const filePath = await saveDialog({
      filters: [{ name: format.toUpperCase(), extensions: [format === 'dicom-sr' ? 'dcm' : format] }],
      defaultPath: `stethos-report-${Date.now()}.${format === 'dicom-sr' ? 'dcm' : format}`
    })
    if (filePath) {
      // The care plan of the clinician, when there is one. It is read
      // from the record of the machine, so the exported bundle carries
      // the plan that is in the record and not a second copy of it that
      // only lives in the window. A patient without a plan gets a bundle
      // without a CarePlan — the app never writes one itself.
      let carePlan: records.StoredCarePlan | undefined
      try {
        const plans = await records.listCarePlans(patientContext.patient_id ?? '')
        const active = (plans ?? []).find((plan) => (plan.status ?? 'active') === 'active')
        if (active) carePlan = active
      } catch {
        // A record store that cannot be reached must not stop the
        // export: the report is still worth writing.
      }
      const data = {
        patient_context: patientContext,
        // every result of this session — the clinical modalities included, so
        // the exported report is the whole session and not the first three
        // modalities of it
        results: modalityResultsRef.current,
        breath: modalityResults.breath,
        cxr: modalityResults.cxr,
        spirometry: modalityResults.spirometry,
        fusion: fusionResult,
        ...(carePlan ? { care_plan: carePlan } : {}),
      }
      if (insideTauri) {
        await invoke('export_report', {
          format,
          data,
          outputPath: filePath,
          operator: operatorToken() || null,
        })
      } else {
        await sidecar.exportReport(format, data, filePath)
      }
      // The report that was written is part of the record of the
      // patient: a document that was exported and forgotten is a
      // document nobody can find again. A record store that cannot be
      // reached must not turn a written report into a failure.
      if (patientContext.patient_id) {
        try {
          await records.recordReport({
            patient_id: patientContext.patient_id,
            kind: format,
            path: filePath,
          })
        } catch {
          // the file is written; the record is the second step
        }
      }
    }
  }

  // the sidecar reports its torch device; anything beyond cpu is acceleration
  const deviceStr = gpuInfo?.device ?? (gpuInfo?.cuda_available ? 'cuda' : 'cpu')
  const gpuOn = deviceStr !== 'cpu'
  // The accelerator button offers something the machine may not have: a
  // workstation with no GPU can only run on the CPU, and the button says
  // so instead of accepting a click that changes nothing.
  const acceleratorKnown = gpuInfo !== null
  const acceleratorAvailable = !!(gpuInfo?.cuda_available || gpuInfo?.rocm_available)
  const gpuDisabled = deviceBusy || (acceleratorKnown && !acceleratorAvailable)

  // Welcome screen — shown on first launch before any patient is selected
  if (!patientSelected) {
    return (
      <div className="h-screen flex bg-[var(--bg)] text-[var(--text)] overflow-hidden">
        <main className="flex-1 flex flex-col items-center justify-center p-8">
          <div className="max-w-md w-full text-center animate-fade-in">
            <img
              src="/logo-light.png"
              alt="Stethos"
              className="w-20 h-20 mx-auto mb-5 opacity-95"
              draggable={false}
            />
            <h1 className="text-3xl font-semibold text-white mb-2">Welcome to Stethos</h1>
            <p className="text-[var(--text-muted)] mb-8">
              A respiratory diagnostics workstation. Every model runs on this machine — nothing
              leaves it. Start by creating or selecting a patient.
            </p>

            {/* Existing patients */}
            {Object.keys(patientRegistry).length > 0 && (
              <div className="mb-6 space-y-3">
                <p className="text-sm text-[var(--text-faint)] text-left font-medium">Existing Patients</p>
                {Object.entries(patientRegistry).map(([id, p]) => (
                  <button
                    key={id}
                    onClick={() => { setPatientContext(p); setPatientSelected(true); }}
                    className="w-full text-left p-4 rounded-[4px] border border-[var(--border)] bg-[var(--chrome)] hover:bg-[var(--chrome-2)] hover:border-[var(--accent)] transition-all"
                  >
                    <div className="font-mono text-lg">{id}</div>
                    <div className="text-sm text-[var(--text-faint)] mt-1">
                      {p.age && `${p.age}yr · `}{p.sex && `${p.sex} · `}
                      {p.bmi && `bmi ${p.bmi}`}
                    </div>
                  </button>
                ))}
              </div>
            )}

            {/* Create new patient */}
            <div className="border-t border-[var(--border-soft)] pt-6">
              <p className="text-sm text-[var(--text-faint)] text-left font-medium mb-3">Create New Patient</p>
              <NewPatientForm
                registry={patientRegistry}
                onCreate={(id, ctx) => {
                  setPatientRegistry(prev => ({ ...prev, [id]: ctx }))
                  setPatientContext(ctx)
                  setPatientSelected(true)
                }}
              />
            </div>

            <p className="mt-8 text-xs text-[var(--text-faint)]">
              research tool — not a medical device. all inference runs locally.
            </p>
          </div>
        </main>
      </div>
    )
  }

  return (
    <div className="h-screen flex bg-[var(--bg)] text-[var(--text)] overflow-hidden">
      {/* Keyboard users can jump straight into the workspace without
          walking through every rail item. */}
      <a
        href="#workspace"
        className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:top-2 focus:left-2 focus:px-3 focus:py-2 focus:rounded-[3px] focus:bg-[var(--accent)] focus:text-white focus:text-[12px]"
      >
        Skip to the workspace
      </a>
      {/* Workbench rail */}
      <aside className={`${sidebarOpen ? 'w-64' : 'w-11'} flex-shrink-0 bg-[var(--chrome)] flex flex-col transition-all duration-150`} style={{ borderRight: '1px solid var(--border)' }}>
        <div className="h-10 flex items-center justify-between px-2.5 pr-1" style={{ borderBottom: '1px solid var(--border-soft)' }}>
          {sidebarOpen ? (
            <div className="flex items-center gap-2 min-w-0 overflow-hidden">
              <img src="/logo-light.png" alt="" className="w-5 h-5 flex-shrink-0" draggable={false} />
              <div className="min-w-0">
                <div className="text-[13px] font-semibold leading-tight">Stethos</div>
                <div className="text-[10.5px] text-[var(--text-faint)] leading-tight truncate">Respiratory diagnostics</div>
              </div>
            </div>
          ) : (
            <img src="/logo-light.png" alt="Stethos" className="w-6 h-6 mx-auto" draggable={false} />
          )}
          <button
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="p-1 rounded-[3px] hover:bg-[var(--chrome-2)] text-[var(--text-faint)] hover:text-[var(--text)] transition-colors flex-shrink-0"
            aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'}
          >
            {sidebarOpen
              ? <PanelLeftClose className="w-3.5 h-3.5" />
              : <PanelLeftOpen className="w-3.5 h-3.5" />}
          </button>
        </div>

        <nav className="flex-1 px-1.5 py-2 space-y-0.5 overflow-y-auto">
          {sidebarOpen && <p className="px-2 pt-1 pb-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Modalities</p>}
          {MODALITIES.filter(mod => researchOn || !isResearchOnly(mod.id)).map(mod => (
            <RailItem
              key={mod.id}
              icon={<mod.icon className="w-3.5 h-3.5" />}
              label={mod.label}
              hint={mod.hint}
              active={view === mod.id}
              expanded={sidebarOpen}
              onClick={() => setView(mod.id as View)}
            />
          ))}

          {sidebarOpen && <p className="px-2 pt-3 pb-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Imaging</p>}
          {IMAGING_VIEWS.map(item => (
            <RailItem
              key={item.id}
              icon={<item.icon className="w-3.5 h-3.5" />}
              label={item.label}
              hint={item.hint}
              active={view === item.id}
              expanded={sidebarOpen}
              onClick={() => setView(item.id as View)}
            />
          ))}

          {sidebarOpen && <p className="px-2 pt-3 pb-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Clinical</p>}
          {CLINICAL_MODALITIES.map(mod => (
            <RailItem
              key={mod.id}
              icon={<mod.icon className="w-3.5 h-3.5" />}
              label={mod.label}
              hint={mod.hint}
              active={view === mod.id}
              expanded={sidebarOpen}
              onClick={() => setView(mod.id as View)}
            />
          ))}

          {sidebarOpen && <p className="px-2 pt-3 pb-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">Analysis</p>}
          {OTHER_VIEWS.filter(v => researchOn || !isResearchOnly(v.id)).map(v => (
            <RailItem
              key={v.id}
              icon={<v.icon className="w-3.5 h-3.5" />}
              label={v.label}
              active={view === v.id}
              expanded={sidebarOpen}
              onClick={() => setView(v.id)}
            />
          ))}
        </nav>

        {sidebarOpen && (
          <div className="p-3" style={{ borderTop: '1px solid var(--border-soft)' }}>
            <PatientContextPanel
              context={patientContext}
              onChange={setPatientContext}
              compact={!sidebarOpen}
              registry={patientRegistry}
              currentPatientId={patientContext.patient_id}
              onSwitchPatient={(id) => {
                const p = patientRegistry[id]
                if (p) setPatientContext(p)
              }}
              onCreatePatient={(id, ctx) => {
                setPatientRegistry(prev => ({ ...prev, [id]: ctx }))
                setPatientContext(ctx)
              }}
            />
          </div>
        )}
      </aside>

      {/* Workspace */}
      <main id="workspace" className="flex-1 flex flex-col overflow-hidden" tabIndex={-1}>
        <header className="h-10 px-3 flex items-center justify-between flex-shrink-0" style={{ borderBottom: '1px solid var(--border)', background: 'var(--chrome)' }}>
          <div className="flex items-center gap-3">
            {/* The view title is the top heading of the workbench; the
                panels below it are h2. */}
            <h1 className="text-[12px] font-medium text-[var(--text)]">{VIEW_TITLES[view]}</h1>
            {isProcessing && (
              <span className="text-[10.5px] text-[var(--text-faint)] font-mono" role="status">working…</span>
            )}
          </div>
          <div className="flex items-center gap-2.5">
            {/* Switch Patient Button — go back to welcome screen to select/create patients */}
            <button
              onClick={() => { setPatientSelected(false); setPatientContext({ patient_id: '', age: undefined, sex: '' }); }}
              className="px-2 py-1 text-[10.5px] font-mono bg-[var(--inset)] border border-[var(--border)] rounded-[3px] text-[var(--text-faint)] hover:text-[var(--text)] hover:border-[var(--accent)] transition-colors"
              title="Switch patient"
            >
              <Users className="w-3.5 h-3.5 mr-1.5" strokeWidth={1.8} aria-hidden="true" />
              Switch Patient
            </button>
            {gpuOn && (
              <span className="text-[10px] font-mono text-[var(--text-faint)] hidden md:inline">
                {gpuInfo?.gpu_name}
              </span>
            )}
            <div
              className="seg"
              role="group"
              aria-label="Inference device"
              title={gpuOn
                ? `Running on ${gpuInfo?.device}`
                : acceleratorAvailable
                  ? 'Running on CPU — click gpu to use the accelerator'
                  : 'No accelerator found on this machine — the CPU runs every model'}
            >
              <button
                type="button"
                className={`seg-item ${!gpuOn ? 'is-active' : ''}`}
                disabled={deviceBusy}
                aria-pressed={!gpuOn}
                onClick={() => switchDevice('cpu')}
              >cpu</button>
              <button
                type="button"
                className={`seg-item ${gpuOn ? 'is-active' : ''}`}
                disabled={gpuDisabled}
                aria-pressed={gpuOn}
                onClick={() => switchDevice('gpu')}
              >gpu</button>
            </div>
            <OperatorLock />
            <button
              type="button"
              onClick={toggleResearch}
              aria-pressed={researchOn}
              className={`px-2 py-1 text-[10.5px] border rounded-[3px] transition-colors ${
                researchOn
                  ? 'bg-[var(--warn-bg,rgba(245,158,11,0.14))] border-[var(--warn)] text-[var(--warn)]'
                  : 'bg-[var(--inset)] border-[var(--border)] text-[var(--text-faint)] hover:text-[var(--text)]'
              }`}
              title={
                researchOn
                  ? 'Research features are visible: the chest X-ray and fusion panels are experimental and are not medical devices'
                  : 'Turn on the experimental panels: the chest X-ray classifier and the fusion head'
              }
            >
              research
            </button>
          </div>
        </header>

        {researchOn && (
          <div
            className="px-3 py-1.5 text-[11px] flex items-start gap-2 flex-shrink-0"
            style={{ background: 'rgba(245,158,11,0.10)', color: 'var(--warn)', borderBottom: '1px solid var(--border)' }}
            role="status"
          >
            <span>
              Research features are on. The chest X-ray classifier was trained on
              synthetic images and the fusion head was never trained: neither is a
              medical device, neither is clinically validated, and neither may be
              used for a decision about a patient.
            </span>
          </div>
        )}

        <div className="flex-1 overflow-auto p-4">
          {view === 'dashboard' && (
            <SessionView
              modalityResults={modalityResults}
              fusionResult={fusionResult}
              patientContext={patientContext}
              modelsLoaded={modelsLoaded}
              gpuInfo={gpuInfo}
              onQuickUpload={handleFileSelect}
              onOpenView={setView}
            />
          )}

          {view === 'breath' && (
            <div className="flex-1 flex flex-col">
              <ModalityPanel
                modality="breath"
                research={researchOn}
                evidence={panelEvidence.breath}
                icon={Mic2}
                title="Breath Sound Analysis"
                description={modalityCondition('breath')}
                result={modalityResults.breath}
                patientContext={patientContext}
                onRun={handleFileSelect}
                onRunData={handleDataSelect}
                isProcessing={isProcessing}
              />
              <div className="border-t border-[var(--border-soft)] p-4">
                <StreamingInference
                  modality="breath"
                  onResult={(result) => {
                    // Could auto-trigger inference on streaming results
                    console.log('Streaming result:', result)
                  }}
                  autoStart={false}
                />
              </div>
            </div>
          )}

          {view === 'cxr' && (
            <ModalityPanel
              modality="cxr"
                research={researchOn}
                evidence={panelEvidence.cxr}
              icon={Image}
              title="Chest X-Ray Analysis"
              description={modalityCondition('cxr')}
              result={modalityResults.cxr}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'cxr_viewer' && (
            <RadiographViewer
              patientLabel={
                patientContext.patient_id
                  ? `${patientContext.patient_id}${
                      patientContext.age ? `, ${patientContext.age}y` : ''
                    }${patientContext.sex ? `, ${patientContext.sex}` : ''}`
                  : undefined
              }
            />
          )}

          {view === 'spirometry' && (
            <ModalityPanel
              modality="spirometry"
                research={researchOn}
                evidence={panelEvidence.spirometry}
              icon={Activity}
              title="Spirometry Analysis"
              description={modalityCondition('spirometry')}
              result={modalityResults.spirometry}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'ct_emphysema' && (
            <ModalityPanel
              modality="ct_emphysema"
                research={researchOn}
                evidence={panelEvidence.ct_emphysema}
              icon={Scan}
              title="CT Emphysema Analysis"
              description={modalityCondition('ct_emphysema')}
              result={modalityResults.ct_emphysema}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'ct_quant' && (
            <ModalityPanel
              modality="ct_quant"
                research={researchOn}
                evidence={panelEvidence.ct_quant}
              icon={Boxes}
              title="CT Quantitative Analysis"
              description={modalityCondition('ct_quant')}
              result={modalityResults.ct_quant}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'sleep_staging' && (
            <ModalityPanel
              modality="sleep_staging"
                research={researchOn}
                evidence={panelEvidence.sleep_staging}
              icon={Moon}
              title="Sleep Staging"
              description={modalityCondition('sleep_staging')}
              result={modalityResults.sleep_staging}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'adherence' && (
            <ModalityPanel
              modality="adherence"
                research={researchOn}
                evidence={panelEvidence.adherence}
              icon={Pill}
              title="Inhaler Adherence & Technique"
              description={modalityCondition('adherence')}
              result={modalityResults.adherence}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'prognostication' && (
            <ModalityPanel
              modality="prognostication"
                research={researchOn}
                evidence={panelEvidence.prognostication}
              icon={TrendingUp}
              title="Survival Risk Stratification"
              description={modalityCondition('prognostication')}
              result={modalityResults.prognostication}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'classical_cv' && (
            <ModalityPanel
              modality="classical_cv"
                research={researchOn}
                evidence={panelEvidence.classical_cv}
              icon={Ruler}
              title="CT Measurements"
              description={modalityCondition('classical_cv')}
              result={modalityResults.classical_cv}
              patientContext={patientContext}
              onRun={handleFileSelect}
              onRunData={handleDataSelect}
              isProcessing={isProcessing}
            />
          )}

          {view === 'fusion' && (
            <FusionPanel
              results={modalityResults}
              fusionResult={fusionResult}
              patientContext={patientContext}
              onRunFusion={runFusion}
              isProcessing={isProcessing}
            />
          )}

          {view === 'history' && (
            <HistoryPanel patientId={patientContext.patient_id} />
          )}

          {view === 'timeline' && (
            <TimelinePanel patientId={patientContext.patient_id} />
          )}

          {view === 'scores' && (
            <ClinicalScoresPanel patientId={patientContext.patient_id} />
          )}

          {view === 'report' && (
            <ReportPanel
              patientContext={patientContext}
              modalityResults={modalityResults}
              fusionResult={fusionResult}
              onExport={exportReport}
            />
          )}

          {view === 'models' && <ModelManager />}
        </div>

        <StatusBar gpuInfo={gpuInfo} modelsLoaded={modelsLoaded} note={backendNote} />
      </main>
    </div>
  )
}

function RailItem({ icon, label, hint, active, expanded, onClick }: {
  icon: React.ReactNode
  label: string
  hint?: string
  active: boolean
  expanded: boolean
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      title={expanded ? undefined : label}
      // The rail is the primary navigation: the active item carries
      // aria-current so a screen reader can say where the user is.
      aria-label={label}
      aria-current={active ? 'page' : undefined}
      className={`w-full flex items-center gap-2.5 px-2 py-[5px] rounded-[3px] text-[12px] transition-colors duration-100 text-left ${
        active
          ? 'bg-[var(--chrome-2)] text-white'
          : 'text-[var(--text-muted)] hover:bg-[var(--chrome-2)] hover:text-[var(--text)]'
      }`}
      style={active ? { boxShadow: 'inset 2px 0 0 var(--accent)' } : undefined}
    >
      <span
        className={`flex-shrink-0 ${active ? 'text-[var(--text)]' : 'text-[var(--text-faint)]'}`}
        aria-hidden="true"
      >
        {icon}
      </span>
      {expanded && (
        <>
          <span className="truncate flex-1">{label}</span>
          {hint && <span className="text-[9.5px] font-mono text-[var(--text-faint)]">{hint}</span>}
        </>
      )}
    </button>
  )
}

function SessionView({
  modalityResults,
  fusionResult,
  patientContext,
  modelsLoaded,
  gpuInfo,
  onQuickUpload,
  onOpenView,
}: {
  modalityResults: Record<string, ModalityResult>
  fusionResult: FusionResult | null
  patientContext: PatientContext
  modelsLoaded: Record<string, boolean>
  gpuInfo: { device?: string; cuda_available?: boolean } | null
  onQuickUpload: (mod: string) => void
  onOpenView: (v: View) => void
}) {
  // The fusion graph reads the breath sounds, the chest X-ray and the
  // spirometry. The counter is about **those** three - a CT scan or a
  // night of sleep is not an input of the head, so counting them here
  // would tell the reader that the fusion view is ready when it is not.
  const completedCount = fusionInputModalities(modalityResults).length
  const hasFusion = fusionResult?.success
  const loadedCount = Object.values(modelsLoaded).filter(Boolean).length

  return (
    <div className="max-w-4xl mx-auto space-y-3 animate-fade-in">
      <div className="panel">
        <div className="panel-header" style={{ background: 'var(--panel)' }}>
          <span className="text-[12px] text-[var(--text)]">
            {patientContext.patient_id || <span className="text-[var(--text-faint)]">no patient id set</span>}
            {patientContext.age && <span className="text-[var(--text-faint)]"> · {patientContext.age} yr</span>}
            {patientContext.sex && <span className="text-[var(--text-faint)]"> · {patientContext.sex}</span>}
          </span>
          <div className="flex items-center gap-2 font-mono text-[10.5px] text-[var(--text-faint)]">
            <span>models {loadedCount}/{Object.keys(modelsLoaded).length}</span>
            <span>·</span>
            <span>{gpuInfo?.device ?? (gpuInfo?.cuda_available ? 'cuda' : 'cpu')}</span>
          </div>
        </div>

        {/* modality rows — the workbench table */}
        <div>
          {MODALITIES.map((mod, i) => {
            const r = modalityResults[mod.id]
            return (
              <div
                key={mod.id}
                className="table-row-hover flex items-center gap-3 px-3.5 py-2.5"
                style={i > 0 ? { borderTop: '1px solid var(--border-soft)' } : undefined}
              >
                <mod.icon className="w-4 h-4 text-[var(--text-faint)] flex-shrink-0" aria-hidden="true" />
                <div className="w-36 flex-shrink-0">
                  <p className="text-[12px]">{mod.label}</p>
                  {/* The second line carries the file types until there
                      is an answer, and the condition of the answer
                      afterwards.  The condition lives in the column that
                      is never truncated, so a caveat cannot be cut off
                      the end of a long line. */}
                  <p
                    className="text-[9.5px] font-mono text-[var(--text-faint)] truncate"
                    title={r?.success ? modalityCondition(mod.id) : undefined}
                  >
                    {r?.success ? modalityMarker(mod.id) : mod.hint}
                  </p>
                </div>
                <div className="flex-1 min-w-0 text-[11px] text-[var(--text-muted)] truncate">
                  {r?.error ? (
                    <span className="text-[var(--bad)]">{r.error}</span>
                  ) : r?.success ? (
                    <ModalityPreview modality={mod.id} result={r} />
                  ) : isRowPending(mod.id) ? null : (
                    <span className="text-[var(--text-faint)]">—</span>
                  )}
                </div>
                {r?.success && r?.inference_time_ms && (
                  <span className="font-mono text-[10px] text-[var(--text-faint)]">{r.inference_time_ms.toFixed(0)} ms</span>
                )}
                {r?.success && <span className="badge badge-success flex-shrink-0">done</span>}
                <button
                  onClick={() => onQuickUpload(mod.id)}
                  className="btn-secondary flex-shrink-0"
                  // Nine identical "analyze" buttons are useless to a
                  // screen reader: the name has to say which modality.
                  aria-label={`${r?.success ? 'Re-run' : 'Analyse'} ${mod.label}`}
                >
                  {r?.success ? 're-run' : 'analyze'}
                </button>
              </div>
            )
          })}
        </div>

        {/* clinical workstations — the five in-house models that are not
            variants of the three original modalities */}
        <div style={{ borderTop: '1px solid var(--border-soft)' }}>
          <p className="px-3.5 pt-3 pb-1 text-[9.5px] uppercase tracking-widest text-[var(--text-faint)]">
            clinical workstations
          </p>
          {CLINICAL_MODALITIES.map((mod, i) => {
            const r = modalityResults[mod.id]
            return (
              <div
                key={mod.id}
                className="table-row-hover flex items-center gap-3 px-3.5 py-2.5"
                style={i > 0 ? { borderTop: '1px solid var(--border-soft)' } : undefined}
              >
                <mod.icon className="w-4 h-4 text-[var(--text-faint)] flex-shrink-0" aria-hidden="true" />
                <div className="w-36 flex-shrink-0">
                  <p className="text-[12px]">{mod.label}</p>
                  {/* The condition of the answer, in the column that is
                      never truncated. */}
                  <p
                    className="text-[9.5px] font-mono text-[var(--text-faint)] truncate"
                    title={r?.success ? modalityCondition(mod.id) : undefined}
                  >
                    {r?.success ? modalityMarker(mod.id) : mod.hint}
                  </p>
                </div>
                <div className="flex-1 min-w-0 text-[11px] text-[var(--text-muted)] truncate">
                  {r?.error ? (
                    <span className="text-[var(--bad)]">{r.error}</span>
                  ) : r?.success ? (
                    <ModalityPreview modality={mod.id} result={r} />
                  ) : (
                    <span className="text-[var(--text-faint)]">—</span>
                  )}
                </div>
                {r?.success && r?.inference_time_ms && (
                  <span className="font-mono text-[10px] text-[var(--text-faint)]">{r.inference_time_ms.toFixed(0)} ms</span>
                )}
                {r?.success && <span className="badge badge-success flex-shrink-0">done</span>}
                <button
                  onClick={() => onOpenView(mod.id as View)}
                  className="btn-secondary flex-shrink-0"
                  aria-label={`${r?.success ? 'Open' : 'Analyse'} ${mod.label}`}
                >
                  {r?.success ? 'open' : 'analyze'}
                </button>
              </div>
            )
          })}
        </div>

        {/* fusion row */}
        <div className="flex items-center gap-3 px-3.5 py-2.5" style={{ borderTop: '1px solid var(--border-soft)' }}>
          <Layers className="w-4 h-4 text-[var(--text-faint)] flex-shrink-0" aria-hidden="true" />
          <div className="w-36 flex-shrink-0">
            <p className="text-[12px]">Fusion</p>
            <p className="text-[9.5px] font-mono text-[var(--text-faint)]">≥2 modalities</p>
          </div>
          <div className="flex-1 min-w-0 text-[11px] text-[var(--text-muted)]">
            {hasFusion ? (
              fusionAvailable(fusionResult) ? (
                <span>
                  {fusionResult.fused_results?.risk_level
                    ? `${fusionResult.fused_results.risk_level} risk`
                    : 'risk level not reported'}{' '}
                  ·{' '}
                  {Object.entries(fusionResult.modality_contributions || {})
                    .map(([m, v]) => `${m.replace('_', ' ')} ${Math.round(v * 100)}%`)
                    .join(' · ')}
                </span>
              ) : (
                <span className="text-[var(--text-faint)]">
                  no finding · the fusion head was never trained
                </span>
              )
            ) : (
              <span className="text-[var(--text-faint)]">
                {completedCount >= 2 ? 'ready — open the fusion view' : `${completedCount}/2 modalities to enable`}
              </span>
            )}
          </div>
          {hasFusion && (
            <span className={`badge flex-shrink-0 ${fusionAvailable(fusionResult) ? 'badge-info' : 'badge-neutral'}`}>
              {fusionAvailable(fusionResult) ? 'fused' : 'no finding'}
            </span>
          )}
          <button
            onClick={() => onOpenView('fusion')}
            className="btn-ghost flex-shrink-0"
            aria-label="Open the multimodal fusion view"
          >
            open
          </button>
        </div>
      </div>

      {hasFusion && fusionResult.explanation && (
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              {fusionAvailable(fusionResult) ? 'Fusion Assessment' : 'Fusion Assessment — no finding'}
            </span>
            {fusionAvailable(fusionResult) ? (
              <span className={`badge ${
                !fusionResult.fused_results?.risk_level ? 'badge-neutral'
                : ['Very High', 'High'].includes(fusionResult.fused_results.risk_level) ? 'badge-danger'
                : fusionResult.fused_results.risk_level === 'Moderate' ? 'badge-warning'
                : 'badge-success'
              }`}>
                {fusionResult.fused_results?.risk_level
                  ? `${fusionResult.fused_results.risk_level} risk`
                  : 'risk level not reported'}
              </span>
            ) : (
              <span className="badge badge-neutral">not available</span>
            )}
          </div>
          <div className="p-3.5">
            <p className="text-[12px] text-[var(--text-muted)] leading-relaxed">{fusionResult.explanation}</p>
          </div>
        </div>
      )}

      <p className="text-[10.5px] text-[var(--text-faint)] px-1">
        research tool — not a medical device. all inference runs locally.
      </p>
    </div>
  )
}

function isRowPending(_modality: string): boolean {
  return false
}

function ModalityPreview({ modality, result }: { modality: string; result: ModalityResult }) {
  const r = result.results
  if (!r) return null

  switch (modality) {
    case 'breath':
      return (
        <span className="font-mono">
          <span>{r.prediction ?? 'not predicted'}</span>
          {r.probabilities?.[r.prediction] != null && (
            <span className="text-[var(--text-faint)]"> {Math.round(r.probabilities[r.prediction] * 100)}%</span>
          )}
        </span>
      )
    case 'cxr':
      return (
        <span>
          {/* A list of findings that was not computed is not an empty
              list: "no positive findings" says the film is normal. */}
          {Array.isArray(r.positive_findings)
            ? r.positive_findings.length
              ? `${r.positive_findings.length} finding${r.positive_findings.length > 1 ? 's' : ''}: ${r.positive_findings.join(', ')}`
              : 'no positive findings'
            : 'findings not measured'}
          {r.measurements?.cardiothoracic_ratio != null && (
            <span className="font-mono text-[var(--text-faint)]"> · ctr {r.measurements.cardiothoracic_ratio.toFixed(2)}</span>
          )}
        </span>
      )
    case 'spirometry':
      return (
        <span>
          {r.pattern ?? 'pattern not predicted'}
          {r.gold_stage && <span className="font-mono text-[var(--text-faint)]"> · {r.gold_stage}</span>}
          {/* The ratio is the measured one.  When the record holds no
              ratio the row says nothing about it: an em dash next to a
              label reads like a measurement of zero. */}
          {r.fev1_fvc_ratio != null && (
            <span className="font-mono text-[var(--text-faint)]">
              {' · fev1/fvc measured '}
              {spirometryValue('FEV1_FVC', r.fev1_fvc_ratio)}
            </span>
          )}
        </span>
      )
    case 'ct_emphysema':
      return (
        <span>
          {r.pattern ?? 'not measured'}
          {r.severity_label && <span className="font-mono text-[var(--text-faint)]"> · {r.severity_label}</span>}
        </span>
      )
    case 'ct_quant':
      return (
        <span>
          {/* The lung volume is absent when the scan cuts the lung: the
              row says that instead of printing a bare unit. */}
          <span className="font-mono">
            {r.lung_volume_ml != null ? `${r.lung_volume_ml.toFixed(0)} ml` : 'partial scan'}
          </span>
          <span className="font-mono text-[var(--text-faint)]"> · lav {r.lav_percent != null ? `${r.lav_percent.toFixed(1)}%` : 'not measured'}</span>
          <span className="font-mono text-[var(--text-faint)]"> · gg {r.gg_percent != null ? `${r.gg_percent.toFixed(1)}%` : 'not measured'}</span>
        </span>
      )
    case 'sleep_staging':
      return (
        <span>
          {r.stage
            ? `${r.stage_label ?? r.stage}`
            : r.summary?.sleep_efficiency_percent != null
              ? `efficiency ${r.summary.sleep_efficiency_percent.toFixed(1)}%`
              : 'no stage summary'}
          {r.summary?.total_sleep_time_minutes != null && (
            <span className="font-mono text-[var(--text-faint)]"> · {r.summary.total_sleep_time_minutes.toFixed(0)} min asleep</span>
          )}
        </span>
      )
    case 'adherence':
      return (
        <span>
          {/* The session in the compact form: what the recording carried,
              not what the patient did. */}
          {adherenceSummary(r)}
          {r.mean_peak_flow_lpm != null && (
            <span className="font-mono text-[var(--text-faint)]"> · {r.mean_peak_flow_lpm.toFixed(0)} L/min</span>
          )}
        </span>
      )
    case 'prognostication':
      // The model could not answer: the line says so instead of printing
      // a band that was never computed.
      if (!prognosticationAvailable(r)) {
        return (
          <span>
            <span className="font-mono text-[var(--text-faint)]">not available</span>
            <span className="font-mono text-[var(--text-faint)]"> · no risk reported</span>
          </span>
        )
      }
      return (
        <span>
          <span className="font-mono">
            {r.risk_band ? `${r.risk_band} risk` : 'risk band not reported'}
          </span>
          {typeof r.risk_percentile === 'number' ? (
            <span className="font-mono text-[var(--text-faint)]">
              {' '}· {prognosticationPercentileLabel(r)}
            </span>
          ) : typeof r.risk_score === 'number' ? (
            <span className="font-mono text-[var(--text-faint)]"> · score {r.risk_score.toFixed(3)}</span>
          ) : null}
          {r.survival_probability?.['1_year'] != null && (
            <span className="font-mono text-[var(--text-faint)]">
              {' '}· 1 y {Math.round(r.survival_probability['1_year'] * 100)}%
            </span>
          )}
        </span>
      )
    case 'classical_cv':
      return (
        <span>
          <span className="font-mono">{r.analysis ?? 'analysis not reported'}</span>
          {r.analysis === 'nodule' && r.nodule_count != null && (
            <span className="font-mono text-[var(--text-faint)]">
              {' '}· {r.nodule_count} nodule{r.nodule_count === 1 ? '' : 's'}
            </span>
          )}
          {r.analysis === 'airway' && r.pi10 != null && (
            <span className="font-mono text-[var(--text-faint)]"> · pi10 {r.pi10.toFixed(2)}</span>
          )}
          {r.analysis === 'embolism' && r.rv_lv_ratio != null && (
            <span className="font-mono text-[var(--text-faint)]"> · rv/lv {r.rv_lv_ratio.toFixed(2)}</span>
          )}
        </span>
      )
    default:
      return null
  }
}

export { isRowPending, ModalityPreview }

function NewPatientForm({ registry, onCreate }: { registry: Record<string, PatientContext>; onCreate: (id: string, ctx: PatientContext) => void }) {
  const [id, setId] = useState('')
  const [age, setAge] = useState('')
  const [sex, setSex] = useState('')
  const [height, setHeight] = useState('')
  const [weight, setWeight] = useState('')
  const [error, setError] = useState('')

  const nextId = `PAT-${String(Object.keys(registry).length + 1).padStart(3, '0')}`

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    if (!id.trim()) { setError('Patient ID is required'); return }
    if (registry[id.trim()]) { setError('Patient ID already exists'); return }

    const ageNum = parseInt(age) || undefined
    const heightNum = parseInt(height) || undefined
    const weightNum = parseInt(weight) || undefined
    const bmi = heightNum && weightNum ? parseFloat((weightNum / ((heightNum / 100) ** 2)).toFixed(1)) : undefined

    onCreate(id.trim(), {
      patient_id: id.trim(),
      age: ageNum,
      sex: sex.toUpperCase(),
      height_cm: heightNum,
      weight_kg: weightNum,
      bmi,
    })
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-3 text-left">
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label htmlFor="np-id" className="sr-only">Patient ID</label>
          <input
            id="np-id"
            type="text"
            value={id}
            onChange={e => setId(e.target.value)}
            placeholder={nextId}
            className="input text-sm"
          />
        </div>
        <div>
          <label htmlFor="np-age" className="sr-only">Age in years</label>
          <input
            id="np-age"
            type="number"
            value={age}
            onChange={e => setAge(e.target.value)}
            placeholder="Age"
            className="input text-sm"
          />
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label htmlFor="np-sex" className="sr-only">Sex</label>
          <select id="np-sex" value={sex} onChange={e => setSex(e.target.value)} className="input text-sm">
            <option value="">Sex</option>
            <option value="M">Male</option>
            <option value="F">Female</option>
            <option value="O">Other</option>
          </select>
        </div>
        <div>
          <label htmlFor="np-height" className="sr-only">Height in centimetres</label>
          <input
            id="np-height"
            type="number"
            value={height}
            onChange={e => setHeight(e.target.value)}
            placeholder="Height (cm)"
            className="input text-sm"
          />
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label htmlFor="np-weight" className="sr-only">Weight in kilograms</label>
          <input
            id="np-weight"
            type="number"
            value={weight}
            onChange={e => setWeight(e.target.value)}
            placeholder="Weight (kg)"
            className="input text-sm"
          />
        </div>
        <div></div>
      </div>
      {error && (
        <p className="text-xs text-red-400" role="alert">{error}</p>
      )}
      <button type="submit" className="btn-primary w-full py-2 mt-2">
        Create Patient
      </button>
    </form>
  )
}
