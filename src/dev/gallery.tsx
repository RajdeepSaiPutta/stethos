// A development-only gallery of the clinical result panels.
//
// It renders every clinical workstation with a fixture result, so the
// layout, the empty states and - the reason it exists - the accessibility
// tree of each panel can be checked without a sidecar, a GPU or a patient.
//
// It is NOT part of the production bundle: `vite build` only takes
// index.html, and nothing in `src/main.tsx` imports this file.
//
//     npm run dev      # then open http://localhost:1420/dev/gallery.html
//
// The fixtures check the layout; they cannot check that a **real** answer
// of the sidecar renders. `?path=/path/to/night.edf` sends the file to
// the local sidecar and renders what it answers with the same panel - the
// model, the checkpoint and the file are real, and only the fixture is
// left out. `?real=fusion&breath=...&cxr=...&spirometry=...` does the same
// for the fusion head: the three modalities are run on the files on disk
// and the answer of the fusion endpoint is rendered by the real panel.

import React from 'react'
import { createRoot } from 'react-dom/client'
import '../index.css'
import { ClinicalResult } from '../components/ClinicalResults'
import { FusionPanel } from '../components/FusionPanel'
import { ModalityPanel } from '../components/ModalityPanel'
import { StudyDetail } from '../components/HistoryPanel'
import { ReportPanel } from '../components/ReportPanel'
import { ModalityPreview } from '../App'
import type { StudyRecord } from '../lib/studies'
import { modalityCondition, modalityMarker } from '../lib/provenance'
import { sessionHeaders } from '../lib/sidecar'
import { Activity } from 'lucide-react'

/**
 * A night of sleep, as the model would answer it.
 *
 * The hypnogram is drawn from these epochs, so the fixture needs a
 * night that looks like a night: sleep onset, the cycles of the night
 * with the deep sleep early and the REM periods longer towards the
 * morning, and the wake periods in between.
 *
 * The cycle is laid down over the whole night on purpose - a fixture
 * that padded the night with wake would draw a picture of a patient
 * who slept for two hours and then lay awake until morning, and that
 * would say more about the fixture than about the panel.
 */
const NIGHT_EPOCHS = 812
const NIGHT_STAGES: string[] = (() => {
  const stages: string[] = [...Array(14).fill('W')]
  let cycle = 0
  while (stages.length < NIGHT_EPOCHS) {
    // The deep sleep is in the first cycles of the night, and the REM
    // periods grow towards the morning.
    const deep = cycle < 3 ? 2 : cycle < 7 ? 1 : 0
    const rem = cycle < 2 ? 1 : cycle < 5 ? 2 : 3
    stages.push('N1', 'N2')
    for (let n = 0; n < deep; n += 1) stages.push('N3')
    stages.push('N2', 'N1')
    for (let r = 0; r < rem; r += 1) stages.push('REM')
    // A short awakening between the cycles, and a longer one after
    // every fifth cycle.
    if (cycle % 5 === 4) stages.push(...Array(9).fill('W'))
    else stages.push('W')
    cycle += 1
  }
  return stages.slice(0, NIGHT_EPOCHS)
})()

/**
 * The summary of the night, computed from the night itself.
 *
 * The plugin writes the summary from the stages it predicted, so the
 * fixture does the same: a fixture whose summary disagrees with its
 * own hypnogram would teach the wrong thing about what the panel
 * shows.
 */
const NIGHT_SUMMARY = (() => {
  const epochs = NIGHT_STAGES.length
  const names = ['W', 'N1', 'N2', 'N3', 'REM']
  const counts = Object.fromEntries(
    names.map((name) => [name, NIGHT_STAGES.filter((s) => s === name).length]),
  ) as Record<string, number>
  const asleep = epochs - counts.W
  const stagePercent = Object.fromEntries(
    names.map((name) => [name, Number(((100 * counts[name]) / epochs).toFixed(1))]),
  )
  const stageMinutes = Object.fromEntries(
    names.map((name) => [name, Number(((counts[name] * 30) / 60).toFixed(1))]),
  )
  return {
    epochs,
    total_sleep_time_minutes: Number(((asleep * 30) / 60).toFixed(1)),
    sleep_efficiency_percent: Number(((100 * asleep) / epochs).toFixed(1)),
    total_recording_minutes: Number(((epochs * 30) / 60).toFixed(1)),
    stage_percent: stagePercent,
    stage_minutes: stageMinutes,
  }
})()

const FIXTURES: Record<string, any> = {
  ct_emphysema: {
    success: true,
    inference_time_ms: 842,
    results: {
      pattern: 'centrilobular',
      severity: 2.4,
      severity_label: 'moderate',
      confidence: 0.81,
      probabilities: { centrilobular: 0.81, panlobular: 0.11, normal: 0.08 },
      clinical_note:
        'Slice-level pattern on the CT Emphysema Database cohort. Trained in house; external validation pending.',
    },
  },
  ct_quant: {
    success: true,
    inference_time_ms: 93120,
    results: {
      lung_volume_ml: 4210.5,
      lav_percent: 12.3,
      gg_percent: 8.1,
      solid_percent: 5.5,
      mean_hu: -812,
      severity: { emphysema: 'moderate', ground_glass: 'mild' },
      tissue_volumes: {
        normal_parenchyma: { percent_of_lung: 71.2, volume_ml: 2998.9 },
        ground_glass: { percent_of_lung: 8.1, volume_ml: 341.1 },
        emphysema: { percent_of_lung: 12.3, volume_ml: 517.9 },
      },
      clinical_note:
        'Lung volume, LAV % and mean attenuation are computed by HU thresholding inside the predicted lung mask.',
    },
  },
  sleep_staging: {
    success: true,
    inference_time_ms: 1420,
    results: {
      stage: 'N2',
      stage_label: 'N2 sleep',
      confidence: 0.72,
      stages: NIGHT_STAGES,
      ahi: null,
      ahi_reason:
        'not available: the model stages the epochs of the recording, and the respiratory events are not part of the input. The AHI has to come from annotated events.',
      summary: NIGHT_SUMMARY,
      probabilities: { W: 0.03, N1: 0.08, N2: 0.72, N3: 0.06, REM: 0.11 },
      clinical_note: 'AASM staging from the Sleep-EDF Expanded cohort (SC).',
    },
  },
  adherence: {
    success: true,
    inference_time_ms: 512,
    results: {
      // The session in the sentence the sidecar writes, and the rule
      // that produced the count.
      adherence_status:
        'An inhalation was heard after 5 of the 8 actuations, within 5 s of the ' +
        'actuation. The model hears the sounds of the session; it cannot tell whether ' +
        'the drug was inhaled.',
      adherence_status_code: 'inhalation_after_actuation',
      doses_taken_rule:
        'An inhalation is counted after an actuation when the model hears the ' +
        'inhalation within 5 s. The count is what the recording carries, not a ' +
        'proof that the drug was inhaled.',
      doses_detected: 8,
      doses_taken: 5,
      // The absolute flow is only reported for a calibrated recording;
      // this fixture is a calibrated one, so it carries the flow, the
      // band and the score.
      calibrated: true,
      mean_peak_flow_lpm: 42.5,
      technique_score: 62,
      techniques: [
        { band: 'adequate', peak_flow_lpm: 44.1, envelope_peak_relative: 1.0 },
        { band: 'inadequate', peak_flow_lpm: 31.6, envelope_peak_relative: 0.72 },
      ],
      event_counts: { activation: 9, inhalation: 6, exhalation: 5 },
      warnings: [
        'Two activations were not followed by an inhalation — check the device seal.',
      ],
      clinical_note:
        'Automated analysis of an inhaler session recording. The model recognises the ' +
        'sounds of the session - the actuation, the inhalation and the exhalation - and ' +
        'it cannot tell whether the patient inhaled the drug. The peak inspiratory flow ' +
        'estimate depends on the microphone gain and should be calibrated on the ' +
        "patient's own device. Confirm the technique in clinic.",
    },
  },
  /**
   * The same workstation with an **uncalibrated** recording.
   *
   * The absolute flow depends on the gain of the recording device, so the
   * sidecar does not report it here: the panel has to show an em dash and
   * the reason, and the relative strength of each inhalation - which is
   * free of the gain - has to be shown instead.
   */
  adherence_uncalibrated: {
    success: true,
    inference_time_ms: 498,
    results: {
      adherence_status:
        'An inhalation was heard after 5 of the 8 actuations, within 5 s of the ' +
        'actuation. The model hears the sounds of the session; it cannot tell whether ' +
        'the drug was inhaled.',
      adherence_status_code: 'inhalation_after_actuation',
      doses_taken_rule:
        'An inhalation is counted after an actuation when the model hears the ' +
        'inhalation within 5 s. The count is what the recording carries, not a ' +
        'proof that the drug was inhaled.',
      doses_detected: 8,
      doses_taken: 5,
      calibrated: false,
      techniques: [
        { envelope_peak_relative: 1.0 },
        { envelope_peak_relative: 0.72 },
        { envelope_peak_relative: 0.55 },
      ],
      event_counts: { activation: 9, inhalation: 6, exhalation: 5 },
      warnings: [
        'The recording is not calibrated: the peak flow estimate and the technique band are not reported, because they depend on the gain of the recording device.',
      ],
      clinical_note:
        'Automated analysis of an inhaler session recording. The model recognises the ' +
        'sounds of the session - the actuation, the inhalation and the exhalation - and ' +
        'it cannot tell whether the patient inhaled the drug. The peak inspiratory flow ' +
        'estimate depends on the microphone gain and should be calibrated on the ' +
        "patient's own device. Confirm the technique in clinic.",
    },
  },
  prognostication: {
    success: true,
    inference_time_ms: 1340,
    results: {
      available: true,
      risk_score: 1.234,
      risk_percentile: 0.91,
      risk_percentile_of: 422,
      risk_band: 'high',
      survival_probability: { '1_year': 0.41, '2_year': 0.22, '5_year': 0.08 },
      age: 68,
      stage_group: 3,
      gtv_volume_ml: 142.3,
      cox_ph_log_risk: 1.31,
      deep_surv_log_risk: 1.16,
      has_tumour: true,
      clinical_note:
        'Cross-validated concordance index 0.61 ± 0.05 on the TCIA NSCLC-Radiomics cohort. This is a research estimate, not a validated prognostic model.',
    },
  },
  prognostication_unavailable: {
    success: true,
    inference_time_ms: 900,
    results: {
      available: false,
      reason:
        'the model needs the gross tumour volume, which comes from the radiotherapy structure set, and no structure set was attached: five of the seven features of the model are tumour features, and a tumour that was never measured is not a tumour of zero',
      has_tumour: false,
      clinical_note:
        'The survival model cannot answer for this input, so it reports no risk. The reason is above; the individual measurements of the study stand on their own.',
    },
  },
  classical_cv: {
    success: true,
    inference_time_ms: 210,
    results: {
      analysis: 'nodule',
      nodule_count: 2,
      nodules: [
        { diameter_mm: 8.4, mean_hu: 42, volume_ml: 310.2, classification: 'solid', border_contact: 0 },
        { diameter_mm: 4.1, mean_hu: 12, volume_ml: 36.0, classification: 'solid', border_contact: 0.35 },
      ],
      clinical_note: 'Rule-based measurement — Fleischner size criteria applied to connected components.',
    },
  },
}

/**
 * The three modalities the fusion graph reads.
 *
 * They are the inputs of the head - the panel lists them so that the
 * reader can see what the graph was given. The head itself reports no
 * finding, so nothing in these answers is turned into a risk level.
 */
const FUSION_INPUTS = {
  breath: {
    success: true,
    inference_time_ms: 640,
    results: {
      prediction: 'wheeze',
      probabilities: { normal: 0.11, crackle: 0.09, wheeze: 0.68, both: 0.12 },
    },
  },
  cxr: {
    success: true,
    inference_time_ms: 1820,
    results: {
      positive_findings: ['Cardiomegaly'],
      measurements: { cardiothoracic_ratio: 0.54 },
    },
  },
  spirometry: {
    success: true,
    inference_time_ms: 310,
    results: {
      pattern: 'Obstructive',
      gold_stage: 'GOLD 2 (Moderate)',
    },
  },
}

/**
 * The spirometry panel, with a **second measured visit** of a patient.
 *
 * The change over time is the one thing of this workstation that is
 * easy to get wrong: it has to compare two **measured** visits of the
 * **same** patient, it has to follow the ERS/ATS standard of 2022, and
 * it has to leave the verdict to the clinician.  The gallery renders
 * it, so the section can be read and its accessibility tree inspected.
 */
const SPIROMETRY_SECOND_VISIT = {
  success: true,
  inference_time_ms: 310,
  results: {
    pattern: 'Obstructive',
    gold_stage: 'GOLD 2 (Moderate)',
    // The **measured** ratio: the one the spirometer produced.
    fev1_fvc_ratio: 0.58,
    measured_values: { FVC: 2.9, FEV1: 1.7, PEF: 8.5 },
    predicted_values: { FVC: 3.54, FEV1: 2.4 },
    // The change since the last measured visit, with the rule of the
    // ERS/ATS technical standard of 2022.
    change: {
      fev1q_current: 2.8,
      fev1q_previous: 3.4,
      fev1q_change: -0.6,
      change_l: -0.3,
      change_percent: -17.6,
      direction: 'fell',
      citation:
        'Stanojevic S, Kaminsky DA, Miller MR, et al. ERS/ATS technical standard on interpretive strategies for routine lung function tests. Eur Respir J. 2022;60(1):2101499. (Box 3: the FEV1Q index; see also the section "Natural changes in lung function over time".)',
    },
    reference_values: {
      available: true,
      equations: 'GLI-2012',
      age_years: 68,
      sex: 'male',
      height_cm: 172,
      values: {
        FEV1: {
          measured: 1.7,
          predicted: 2.44,
          percent_predicted: 69.7,
          z_score: -2.31,
          lower_limit_of_normal: 1.86,
          upper_limit_of_normal: 3.05,
          unit: 'L',
          below_lower_limit_of_normal: true,
          above_upper_limit_of_normal: false,
        },
      },
    },
  },
}

/**
 * Every modality of a session, as the dashboard would hold them.
 *
 * The clinical fixtures plus the three original modalities, so the row
 * of the modality list and the report of the gallery carry all ten.
 */
const SESSION_RESULTS: Record<string, any> = {
  ...FIXTURES,
  breath: {
    success: true,
    inference_time_ms: 640,
    results: {
      prediction: 'wheeze',
      probabilities: { normal: 0.11, crackle: 0.09, wheeze: 0.68, both: 0.12 },
      interpretation: 'The model classified this recording as wheeze (68 %).',
      clinical_note:
        'The classifier was trained on the SPRSound corpus of paediatric ' +
        'respiratory recordings, with a split by patient. Its performance on ' +
        'adults is unknown, and its finding is not clinically validated: it says which ' +
        'class the network chose, not what is wrong with the patient.',
    },
  },
  cxr: {
    success: true,
    inference_time_ms: 1820,
    results: {
      positive_findings: ['Cardiomegaly'],
      measurements: { cardiothoracic_ratio: 0.54 },
      clinical_note:
        'Both chest X-ray models were trained on synthetic radiographs and have ' +
        'never seen a real patient. The findings and the measurements are what the ' +
        'networks make of the image, not a reading of it: they exercise the ' +
        'workstation and they are not clinical. The radiologist still reads the film.',
    },
  },
  spirometry: SPIROMETRY_SECOND_VISIT,
}

/**
 * The answer of the fusion head of this build.
 *
 * The head was **never trained**: it carries the initial weights of its
 * architecture, so the sidecar runs the graph and reports **no finding**.
 * The panel has to say exactly that - and to print no risk level, no
 * probability and no contribution.
 */
const FUSION_WITHOUT_A_FINDING = {
  success: true,
  available: false,
  reason:
    'The fusion head shipped with Stethos was never trained: it carries the initial weights of its architecture, so its risk level, its probabilities and its per-modality contributions carry no information about the patient. The sidecar runs the graph so that the workstation path stays exercised, but it reports no finding. Use the individual modalities for the assessment.',
  fused_results: {},
  modality_contributions: {},
  confidence: null,
  explanation:
    'No fusion finding: the multimodal head was never trained, so it cannot assess risk. The individual modalities stand on their own - read them rather than this panel.',
}

/**
 * The answer of the **real** sidecar, rendered by the same panel.
 *
 * `?real=sleep&path=/path/to/night.edf` sends the file to the local
 * sidecar and renders what it answers - the model, the checkpoint and
 * the file are real, and only the fixture is left out. It is a
 * development aid: the gallery cannot drop a real path into the app,
 * because the browser preview does not expose one.
 */
function RealResult({ path }: { path: string }) {
  const [result, setResult] = React.useState<any>(null)
  const [error, setError] = React.useState<string | null>(null)

  React.useEffect(() => {
    let cancelled = false
    fetch('http://127.0.0.1:8765/inference', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...sessionHeaders() },
      body: JSON.stringify({ modality: 'sleep_staging', input_path: path }),
    })
      .then((response) => response.json())
      .then((body) => {
        if (cancelled) return
        if (!body.success) setError(body.error || 'the sidecar refused the file')
        else setResult(body)
      })
      .catch((err) => {
        if (!cancelled) setError(String(err))
      })
    return () => {
      cancelled = true
    }
  }, [path])

  if (error) return <p className="text-[12px] text-[var(--bad)]">{error}</p>
  if (!result) return <p className="text-[12px] text-[var(--text-faint)]">running the model…</p>
  return <ClinicalResult modality="sleep_staging" result={result} />
}

/**
 * The **real** fusion answer of the sidecar, rendered by the real panel.
 *
 * `?real=fusion&breath=<path>&cxr=<path>&spirometry=<path>` runs the
 * sidecar over the files on disk, sends the three answers to the fusion
 * endpoint and renders what comes back. Nothing here is a fixture: the
 * models, the checkpoints and the files are real, and so is the answer.
 *
 * It is a development aid: the browser preview cannot drop a real path
 * into the app, because a browser file carries no path.
 */
function RealFusion({
  paths,
}: {
  paths: Record<string, string>
}) {
  const [state, setState] = React.useState<{
    results?: Record<string, any>
    fusion?: any
    error?: string
  }>({})

  React.useEffect(() => {
    let cancelled = false
    const run = async () => {
      try {
        const results: Record<string, any> = {}
        for (const [modality, path] of Object.entries(paths)) {
          const response = await fetch('http://127.0.0.1:8765/inference', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...sessionHeaders() },
            body: JSON.stringify({ modality, input_path: path }),
          })
          const body = await response.json()
          if (!body.success) throw new Error(`${modality}: ${body.error}`)
          results[modality] = body
        }
        const response = await fetch('http://127.0.0.1:8765/fusion', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...sessionHeaders() },
          body: JSON.stringify({
            modalities: results,
            patient_context: null,
            fusion_options: {},
          }),
        })
        const fusion = await response.json()
        if (cancelled) return
        setState({ results, fusion })
      } catch (err) {
        if (!cancelled) setState({ error: String(err) })
      }
    }
    void run()
    return () => {
      cancelled = true
    }
  }, [JSON.stringify(paths)])

  if (state.error) return <p className="text-[12px] text-[var(--bad)]">{state.error}</p>
  if (!state.fusion) return <p className="text-[12px] text-[var(--text-faint)]">running the models…</p>
  return (
    <FusionPanel
      results={state.results ?? {}}
      fusionResult={state.fusion}
      patientContext={null}
      onRunFusion={() => {}}
      isProcessing={false}
    />
  )
}

/**
 * Two studies of the history, as the history keeps them: the chest
 * X-ray with the measurements of the film and the spirometry with the
 * values the spirometer measured.
 */
const HISTORY_STUDIES: StudyRecord[] = [
  {
    id: 'study-cxr-1',
    at: 1767225600000,
    modality: 'cxr',
    patient_id: 'PT-0042',
    file_name: 'portrait_AP.png',
    ok: true,
    summary: '1 finding: cardiomegaly · ctr 0.54',
    probabilities: { normal: 0.31, cardiomegaly: 0.69 },
    detail: {
      measurements: {
        cardiothoracic_ratio: 0.54,
        lung_field_asymmetry: 0.07,
      },
    },
  },
  {
    id: 'study-pft-2',
    at: 1767312000000,
    modality: 'spirometry',
    patient_id: 'PT-0042',
    file_name: 'visit-2.spf',
    ok: true,
    summary: 'Obstructive · GOLD 2 (Moderate) · fev1/fvc 58 %',
    detail: {
      measured_values: { FVC: 2.9, FEV1: 1.7, PEF: 8.5 },
    },
  },
]

function Gallery() {
  const params = new URLSearchParams(window.location.search)
  const realPath = params.get('path')
  const realFusionPaths = ['breath', 'cxr', 'spirometry'].reduce<Record<string, string>>(
    (acc, modality) => {
      const path = params.get(modality)
      if (path) acc[modality] = path
      return acc
    },
    {},
  )
  const showRealFusion = params.get('real') === 'fusion' && Object.keys(realFusionPaths).length >= 2

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)] p-6 space-y-8">
      <header>
        <h1 className="text-xl font-semibold text-white">Clinical result gallery</h1>
        <p className="text-[12px] text-[var(--text-faint)] mt-1">
          Development only. Every clinical workstation with a fixture result — used to check
          the layout, the empty states and the accessibility tree.
        </p>
      </header>

      {showRealFusion && (
        <section className="max-w-3xl">
          <h2 className="text-[13px] font-medium text-white mb-2">
            fusion — the real answer of the sidecar
          </h2>
          <div className="panel p-4">
            <RealFusion paths={realFusionPaths} />
          </div>
        </section>
      )}

      {realPath && (
        <section className="max-w-3xl">
          <h2 className="text-[13px] font-medium text-white mb-2">
            sleep_staging — the real answer of the sidecar
          </h2>
          <div className="panel p-4">
            <RealResult path={realPath} />
          </div>
        </section>
      )}

      {Object.entries(FIXTURES).map(([key, result]) => {
        // The key may carry a variant - "adherence_uncalibrated",
        // "prognostication_unavailable" - and the panel is chosen by the
        // modality itself.
        const modality = key.replace(/_uncalibrated$/, '').replace(/_unavailable$/, '')
        return (
          <section key={key} className="max-w-3xl">
            <h2 className="text-[13px] font-medium text-white mb-2">{key}</h2>
            <div className="panel p-4">
              <ClinicalResult modality={modality} result={result} />
            </div>
          </section>
        )
      })}

      {/* The one-line row of the modality list: the answer, and the
       * condition the answer exists under.  The row is where a number
       * is read for the first time, so the condition has to be on it. */}
      <section className="max-w-3xl">
        <h2 className="text-[13px] font-medium text-white mb-2">
          the row of the modality list — the answer and its condition
        </h2>
        <div className="panel">
          {Object.entries(SESSION_RESULTS).map(([key, result], i) => {
            const modality = key.replace(/_uncalibrated$/, '').replace(/_unavailable$/, '')
            return (
              <div
                key={key}
                className="flex items-center gap-3 px-3.5 py-2.5"
                style={i > 0 ? { borderTop: '1px solid var(--border-soft)' } : undefined}
              >
                <div className="w-36 flex-shrink-0">
                  <p className="text-[12px]">{modality}</p>
                  <p
                    className="text-[9.5px] font-mono text-[var(--text-faint)] truncate"
                    title={modalityCondition(modality)}
                  >
                    {modalityMarker(modality)}
                  </p>
                </div>
                <div className="flex-1 min-w-0 text-[11px] text-[var(--text-muted)] truncate">
                  <ModalityPreview modality={modality} result={result as any} />
                </div>
              </div>
            )
          })}
        </div>
      </section>

      {/* The report: the summary the clinician reads before the note. */}
      <section className="max-w-4xl">
        <h2 className="text-[13px] font-medium text-white mb-2">
          report — the summary of the session
        </h2>
        <ReportPanel
          patientContext={{
            patient_id: 'PT-0042',
            age: 68,
            sex: 'male',
            height_cm: 172,
            weight_kg: 78,
            bmi: 26.4,
          }}
          modalityResults={
            // The report is a summary of a session, and a session holds
            // one result per modality. The gallery keeps variant fixtures
            // ("adherence_uncalibrated") for the panels; they are not
            // modalities of a session and do not belong in its report.
            Object.fromEntries(
              Object.entries(SESSION_RESULTS).filter(
                ([key]) => !/_(uncalibrated|unavailable)$/.test(key),
              ),
            ) as any
          }
          fusionResult={FUSION_WITHOUT_A_FINDING as any}
          onExport={async () => {}}
        />
      </section>

      {/* The spirometry panel, with a **second measured visit** of a
       * patient.  The panel of the spirometry is a `ModalityPanel`, not
       * a `ClinicalResult`, so it is rendered here with the same props
       * the workstation gives it. */}
      <section className="max-w-3xl">
        <h2 className="text-[13px] font-medium text-white mb-2">
          spirometry — the change since the last measured visit
        </h2>
        <div className="panel p-4">
          <ModalityPanel
            modality="spirometry"
            icon={Activity}
            title="Spirometry Analysis"
            description="Flow-volume data → the measured values, the pattern of the model and the GOLD stage (the measured FEV₁ against the reference value of the GLI-2012 equations)."
            result={SPIROMETRY_SECOND_VISIT}
            patientContext={{ age: 68, sex: 'male', height_cm: 172, weight_kg: 78, bmi: 26.4 }}
            onRun={() => {}}
            isProcessing={false}
          />
        </div>
      </section>

      <section className="max-w-3xl">
        <h2 className="text-[13px] font-medium text-white mb-2">
          fusion — the head that reports no finding
        </h2>
        <div className="panel p-4">
          <FusionPanel
            results={FUSION_INPUTS}
            fusionResult={FUSION_WITHOUT_A_FINDING}
            patientContext={null}
            onRunFusion={() => {}}
            isProcessing={false}
          />
        </div>
      </section>

      <section className="max-w-3xl">
        <h2 className="text-[13px] font-medium text-white mb-2">
          history — the measured values of a study, in a row
        </h2>
        <div className="panel p-4">
          <StudyDetail study={HISTORY_STUDIES[0]} />
          <div className="mt-4">
            <StudyDetail study={HISTORY_STUDIES[1]} />
          </div>
        </div>
      </section>

      <section className="max-w-3xl">
        <h2 className="text-[13px] font-medium text-white mb-2">empty state</h2>
        <div className="panel p-4">
          <div className="text-[12.5px] text-[var(--text-faint)]">
            No measurement yet. The panels show the empty state of every measurement as an em
            dash rather than a zero.
          </div>
        </div>
      </section>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Gallery />
  </React.StrictMode>
)
