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
// left out.

import React from 'react'
import { createRoot } from 'react-dom/client'
import '../index.css'
import { ClinicalResult } from '../components/ClinicalResults'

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
      adherence_status: 'moderate',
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
      clinical_note: 'Peak flow is an audio-derived estimate; the gain factor has to match the microphone.',
    },
  },
  prognostication: {
    success: true,
    inference_time_ms: 1340,
    results: {
      risk_score: 1.234,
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
      headers: { 'Content-Type': 'application/json' },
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

function Gallery() {
  const params = new URLSearchParams(window.location.search)
  const realPath = params.get('path')

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)] p-6 space-y-8">
      <header>
        <h1 className="text-xl font-semibold text-white">Clinical result gallery</h1>
        <p className="text-[12px] text-[var(--text-faint)] mt-1">
          Development only. Every clinical workstation with a fixture result — used to check
          the layout, the empty states and the accessibility tree.
        </p>
      </header>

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

      {Object.entries(FIXTURES).map(([modality, result]) => (
        <section key={modality} className="max-w-3xl">
          <h2 className="text-[13px] font-medium text-white mb-2">{modality}</h2>
          <div className="panel p-4">
            <ClinicalResult modality={modality} result={result} />
          </div>
        </section>
      ))}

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
