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

import React from 'react'
import { createRoot } from 'react-dom/client'
import '../index.css'
import { ClinicalResult } from '../components/ClinicalResults'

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
      summary: {
        epochs: 812,
        total_sleep_time_minutes: 356.4,
        sleep_efficiency_percent: 87.6,
        total_recording_minutes: 406.0,
        stage_percent: { W: 12.4, N1: 4.9, N2: 43.9, N3: 19.5, REM: 19.3 },
        stage_minutes: { W: 50.3, N1: 19.9, N2: 156.3, N3: 69.2, REM: 68.7 },
      },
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
      mean_peak_flow_lpm: 42.5,
      technique_score: 62,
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
        'Cross-validated concordance index 0.59 ± 0.04 on the TCIA NSCLC-Radiomics cohort. This is a research estimate, not a validated prognostic model.',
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

function Gallery() {
  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)] p-6 space-y-8">
      <header>
        <h1 className="text-xl font-semibold text-white">Clinical result gallery</h1>
        <p className="text-[12px] text-[var(--text-faint)] mt-1">
          Development only. Every clinical workstation with a fixture result — used to check
          the layout, the empty states and the accessibility tree.
        </p>
      </header>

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
