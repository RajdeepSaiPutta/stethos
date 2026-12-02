// The extra inputs the clinical workstations need besides the file.
//
// The survival model needs the patient's age and stage; the inhaler model
// needs the microphone gain of the device it was recorded on. Both are
// optional — the sidecar imputes a missing age with the training-cohort
// median and the adherence model falls back to an uncalibrated estimate,
// and both facts are shown in the result.
//
// The survival model needs one more thing that is **not** optional: the
// gross tumour volume, which comes from the radiotherapy structure set.
// Five of its seven features are tumour features, so without the
// structure set the model has no answer — the sidecar says so instead of
// scoring a tumour of zero.

import React from 'react'
import { open as openDialog } from '@tauri-apps/plugin-dialog'
import { insideTauri } from '../lib/sidecar'

export interface ClinicalOptionState {
  age: string
  sex: string
  stage: string
  t_stage: string
  n_stage: string
  calibration: string
  analysis: string
  /** The radiotherapy structure set of the patient (a path on the machine). */
  structureSet: string
}

export const EMPTY_CLINICAL_OPTIONS: ClinicalOptionState = {
  age: '',
  sex: '',
  stage: '',
  t_stage: '',
  n_stage: '',
  calibration: '1.0',
  analysis: 'nodule',
  structureSet: '',
}

const STAGES = ['I', 'II', 'III', 'IV', '']

/** The option payload the sidecar expects, with the empty fields removed. */
export function toOptionPayload(
  modality: string,
  state: ClinicalOptionState
): Record<string, any> {
  const payload: Record<string, any> = {}
  if (modality === 'prognostication') {
    if (state.age.trim()) payload.age = Number(state.age)
    if (state.sex.trim()) payload.gender = state.sex.trim()
    if (state.stage.trim()) payload.stage = state.stage.trim()
    if (state.t_stage.trim()) payload.t_stage = Number(state.t_stage)
    if (state.n_stage.trim()) payload.n_stage = Number(state.n_stage)
    if (state.structureSet.trim()) payload.rtstruct_path = state.structureSet.trim()
  }
  if (modality === 'adherence') {
    const value = Number(state.calibration)
    if (isFinite(value) && value > 0) payload.calibration = value
  }
  if (modality === 'classical_cv') {
    if (state.analysis.trim()) payload.analysis = state.analysis.trim()
  }
  return payload
}

export function ClinicalOptionsForm({
  modality,
  state,
  onChange,
}: {
  modality: string
  state: ClinicalOptionState
  onChange: (next: ClinicalOptionState) => void
}) {
  const set = (key: keyof ClinicalOptionState) => (event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    onChange({ ...state, [key]: event.target.value })
  }

  const pickStructureSet = async () => {
    // The dialog is a Tauri feature: in a browser there is no path for
    // the sidecar to read, so the button is not offered there.
    if (!insideTauri()) return
    try {
      const file = await openDialog({
        filters: [{ name: 'Radiotherapy structure set', extensions: ['dcm', 'dicom', 'zip'] }],
        multiple: false,
      })
      if (file && !Array.isArray(file)) {
        onChange({ ...state, structureSet: file })
      }
    } catch (e) {
      console.error('the structure set could not be chosen', e)
    }
  }

  if (modality === 'prognostication') {
    return (
      <div className="w-full mt-3 panel p-3 animate-fade-in">
        <p className="section-title mb-2">clinical information</p>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          <div>
            <label className="label" htmlFor="progn-age">age</label>
            <input
              id="progn-age"
              className="input mono"
              inputMode="numeric"
              placeholder="—"
              value={state.age}
              onChange={set('age')}
            />
          </div>
          <div>
            <label className="label" htmlFor="progn-sex">sex</label>
            <select id="progn-sex" className="input" value={state.sex} onChange={set('sex')}>
              <option value="">—</option>
              <option value="male">male</option>
              <option value="female">female</option>
              <option value="other">other</option>
            </select>
          </div>
          <div>
            <label className="label" htmlFor="progn-stage">stage</label>
            <select id="progn-stage" className="input" value={state.stage} onChange={set('stage')}>
              {STAGES.map((stage) => (
                <option key={stage || 'none'} value={stage}>
                  {stage || '—'}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="progn-t">T stage</label>
            <input
              id="progn-t"
              className="input mono"
              inputMode="numeric"
              placeholder="—"
              value={state.t_stage}
              onChange={set('t_stage')}
            />
          </div>
          <div>
            <label className="label" htmlFor="progn-n">N stage</label>
            <input
              id="progn-n"
              className="input mono"
              inputMode="numeric"
              placeholder="—"
              value={state.n_stage}
              onChange={set('n_stage')}
            />
          </div>
        </div>
        <div className="mt-2 flex items-end gap-2 flex-wrap">
          <div className="w-64">
            <label className="label" htmlFor="progn-structure-set">structure set (RTSTRUCT)</label>
            <input
              id="progn-structure-set"
              className="input mono"
              placeholder="not attached"
              readOnly
              value={state.structureSet}
            />
          </div>
          {insideTauri() && (
            <button
              type="button"
              className="btn-secondary text-[11px]"
              onClick={pickStructureSet}
              aria-describedby="progn-structure-set-hint"
            >
              choose…
            </button>
          )}
          <p id="progn-structure-set-hint" className="text-[10.5px] text-[var(--text-faint)] flex-1 min-w-[220px]">
            The model measures the tumour on the planning CT, and the tumour is
            drawn on the radiotherapy structure set. Without it the model cannot
            answer, and the panel says so.
          </p>
        </div>
        <p className="text-[10.5px] text-[var(--text-faint)] mt-2">
          A missing age is imputed with the median of the training cohort, never with a zero.
          The model needs the gross tumour volume, which it takes from the structure set.
        </p>
      </div>
    )
  }

  if (modality === 'adherence') {
    return (
      <div className="w-full mt-3 panel p-3 animate-fade-in">
        <p className="section-title mb-2">device calibration</p>
        <div className="flex items-end gap-2 flex-wrap">
          <div className="w-40">
            <label className="label" htmlFor="adherence-cal">gain factor</label>
            <input
              id="adherence-cal"
              className="input mono"
              inputMode="decimal"
              placeholder="1.0"
              value={state.calibration}
              onChange={set('calibration')}
            />
          </div>
          <p className="text-[10.5px] text-[var(--text-faint)] flex-1 min-w-[220px]">
            The peak-flow estimate is proportional to the microphone gain. Use 1.0 for an
            uncalibrated recording — the result then says so.
          </p>
        </div>
      </div>
    )
  }

  if (modality === 'classical_cv') {
    return (
      <div className="w-full mt-3 panel p-3 animate-fade-in">
        <p className="section-title mb-2">analysis</p>
        <div className="flex items-end gap-2 flex-wrap">
          <div className="w-56">
            <label className="label" htmlFor="classical-analysis">measurement</label>
            <select
              id="classical-analysis"
              className="input"
              value={state.analysis}
              onChange={set('analysis')}
            >
              <option value="nodule">pulmonary nodules</option>
              <option value="airway">airway tree</option>
              <option value="embolism">RV/LV ratio</option>
            </select>
          </div>
          <p className="text-[10.5px] text-[var(--text-faint)] flex-1 min-w-[220px]">
            These are measurements, not predictions: every finding carries the number it
            was derived from, so it can be checked against the images.
          </p>
        </div>
      </div>
    )
  }

  return null
}
