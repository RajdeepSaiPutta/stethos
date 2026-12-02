// The options that travel with a run.
//
// The sidecar needs more than a file: the survival model needs the age
// and the stage of the patient, the inhaler model needs the gain of the
// device it was recorded on, and the CT measurements need the size of a
// voxel when the file does not carry one.
//
// The payload is pure logic, so it lives here with the other pure
// logic of the app - and the test runner finds it here.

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
  /** The size of a voxel of a NumPy volume, in millimetres (x, y, z). */
  voxelX: string
  voxelY: string
  voxelZ: string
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
  voxelX: '',
  voxelY: '',
  voxelZ: '',
}

/**
 * The CT modalities whose measurements are in millimetres.
 *
 * A NIfTI file carries its voxel size in the header and the sidecar
 * reads it there. A NumPy file holds an array and nothing else - and
 * the volume of the lung, the diameter of a nodule and the size of the
 * tumour are millimetres, so without the voxel size the numbers would
 * be in the wrong unit. The sidecar refuses the volume rather than
 * guessing.
 */
export const VOXEL_SIZE_MODALITIES = ['ct_quant', 'classical_cv', 'prognostication']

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
  if (VOXEL_SIZE_MODALITIES.includes(modality)) {
    const values = [state.voxelX, state.voxelY, state.voxelZ].map((value) => Number(value))
    if (values.every((value) => isFinite(value) && value > 0)) {
      payload.voxel_size_mm = values
    }
  }
  return payload
}
