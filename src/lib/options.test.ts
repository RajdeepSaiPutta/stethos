import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { EMPTY_CLINICAL_OPTIONS, toOptionPayload } from './options.ts'

/**
 * The options that travel with a run (W14).
 *
 * The voxel size is the one that matters here: the CT measurements are
 * in millimetres, and a NumPy file carries no voxel size. When it is
 * not stated, the sidecar refuses the volume - so the app must not
 * invent one either.
 */
describe('the option payload', () => {
  it('carries the voxel size when it is stated', () => {
    const payload = toOptionPayload('ct_quant', {
      ...EMPTY_CLINICAL_OPTIONS,
      voxelX: '0.7',
      voxelY: '0.7',
      voxelZ: '3',
    })
    assert.deepEqual(payload.voxel_size_mm, [0.7, 0.7, 3])
  })

  it('leaves the voxel size out when it is not stated', () => {
    const payload = toOptionPayload('ct_quant', EMPTY_CLINICAL_OPTIONS)
    assert.equal('voxel_size_mm' in payload, false)
  })

  it('leaves the voxel size out when it is half stated', () => {
    const payload = toOptionPayload('ct_quant', {
      ...EMPTY_CLINICAL_OPTIONS,
      voxelX: '1',
      voxelY: '',
      voxelZ: '1',
    })
    assert.equal('voxel_size_mm' in payload, false)
  })

  it('leaves the voxel size out when it is not a positive number', () => {
    const payload = toOptionPayload('classical_cv', {
      ...EMPTY_CLINICAL_OPTIONS,
      voxelX: '0',
      voxelY: '1',
      voxelZ: '1',
    })
    assert.equal('voxel_size_mm' in payload, false)
  })

  it('sends the voxel size to every modality that measures in millimetres', () => {
    for (const modality of ['ct_quant', 'classical_cv', 'prognostication']) {
      const payload = toOptionPayload(modality, {
        ...EMPTY_CLINICAL_OPTIONS,
        voxelX: '1',
        voxelY: '1',
        voxelZ: '1',
      })
      assert.deepEqual(payload.voxel_size_mm, [1, 1, 1], modality)
    }
  })

  it('does not send the voxel size to a modality that does not need it', () => {
    const payload = toOptionPayload('breath', {
      ...EMPTY_CLINICAL_OPTIONS,
      voxelX: '1',
      voxelY: '1',
      voxelZ: '1',
    })
    assert.equal('voxel_size_mm' in payload, false)
  })

  it('still carries the clinical options of the survival model', () => {
    const payload = toOptionPayload('prognostication', {
      ...EMPTY_CLINICAL_OPTIONS,
      age: '72',
      sex: 'male',
      stage: 'IIIb',
      t_stage: '2',
      n_stage: '1',
      structureSet: '/tmp/rtstruct.dcm',
    })
    assert.equal(payload.age, 72)
    assert.equal(payload.gender, 'male')
    assert.equal(payload.stage, 'IIIb')
    assert.equal(payload.t_stage, 2)
    assert.equal(payload.n_stage, 1)
    assert.equal(payload.rtstruct_path, '/tmp/rtstruct.dcm')
  })
})
