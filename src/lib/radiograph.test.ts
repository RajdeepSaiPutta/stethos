import test from 'node:test'
import assert from 'node:assert/strict'

import {
  extensionOf,
  formatNumber,
  headerRows,
  isRadiograph,
  windowPresets,
  windowText,
  type RadiographAnswer,
} from './radiograph.ts'

const ANSWER: RadiographAnswer = {
  image: 'data:image/png;base64,AAA',
  width: 2048,
  height: 2048,
  source: 'dicom',
  window: { center: 1000, width: 2000 },
  window_source: 'the DICOM header',
  pixel_range: { minimum: 0, maximum: 4095 },
  metadata: {
    modality: 'CR',
    study_date: '20260101',
    patient_name: 'NOT SHOWN',
  },
  note: '',
}

test('the viewer reads the files it says it reads', () => {
  assert.equal(isRadiograph('film.dcm'), true)
  assert.equal(isRadiograph('film.DICOM'), true)
  assert.equal(isRadiograph('film.png'), true)
  assert.equal(isRadiograph('film.jpeg'), true)
  assert.equal(isRadiograph('report.pdf'), false)
  assert.equal(isRadiograph('notes'), false)
})

test('the extension of a file name is its last part', () => {
  assert.equal(extensionOf('/home/rajdeep/film.dcm'), 'dcm')
  assert.equal(extensionOf('FILM.PNG'), 'png')
  assert.equal(extensionOf('noextension'), '')
})

test('a number is shown without a tail of zeros', () => {
  assert.equal(formatNumber(1000), '1000')
  assert.equal(formatNumber(1000.5), '1000.5')
  assert.equal(formatNumber(0.125), '0.13')
  assert.equal(formatNumber(Number.NaN), '—')
})

test('the window is written down so that it can be checked', () => {
  assert.equal(
    windowText({ center: 1000, width: 2000 }),
    'centre 1000 · width 2000',
  )
})

test('the window of the image comes first', () => {
  const presets = windowPresets(ANSWER)
  assert.equal(presets[0].label, 'the window of the image')
  assert.deepEqual(presets[0].window, { center: 1000, width: 2000 })
})

test('the presets narrow the range of the pixels', () => {
  const presets = windowPresets(ANSWER)
  const full = presets.find((preset) => preset.label === 'the full range')
  const half = presets.find((preset) => preset.label === 'half the range')
  const quarter = presets.find((preset) => preset.label === 'a quarter of the range')
  assert.ok(full && half && quarter)
  assert.equal(full!.window.width, 4095)
  assert.equal(half!.window.width, 4095 / 2)
  assert.equal(quarter!.window.width, 4095 / 4)
  assert.equal(full!.window.center, 4095 / 2)
})

test('a file that is not a DICOM has no window of the image', () => {
  const presets = windowPresets({
    ...ANSWER,
    source: 'image',
    window_source: 'the full range of the pixels',
  })
  assert.equal(
    presets.some((preset) => preset.label === 'the window of the image'),
    false,
  )
  assert.equal(presets[0].label, 'the full range')
})

test('the header of the film is shown without the identifiers of the patient', () => {
  const rows = headerRows(ANSWER.metadata)
  const labels = rows.map((row) => row.label)
  assert.ok(labels.includes('modality'))
  assert.ok(labels.includes('study date'))
  assert.equal(
    rows.some((row) => row.value === 'NOT SHOWN'),
    false,
  )
})

test('a header field that is not there is absent, not empty', () => {
  const rows = headerRows({ modality: 'CR', study_date: '   ' })
  assert.equal(rows.length, 1)
  assert.equal(rows[0].value, 'CR')
})
