/**
 * The radiograph viewer: the parts that are pure.
 *
 * The viewer shows the pixels of a radiograph.  It runs no model, so
 * nothing it shows was inferred from the image: the findings of the
 * chest X-ray models live in the research panel, and those models were
 * trained on synthetic radiographs.
 *
 * The numbers the viewer shows describe the file and its pixels:
 * the size of the picture, the range of the pixel values and the
 * window that was applied to them.  Every one of them is named, and a
 * value that was not measured is absent rather than zero.
 */

/** The pair of numbers of a window: the centre and the width. */
export interface RadiographWindow {
  center: number
  width: number
}

/** What the sidecar answers when it reads a radiograph. */
export interface RadiographAnswer {
  image: string
  width: number
  height: number
  source: 'dicom' | 'image'
  window: RadiographWindow
  window_source: string
  pixel_range: { minimum: number; maximum: number }
  metadata: Record<string, string>
  note: string
}

/** The files the viewer reads. */
export const RADIOGRAPH_EXTENSIONS = [
  'dcm',
  'dicom',
  'png',
  'jpg',
  'jpeg',
  'tif',
  'tiff',
  'bmp',
]

/** Is this a file the viewer reads? */
export function isRadiograph(name: string): boolean {
  const dot = name.lastIndexOf('.')
  if (dot < 0) return false
  return RADIOGRAPH_EXTENSIONS.includes(name.slice(dot + 1).toLowerCase())
}

/** The extension of a file name, without the dot. */
export function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot < 0 ? '' : name.slice(dot + 1).toLowerCase()
}

/** The window, as a sentence a reader can check. */
export function windowText(window: RadiographWindow): string {
  return `centre ${formatNumber(window.center)} · width ${formatNumber(window.width)}`
}

/** A number, without a tail of zeros. */
export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return '—'
  if (Number.isInteger(value)) return String(value)
  const rounded = Math.round(value * 100) / 100
  return String(rounded)
}

/** A preset of the window. */
export interface WindowPreset {
  label: string
  window: RadiographWindow
}

/**
 * The windows the viewer offers.
 *
 * The window of the DICOM header is the first one, because it is the
 * window the image was acquired with and the one a reader expects to
 * see.  The others are the range of the pixels, narrowed: a narrower
 * window is a higher contrast.  They are named after what they do and
 * not after an anatomy, because nothing in the file says which window
 * is the lung window.
 */
export function windowPresets(answer: RadiographAnswer): WindowPreset[] {
  const presets: WindowPreset[] = []
  const range = answer.pixel_range.maximum - answer.pixel_range.minimum
  const middle = (answer.pixel_range.maximum + answer.pixel_range.minimum) / 2

  if (answer.source === 'dicom' && answer.window_source === 'the DICOM header') {
    presets.push({
      label: 'the window of the image',
      window: { ...answer.window },
    })
  }
  if (range > 0) {
    presets.push({ label: 'the full range', window: { center: middle, width: range } })
    presets.push({ label: 'half the range', window: { center: middle, width: range / 2 } })
    presets.push({ label: 'a quarter of the range', window: { center: middle, width: range / 4 } })
  }
  return presets
}

/** The header fields the viewer shows, with their names. */
const HEADER_LABELS: Array<[string, string]> = [
  ['modality', 'modality'],
  ['study_date', 'study date'],
  ['study_description', 'study'],
  ['series_description', 'series'],
  ['patient_position', 'position'],
  ['manufacturer', 'manufacturer'],
  ['institution', 'institution'],
  ['kvp', 'kVp'],
  ['exposure', 'exposure'],
  ['photometric_interpretation', 'photometric interpretation'],
  ['bits_allocated', 'bits'],
]

/**
 * The rows of the header, in the order the viewer shows them.
 *
 * The identifiers of the patient are not among them: the workstation
 * keeps its patients in a registry of its own, and a second copy read
 * from a file that may belong to another study is a way to mix two
 * patients up.
 */
export function headerRows(metadata: Record<string, string>): Array<{ label: string; value: string }> {
  const rows: Array<{ label: string; value: string }> = []
  for (const [key, label] of HEADER_LABELS) {
    const value = metadata?.[key]
    if (value === undefined || value === null) continue
    const text = String(value).trim()
    if (!text) continue
    rows.push({ label, value: text })
  }
  return rows
}

/**
 * The sentence that says what the 3-D view is.
 *
 * A single radiograph is a projection of the chest onto a plane.  The
 * depth of the body is not in the file, and the viewer does not invent
 * one: it extrudes the projection so that the reader can turn it around
 * and look at it from the side.  That is a picture of the pixels and
 * not an anatomy, and the panel says so wherever it is shown.
 */
export const VOLUME_IS_NOT_A_RECONSTRUCTION =
  'The 3-D view extrudes this single projection into a volume so that it can be ' +
  'turned around and looked at from the side. It is a rendering of the pixels of ' +
  'the film and not a reconstruction of the chest: the depth of the body is not in ' +
  'the file, and nothing here was inferred from the image.'

/**
 * The sentence that says what this panel is.
 *
 * The viewer reads the pixels of the film and shows them.  It does not
 * read the film: the models that would are in the research panel, and
 * they were trained on synthetic radiographs.
 */
export const THE_VIEWER_DOES_NOT_READ =
  'This panel shows the pixels of the file. It does not read the film: the chest ' +
  'X-ray models are in the research panel, they were trained on synthetic ' +
  'radiographs, and they are not clinically validated.'
