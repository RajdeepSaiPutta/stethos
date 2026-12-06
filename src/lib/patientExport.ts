/**
 * Downloading the exports of a whole patient.
 *
 * The two long exports (the longitudinal PDF and the ZIP) are built by
 * the sidecar from the record store and come back as binary. The browser
 * preview downloads them through an object URL; inside the Tauri shell
 * the shell downloads them and writes them to the path the user picked,
 * because the webview has no download manager.
 *
 * Nothing leaves the machine: both paths are the loopback.
 *
 * The export is an export of patient data. It leaves the encryption of
 * the record, and it writes a row into the audit trail, so it asks for
 * the operator: a locked workstation does not export.
 */

import { save as saveDialog } from '@tauri-apps/plugin-dialog'
import { insideTauri, SIDECAR_URL, sessionHeaders } from './sidecar'
import { operatorToken } from './operatorSession'

export type PatientExportKind = 'pdf' | 'csv' | 'zip' | 'visit-note'

const EXTENSION: Record<PatientExportKind, string> = {
  pdf: 'pdf',
  csv: 'csv',
  zip: 'zip',
  'visit-note': 'pdf',
}

const LABEL: Record<PatientExportKind, string> = {
  pdf: 'Longitudinal PDF',
  csv: 'Measurements CSV',
  zip: 'Record bundle (ZIP)',
  'visit-note': 'Printable visit note',
}

/**
 * The name of the file the browser is given.
 *
 * The time has a resolution of a millisecond and a short random token
 * is added, so that two exports made in the same moment do not end up
 * with the same name and the browser silently renames one of them.
 */
function filenameFor(patientId: string, kind: PatientExportKind): string {
  const safe = (patientId || 'patient').replace(/[^A-Za-z0-9._-]+/g, '-')
  const stamp = new Date().toISOString().slice(0, 23).replace(/[:T.]/g, '-')
  const token = Math.random().toString(16).slice(2, 10)
  const suffix = kind === 'visit-note' ? '-visit-note' : ''
  return `stethos-${safe}-record${suffix}-${stamp}-${token}.${EXTENSION[kind]}`
}

/** The label the report panel shows on the button. */
export function exportLabel(kind: PatientExportKind): string {
  return LABEL[kind]
}

/**
 * Download (or write) one export of a patient.
 *
 * The request is a POST. The export writes a file on the machine and
 * adds a row to the audit trail, so it has an effect and must not be
 * something a page can trigger by loading an address.
 *
 * Returns where the file went, or `null` when the user cancelled the
 * save dialog. A failure of the sidecar throws: a download that did not
 * happen must not look like one that did.
 */
export async function exportPatientRecord(
  patientId: string,
  kind: PatientExportKind,
): Promise<string | null> {
  if (!patientId) throw new Error('select a patient first')
  const path = `/patients/${encodeURIComponent(patientId)}/export/${kind}`
  const filename = filenameFor(patientId, kind)

  if (insideTauri()) {
    const destination = await saveDialog({
      defaultPath: filename,
      filters: [{ name: LABEL[kind], extensions: [EXTENSION[kind]] }],
    })
    if (!destination) return null
    // Inside the shell the sidecar is reached through the Rust side,
    // which carries the token of the session. The webview holds no
    // token of its own and must never have one.
    const { invoke } = await import('@tauri-apps/api/core')
    return (await invoke('sidecar_download', {
      path,
      destination,
      operator: operatorToken() || null,
    })) as string
  }

  const token = operatorToken()
  const response = await fetch(`${SIDECAR_URL}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...sessionHeaders(),
      ...(token ? { 'X-Stethos-Operator': token } : {}),
    },
  })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      detail = (await response.json())?.detail ?? detail
    } catch {
      // not JSON — the status line is all there is
    }
    throw new Error(`the sidecar refused the export: ${detail}`)
  }
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(url)
  return filename
}

/** The exports of a patient, in the order the panel shows them. */
export const PATIENT_EXPORTS: PatientExportKind[] = ['pdf', 'csv', 'zip']
