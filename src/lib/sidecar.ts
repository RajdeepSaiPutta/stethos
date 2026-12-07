/**
 * Talking to the sidecar from the browser.
 *
 * The packaged app runs inside the Tauri shell, where the sidecar is
 * reached through `invoke` - a command of the Rust side that starts the
 * process, waits for it and passes the call on.  The same app can also
 * be opened in a plain browser (the vite dev server), and there the
 * sidecar is a **local HTTP server** that the developer started
 * themselves.
 *
 * Without this module the browser preview could show the panels but
 * could not run a single inference: `invoke` is undefined outside the
 * shell, and the error ("cannot read properties of undefined") says
 * nothing about what went wrong.  The sidecar already allows this
 * origin in its CORS list, so the browser may talk to it.
 *
 * Nothing here leaves the machine: the address is always the loopback.
 *
 * The two ways are kept in one place on purpose.  Inside the shell the
 * Rust side carries the token of the session; outside it the front end
 * carries it itself, because the browser preview has no shell to carry
 * it.  A call that goes by the wrong way is refused by the sidecar,
 * and the refusal is a puzzle for the developer.
 */

import { operatorToken } from './operatorSession.ts'

/** The sidecar of the developer machine. */
export const SIDECAR_URL = 'http://127.0.0.1:8765'

/**
 * The token of the session, when the front end talks to the sidecar
 * directly.
 *
 * The packaged app reaches the sidecar through the Tauri bridge, and
 * the Rust side carries the token.  The browser preview of the app
 * speaks to the sidecar over HTTP, and the sidecar refuses a request
 * that does not carry the token: a loopback port is reachable by every
 * program on the machine and by every page of every browser, and a
 * patient record may not be handed to a page on the internet.
 *
 * The token is put into the bundle of the **dev server only**.  A
 * bundle that ships carries no secret: the token of the session of the
 * machine is read by the shell at run time, and a token baked into a
 * file that is handed to every user would be a secret that every user
 * has.
 */
function readSessionToken(): string {
  try {
    const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env
    return env?.VITE_STETHOS_SESSION_TOKEN ?? ''
  } catch {
    // A runtime without a build-time environment has no token: the
    // app talks to the sidecar through the bridge, which carries it.
    return ''
  }
}

const SESSION_TOKEN = readSessionToken()

/**
 * The headers of a request to the sidecar.
 *
 * The sidecar refuses a request that does not carry the token of the
 * session, on every route. The packaged app reaches the sidecar
 * through the Tauri bridge and the Rust side carries the token; the
 * browser preview speaks to it over HTTP and has to carry it itself.
 */
export function sessionHeaders(): Record<string, string> {
  return SESSION_TOKEN ? { 'X-Stethos-Session': SESSION_TOKEN } : {}
}

/** Is the app running inside the Tauri shell? */
export function insideTauri(): boolean {
  return (
    typeof window !== 'undefined' &&
    ('__TAURI_INTERNALS__' in window || '__TAURI__' in window)
  )
}

/** The operator of the request, when somebody is signed in. */
function operatorHeader(): Record<string, string> {
  const token = operatorToken()
  return token ? { 'X-Stethos-Operator': token } : {}
}

/** The body of a request, as the value the bridge expects. */
function bodyOf(init?: RequestInit): unknown {
  const raw = init?.body
  if (typeof raw !== 'string' || raw.length === 0) return null
  try {
    return JSON.parse(raw)
  } catch {
    // The bridge carries JSON only. A body that is not JSON is a
    // mistake of the caller, and it is caught by the sidecar.
    return null
  }
}

/** The reason of a failure, as a sentence. */
function describe(error: unknown): string {
  if (error instanceof Error) return error.message
  if (typeof error === 'string') return error
  return String(error)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  if (insideTauri()) {
    // Inside the shell the sidecar is reached through the Rust side,
    // which carries the token of the session and the operator of the
    // signed-in clinician.  The webview holds neither.
    const { invoke } = await import('@tauri-apps/api/core')
    try {
      return (await invoke('sidecar_request', {
        method: (init?.method ?? 'GET').toUpperCase(),
        path,
        body: bodyOf(init),
        operator: operatorToken() || null,
      })) as T
    } catch (error) {
      throw new Error(`the sidecar refused the request: ${describe(error)}`)
    }
  }

  let response: Response
  try {
    response = await fetch(`${SIDECAR_URL}${path}`, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...sessionHeaders(),
        ...operatorHeader(),
        ...(init?.headers ?? {}),
      },
    })
  } catch (error) {
    throw new Error(
      `the sidecar on ${SIDECAR_URL} did not answer — is it running? ` +
        `(${describe(error)})`,
    )
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      // the body is not JSON - the status line is all there is
    }
    throw new Error(`the sidecar refused the request: ${detail}`)
  }
  return (await response.json()) as T
}

/** The state of the sidecar: the device, the providers and the models. */
export function health(): Promise<any> {
  return request('/health')
}

/** Every plugin the sidecar knows, and whether it is loaded. */
export function models(): Promise<any> {
  return request('/models')
}

/** What every feature of the app is, and what may be done with it. */
export function evidence(): Promise<any> {
  return request('/evidence')
}

/** Pin the execution provider ("auto" | "cuda" | "rocm" | "cpu"). */
export function setDevice(device: string): Promise<any> {
  return request('/device', { method: 'POST', body: JSON.stringify({ device }) })
}

/** Run one modality on a file the sidecar can read. */
export function inferFile(
  modality: string,
  inputPath: string,
  options: Record<string, unknown> = {},
): Promise<any> {
  return request('/inference', {
    method: 'POST',
    body: JSON.stringify({ modality, input_path: inputPath, options }),
  })
}

/** Run one modality on data the front end already holds. */
export function inferData(
  modality: string,
  data: Record<string, unknown> | unknown[],
  options: Record<string, unknown> = {},
): Promise<any> {
  return request('/inference', {
    method: 'POST',
    body: JSON.stringify({ modality, data, options }),
  })
}

/** Fuse the modalities that are already analysed. */
export function fuse(
  modalities: Record<string, unknown>,
  patientId?: string,
): Promise<any> {
  return request('/fusion', {
    method: 'POST',
    body: JSON.stringify({ modalities, patient_id: patientId }),
  })
}

/**
 * Read a radiograph for the viewer.
 *
 * No model runs on the image: the sidecar reads the pixels and applies
 * a window to them, and the answer says which window it applied and
 * where that window came from.
 */
export function radiograph(
  inputPath: string,
  window?: { center: number; width: number },
): Promise<any> {
  return request('/image/radiograph', {
    method: 'POST',
    body: JSON.stringify({ input_path: inputPath, window: window ?? null }),
  })
}

/**
 * Read a radiograph that the front end holds as bytes.
 *
 * The browser preview of the app has no path to a file: a file that is
 * dropped on it is a file in the browser, and the sidecar is the one
 * that can read it.
 */
export function radiographBytes(
  bytes: string,
  fileName: string,
  window?: { center: number; width: number },
): Promise<any> {
  return request('/image/radiograph', {
    method: 'POST',
    body: JSON.stringify({
      input_base64: bytes,
      file_name: fileName,
      window: window ?? null,
    }),
  })
}

/** Write a report (PDF, DICOM SR or JSON) and return where it went. */
export function exportReport(
  format: string,
  data: Record<string, unknown>,
  outputPath?: string,
): Promise<any> {
  return request('/export', {
    method: 'POST',
    body: JSON.stringify({ format, data, output_path: outputPath }),
  })
}
