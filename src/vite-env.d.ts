/// <reference types="vite/client" />

interface ImportMetaEnv {
  /**
   * The token of the session between the front end and the sidecar.
   *
   * The packaged app does not need it: it reaches the sidecar through
   * the Tauri bridge, and the Rust side carries the token.  The
   * browser preview of the app talks to the sidecar directly, and a
   * sidecar that answers a page on the internet would hand that page
   * the patient record of the machine.  The dev server reads the token
   * from the file of the session and puts it here.
   */
  readonly VITE_STETHOS_SESSION_TOKEN?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
