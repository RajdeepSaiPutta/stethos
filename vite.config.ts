import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'
import fs from 'fs'
import os from 'os'
import crypto from 'crypto'

/**
 * The token of the session between the front end and the sidecar.
 *
 * The sidecar listens on the loopback, and every page of every browser
 * on the machine can reach that port.  The browser preview of the app
 * is the one case in which the front end talks to the sidecar
 * directly, and it has to carry the token of the session, or the
 * sidecar refuses it.
 *
 * The token lives in a file in the data directory of the app, readable
 * by its owner only.  The shell of the app, the sidecar and this dev
 * server all find the same file, and the one that finds it missing
 * makes it: the create is exclusive, so there is never more than one
 * token.
 *
 * The token goes into the bundle of the **dev server only**.  A bundle
 * that ships must carry no secret: the token of the session of the
 * machine is read by the shell at run time, and a token baked into a
 * file that is handed to every user is a secret that every user has.
 * The packaged app reaches the sidecar through the Rust shell, which
 * carries the token itself.
 */

const APP_IDENTIFIER = 'com.rajdeepputta.stethos'

function tokenPath(): string {
  const home = os.homedir()
  if (process.platform === 'darwin') {
    return path.join(home, 'Library', 'Application Support', APP_IDENTIFIER, 'session-token')
  }
  if (process.platform === 'win32') {
    const roaming = process.env.APPDATA || path.join(home, 'AppData', 'Roaming')
    return path.join(roaming, APP_IDENTIFIER, 'session-token')
  }
  const data = process.env.XDG_DATA_HOME || path.join(home, '.local', 'share')
  return path.join(data, APP_IDENTIFIER, 'session-token')
}

function sessionToken(): string {
  const file = tokenPath()
  try {
    const text = fs.readFileSync(file, 'utf8').trim()
    if (text) return text
  } catch {
    // The file is not there yet: the sidecar or the app makes it.
  }
  const token = crypto.randomBytes(32).toString('base64url')
  fs.mkdirSync(path.dirname(file), { recursive: true })
  try {
    // The exclusive create: somebody else may be making it at the same
    // moment, and their token is the one that counts.
    fs.writeFileSync(file, token, { flag: 'wx', mode: 0o600 })
    return token
  } catch {
    return fs.readFileSync(file, 'utf8').trim()
  }
}

export default defineConfig(({ command }) => {
  // The dev server speaks to the sidecar over HTTP and has to carry
  // the token.  A build does not: the shell of the packaged app carries
  // it at run time, and a shipped bundle must hold no secret.
  const define =
    command === 'serve'
      ? { 'import.meta.env.VITE_STETHOS_SESSION_TOKEN': JSON.stringify(sessionToken()) }
      : {}

  return {
    plugins: [react()],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, './src'),
      },
    },
    define,
    server: {
      port: 1420,
      strictPort: true,
    },
    build: {
      target: 'esnext',
      minify: 'esbuild',
    },
  }
})
