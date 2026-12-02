// The app carries the assets it needs.
//
// The welcome screen of the workstation says that every model runs on
// the machine and that nothing is sent anywhere. That sentence was not
// true of the **typeface**: `index.html` loaded Inter and JetBrains Mono
// from `fonts.googleapis.com`, so the app made a request to a third
// party every time it started.
//
// The desktop app was never showing the font anyway — the content
// security policy of the Tauri shell allows `'self'` and the loopback,
// so the request was **blocked** and the packaged app drew the system
// fallback while the dev server drew Inter. Two different-looking apps.
//
// The font now lives in `public/fonts/` and the policy is satisfied by
// the app itself. These tests hold both halves of that.

import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it } from 'node:test'

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..')

/** Every file under a folder, recursively. */
function filesUnder(folder: string): string[] {
  const out: string[] = []
  for (const name of readdirSync(folder)) {
    const path = join(folder, name)
    if (statSync(path).isDirectory()) out.push(...filesUnder(path))
    else out.push(path)
  }
  return out
}

const SOURCE_FILES = [join(ROOT, 'index.html'), ...filesUnder(join(ROOT, 'src'))]
  // The tests are not shipped, and this file names the host it forbids.
  .filter((path) => !/\.test\.tsx?$/.test(path))
  .filter((path) => /\.(html|css|tsx?)$/.test(path))

describe('the typeface', () => {
  it('is not fetched from a font CDN', () => {
    const offenders = SOURCE_FILES.filter((path) =>
      /fonts\.(googleapis|gstatic)\.com/.test(readFileSync(path, 'utf-8'))
    )
    assert.deepEqual(
      offenders.map((path) => path.slice(ROOT.length + 1)),
      [],
      'the app says nothing leaves the machine; a font CDN is a request that leaves it'
    )
  })

  it('is declared from the app itself', () => {
    const css = readFileSync(join(ROOT, 'src', 'index.css'), 'utf-8')
    assert.match(css, /@font-face/, 'the type has to be declared')
    assert.match(css, /url\('\/fonts\//, 'the declaration has to point at a local file')
  })

  it('ships the files the declaration points at', () => {
    const css = readFileSync(join(ROOT, 'src', 'index.css'), 'utf-8')
    const declared = [...css.matchAll(/url\('\/(fonts\/[^']+)'\)/g)].map((m) => m[1])
    assert.ok(declared.length > 0, 'no font file is declared')
    for (const relative of declared) {
      const path = join(ROOT, 'public', relative)
      assert.ok(statSync(path).isFile(), `${relative} is declared and not shipped`)
      assert.ok(statSync(path).size > 1024, `${relative} is too small to be a font`)
    }
  })

  it('is not a developer monospace', () => {
    // The panels print numbers, and a number is read in a column. The
    // columns are kept by tabular figures of the same typeface, not by a
    // monospaced font borrowed from a text editor.
    const css = readFileSync(join(ROOT, 'src', 'index.css'), 'utf-8')
    assert.doesNotMatch(css, /JetBrains|Fira Code|Source Code Pro|IBM Plex Mono|Cascadia/)
    assert.match(css, /font-variant-numeric:\s*tabular-nums/, 'the numbers need tabular figures')
  })

  it('ships the licence of the typeface', () => {
    // The SIL Open Font License allows the font to travel inside an
    // application only if the licence travels with it.
    const licence = readFileSync(join(ROOT, 'public', 'fonts', 'LICENSE.txt'), 'utf-8')
    assert.match(licence, /SIL OPEN FONT LICENSE Version 1\.1/)
    assert.match(licence, /Copyright \(c\) 2016 The Inter Project Authors/)
  })

  it('the desktop policy does not need a font CDN either', () => {
    const config = JSON.parse(readFileSync(join(ROOT, 'src-tauri', 'tauri.conf.json'), 'utf-8'))
    const csp: string = config.app?.security?.csp ?? ''
    assert.doesNotMatch(csp, /googleapis|gstatic/)
    // The font is served by the app, so the policy that allows the app
    // to load its own assets is enough.
    assert.match(csp, /font-src|default-src 'self'/)
  })
})
