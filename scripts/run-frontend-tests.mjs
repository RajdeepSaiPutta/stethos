// Runs the frontend unit tests.
//
// The tests are plain TypeScript with no framework: they run on the test
// runner that ships with Node 22. The runner is started through this
// script rather than through an npm glob, because the npm script is
// expanded by the shell - and the Windows runner uses cmd.exe, which does
// not expand `src/lib/*.test.ts`.
//
//     npm run test:frontend

import { spawnSync } from 'node:child_process'
import { readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const libDir = join(here, '..', 'src', 'lib')

let files = []
try {
  // The tests live in the lib folder and in the folders below it: the
  // spirometry flow analysis has its own folder with its own tests.
  files = readdirSync(libDir, { recursive: true })
    .filter((name) => String(name).endsWith('.test.ts'))
    .sort()
    .map((name) => join(libDir, String(name)))
} catch (error) {
  console.error(`cannot read ${libDir}: ${error.message}`)
  process.exit(1)
}

if (files.length === 0) {
  console.error(`no frontend test files in ${libDir} (expected at least one *.test.ts)`)
  process.exit(1)
}

// --experimental-strip-types is needed on Node 22.6 - 22.17; on 22.18 and
// newer the type stripping is on by default and the flag is accepted but
// does nothing.
const result = spawnSync(
  process.execPath,
  ['--test', '--experimental-strip-types', ...files],
  { stdio: 'inherit' }
)

if (result.error) {
  console.error(result.error.message)
  process.exit(1)
}
process.exit(result.status ?? 1)
