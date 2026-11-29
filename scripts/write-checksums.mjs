#!/usr/bin/env node
/**
 * Write (or verify) the SHA256 checksum file of a release directory.
 *
 *   node scripts/write-checksums.mjs <dir> <out-file>
 *   node scripts/write-checksums.mjs --verify <dir> <checksum-file>
 *
 * The checksum file is written in the `sha256sum` format
 * (`<hex digest>  <filename>`), which `sha256sum -c`, `shasum -a 256 -c`
 * and `certutil` all understand.
 *
 * Why this exists: the build script computes the checksums before the CI
 * gives the installers their variant suffix (`…_amd64-cuda.deb`). The
 * names change, so the checksums have to be recomputed — a checksum file
 * that names files that no longer exist is worse than no checksum file.
 */
import { createReadStream, existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { basename, join, resolve } from 'node:path'

// The extensions that are shipped as an installer. Everything else in the
// directory (the README, the checksum file itself) is not hashed.
const INSTALLER_SUFFIXES = [
  '.deb',
  '.rpm',
  '.AppImage',
  '.pkg.tar.zst',
  '.exe',
  '.msi',
  '.dmg',
  '.app.zip',
  '.app.tar.gz',
]

function sha256(file) {
  return new Promise((resolvePromise, reject) => {
    const hash = createHash('sha256')
    createReadStream(file)
      .on('data', (chunk) => hash.update(chunk))
      .on('error', reject)
      .on('end', () => resolvePromise(hash.digest('hex')))
  })
}

function installersIn(dir) {
  return readdirSync(dir)
    .map((entry) => join(dir, entry))
    .filter((file) => {
      if (!statSync(file).isFile()) return false
      const name = basename(file)
      return INSTALLER_SUFFIXES.some((suffix) => name.endsWith(suffix))
    })
    .sort()
}

async function write(dir, outFile) {
  const files = installersIn(dir)
  if (!files.length) {
    console.error(`no installers found in ${dir}`)
    process.exit(1)
  }
  const lines = []
  for (const file of files) {
    const digest = await sha256(file)
    lines.push(`${digest}  ${basename(file)}`)
  }
  writeFileSync(outFile, lines.join('\n') + '\n')
  console.log(`wrote ${outFile}`)
  for (const line of lines) console.log(`  ${line}`)
}

async function verify(dir, checksumFile) {
  const lines = readFileSync(checksumFile, 'utf8')
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)

  if (!lines.length) {
    console.error(`${checksumFile} is empty`)
    process.exit(1)
  }

  let failed = 0
  for (const line of lines) {
    const match = line.match(/^([0-9a-f]{64})\s+(.+)$/)
    if (!match) {
      console.error(`MALFORMED  ${line}`)
      failed++
      continue
    }
    const [, expected, name] = match
    const file = join(dir, name)
    if (!existsSync(file)) {
      console.error(`MISSING    ${name}`)
      failed++
      continue
    }
    const actual = await sha256(file)
    if (actual !== expected) {
      console.error(`MISMATCH   ${name}`)
      console.error(`  expected ${expected}`)
      console.error(`  actual   ${actual}`)
      failed++
    } else {
      console.log(`OK         ${name}`)
    }
  }

  if (failed) {
    console.error(`\n${failed} of ${lines.length} checksums failed`)
    process.exit(1)
  }
  console.log(`\nall ${lines.length} checksums verified`)
}

const args = process.argv.slice(2)
const verifyMode = args.includes('--verify')
const positional = args.filter((arg) => arg !== '--verify')

if (positional.length < 2) {
  console.error('usage: write-checksums.mjs [--verify] <dir> <file>')
  process.exit(2)
}

const dir = resolve(positional[0])
const file = resolve(positional[1])

if (!existsSync(dir)) {
  console.error(`directory not found: ${dir}`)
  process.exit(1)
}

if (verifyMode) await verify(dir, file)
else await write(dir, file)
