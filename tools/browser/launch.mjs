// CPU-only, throwaway Chromium for the local tests on Linux x86-64.
import {execFileSync} from 'node:child_process'
import {mkdtempSync, readFileSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {delimiter, join} from 'node:path'
import {brotliDecompressSync} from 'node:zlib'
import {chromium} from 'playwright-core'

export async function launch(extra = []) {
  // The serverless build extracts into TMPDIR and reuses binaries it finds.
  // Give each invocation a private directory, including on a shared host.
  const scratch = mkdtempSync(join(tmpdir(), 'streamrua-browser-'))
  process.once('exit', () => rmSync(scratch, {recursive:true, force:true}))
  process.env.TMPDIR = scratch
  const {default: packaged} = await import('@sparticuz/chromium')
  const executablePath = await packaged.executablePath()
  // Minimal Ubuntu images may lack NSPR and NSS. Use the copies shipped
  // with the same integrity-locked npm package, without a system install.
  const archive = new URL('../bin/al2023.tar.br', import.meta.resolve('@sparticuz/chromium'))
  execFileSync('tar', ['-xf', '-', '-C', scratch, '--no-same-owner'], {
    input: brotliDecompressSync(readFileSync(archive)),
  })
  const libraries = [join(scratch, 'lib'), process.env.LD_LIBRARY_PATH].filter(Boolean)
  return chromium.launch({
    executablePath, headless:true,
    args:[...packaged.args, '--disable-gpu', '--disable-accelerated-video-decode', ...extra],
    env:{...process.env, CUDA_VISIBLE_DEVICES:'', LD_LIBRARY_PATH:libraries.join(delimiter)},
  })
}
