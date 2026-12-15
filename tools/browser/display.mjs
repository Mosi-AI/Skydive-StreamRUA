// Receive a finite replay through the ordinary live console. Never send a command.
import {writeFile} from 'node:fs/promises'
import assert from 'node:assert/strict'
import {launch} from './launch.mjs'

const [directory, port, first, last] = process.argv.slice(2)
assert.ok([port, first, last].every(v => /^[0-9]+$/.test(v)))
const browser = await launch()
const errors = []
try {
  const page = await browser.newPage({viewport:{width:1280,height:840},locale:'zh-CN'})
  page.on('pageerror', e => errors.push(e.message))
  await page.goto('http://127.0.0.1:' + port)
  await page.waitForFunction(step => metrics.sync.length >= 3 && metrics.frames.at(-1)?.step === step, +first)
  assert.equal(await page.evaluate(() => document.hidden), false)
  await writeFile(directory + '/ready', browser.version(), {flag:'wx'})
  await page.waitForFunction(step => {
    const f = metrics.frames.at(-1)
    return f?.step === step && f.present > 0
  }, +last, {timeout:90000})
  const recording = await page.evaluate(() => metrics)
  await writeFile(directory + '/metrics.json', JSON.stringify(recording), {flag:'wx'})
  assert.deepEqual(recording.faults, [])
  assert.deepEqual(errors, [])
} finally {
  await browser.close()
}
