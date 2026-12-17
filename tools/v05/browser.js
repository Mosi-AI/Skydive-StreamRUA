// Run with Node, an isolated Playwright launcher, an optional port and a new QA directory.
// No remote resources or new simulation sessions are needed.
const assert = require('node:assert/strict')
const {mkdir} = require('node:fs/promises')
const {resolve, join} = require('node:path')
const {pathToFileURL} = require('node:url')

async function audit(browser, port, output) {
  const host = 'http://127.0.0.1:' + port
  const context = await browser.newContext({viewport: {width:1440,height:960}, locale:'zh-CN'})
  const page = await context.newPage()
  const faults = []
  page.on('pageerror', e => faults.push(e.message))
  page.on('response', r => {if (r.status()>=400) faults.push(r.url())})
  page.on('console', m => {if (m.type()==='error') faults.push(m.text())})
  await page.route('**/*', route => {
    const target = route.request().url()
    if (new URL(target).origin === host || target.startsWith('data:')) return route.continue()
    faults.push(target)
    return route.abort()
  })
  const report = {}
  const capture = async label => {
    await page.evaluate(() => document.fonts.ready)
    await page.waitForFunction(() => [...document.images].every(i => !i.src || i.naturalWidth > 0))
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
    assert.ok(overflow<=1, label+' overflows by '+overflow+'px')
    if (output) await page.screenshot({path:join(output,label+'.png'),fullPage:true})
  }
  const checkVideo = async key => {
    await page.waitForFunction(k=> {
      const node = document.querySelector('#video')
      return node.currentSrc.endsWith('/'+k+'.mp4') && node.readyState >= 1 &&
        node.videoWidth === 1920 && node.videoHeight === 1080 &&
        document.querySelector('#notice').hidden && !document.querySelector('#details').hidden
    }, key, {timeout:20000})
  }
  const pause = async () => {
    await page.evaluate(() => document.querySelector('#video').pause())
  }
  const position = async t => {
    await page.evaluate(value => {
      const input=document.querySelector('#scrub')
      input.value=value
      input.dispatchEvent(new Event('input'))
    }, t)
    await page.waitForFunction(() => !document.querySelector('#video').seeking)
  }
  const read = key => page.locator('#'+key).innerText()
  await page.goto(host+'/', {waitUntil:'networkidle'})
  const catalog = await page.evaluate(() => fetch('v05/catalog.json').then(r => r.json()))
  await checkVideo(catalog.film?'trailer':catalog.available[0])
  await capture('home')
  if (catalog.film) {
    assert.equal(await page.locator('#lab').isVisible(),false)
    await page.click('#start')
    await page.waitForFunction(() => document.querySelector('#video').currentTime>.2)
    await pause()
  }
  const origins = []
  for (const id of catalog.available) {
    await page.click('[data-id="'+id+'"]')
    await checkVideo(id)
    const record = await page.evaluate(s => fetch('v05/trace/'+s+'.json').then(r => r.json()),id)
    origins.push(record.speech[1].onset)
    assert.equal(await page.locator('#lab').isVisible(),true)
    await capture(id+'-cover')
    await page.click('#start')
    await page.waitForFunction(() => document.querySelector('#video').currentTime>.12)
    await pause()
    await position(.502)
    await page.click('#next')
    await page.waitForFunction(() => !document.querySelector('#video').seeking)
    assert.ok((await read('frame')).startsWith('0016'))
    await page.click('#prev')
    assert.ok((await read('frame')).startsWith('0015'))
    await page.click('#highlights')
    assert.equal(await page.locator('#cut-label').isVisible(),true)
    await pause()
    const event = record.events.find(e => e.type === 'interrupt')
    if(event && event.at + .12 < record.speech[event.v-1].final){
      await position(event.at + .12)
      assert.ok((await read('drive')).includes(event.line),id+' interrupted command')
      assert.equal(await read('owner'),'已中断')
      assert.equal(await page.locator('#cut-label').isVisible(),false)
    }
    const fault = record.events.find(e => e.type === 'rejected')
    if (fault) {
      await position(fault.at+.08)
      assert.equal(await read('owner'),'无效行已拒绝')
    }
    const action = record.actions.find(e => e.first > record.speech[1].final)
    const mid = (action.first + action.end)/2
    await position(mid)
    const job = record.requests.findLast(q => q.sent<=mid)
    assert.equal(await read('drive'),action.line)
    const word = job.parts.filter(p=>p[0]<=mid).map(p=>p[1]).join('')
    if (word) assert.equal((await read('tokens')).trim(),word.trim())
    const prompt = await page.locator('#prompt').textContent()
    assert.equal(prompt,job.prompt)
    assert.equal(await page.locator('#rgb').evaluate(im=>im.naturalWidth),record.sheet.cols*record.sheet.width)
    report[id]={duration:record.duration, step:job.step, drive:action.line}
    await capture(id+'-drive')
    await page.setViewportSize({width:390,height:844})
    await capture(id+'-mobile')
    await page.click('#lang')
    await capture(id+'-en')
    await page.setViewportSize({width:320,height:680})
    await capture(id+'-small')
    await page.click('#lang')
    await page.setViewportSize({width:1440,height:960})
    const timing = page.locator('details').filter({has:page.locator('#milestones')})
    await timing.locator('summary').click()
    assert.equal(await timing.locator('.moments').count(),record.speech.length)
    await timing.locator('.moments').nth(1).locator('button').last().click()
    await page.waitForFunction(() => !document.querySelector('#video').seeking)
    const corrected = record.speech[1].final + (id==='twin'?record.physics.edit.turn_after_final_ms:record.timing[1].final_to_physics_ms)/1000
    const pos = await page.locator('#video').evaluate(v=>v.currentTime)
    assert.ok(pos>=corrected-.0001 && pos<=corrected+.034)
    await capture(id+'-timing')
    await timing.locator('summary').click()
  }
  if (catalog.available.length>1) {
    await page.click('#sync')
    await page.waitForFunction(n=>{
      const vids = [...document.querySelectorAll('#screens video')]
      return vids.length===n && vids.every(v=>v.readyState>=2&&!v.seeking)
    },origins.length)
    await page.click('#multi')
    await page.waitForFunction(()=>parseFloat(document.querySelector('#offset').textContent) > .2,null,{timeout:14000})
    await page.locator('#screens button').last().click()
    await page.waitForTimeout(350)
    await page.click('#multi')
    const reads=await page.locator('#screens video').evaluateAll(nodes=>nodes.map(v=>[v.currentTime,v.muted]))
    assert.equal(reads.filter(row=>!row[1]).length,1)
    assert.equal(reads.at(-1)[1],false)
    const clocks=reads.map(([t],i)=>t-origins[i])
    report.sync_skew_ms=1000*(Math.max(...clocks)-Math.min(...clocks))
    assert.ok(report.sync_skew_ms<140, JSON.stringify(clocks))
    await capture('sync')
    await page.setViewportSize({width:390,height:844})
    await capture('sync-mobile')
    await page.click('#close')
    await page.waitForFunction(()=>!document.querySelector('#screens video'))
  }
  if (catalog.available.includes('twin')) {
    await page.goto(host+'/?t=64.9&lang=en#twin',{waitUntil:'networkidle'})
    await checkVideo('twin')
    await page.waitForFunction(()=>document.querySelector('#video').readyState>=2)
    assert.match(await read('drive'),/^MOVE6 R /)
    assert.ok(Math.abs(await page.locator('#video').evaluate(v=>v.currentTime)-64.9)<.01)
    await capture('link')
  }
  assert.deepEqual(faults,[])
  console.log(JSON.stringify(report))
}

async function main(){
  const [, ,path, port='8135',output] = process.argv
  assert.ok(path, 'Pass a launcher module exporting launch()')
  assert.ok(/^\d+$/.test(port) && +port<=65535)
  if (output) await mkdir(output)
  const {launch} = await import(pathToFileURL(resolve(path)))
  const browser = await launch()
  try { await audit(browser,port,output) }
  finally { await browser.close() }
}
main().catch(e=>{console.error(e);process.exitCode=1})
