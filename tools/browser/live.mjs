// A real browser on loopback. Server and page timestamps stay in separate domains.
import {launch} from './launch.mjs'
import {mkdir, readdir, writeFile} from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'

const [url='http://127.0.0.1:8765/', output='browser-run', test='text'] = process.argv.slice(2)
assert(['127.0.0.1', 'localhost'].includes(new URL(url).hostname))
assert(['text','voice','pause','burst','manual'].includes(test))
const fixture = process.env.STREAMRUA_FIXTURE || fileURLToPath(new URL('../../assets/zh-correction-01.wav', import.meta.url))
const extra = test==='voice' ? ['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',
  '--use-file-for-fake-audio-capture='+resolve(fixture)+'%noloop'] : []
await mkdir(output, {recursive:true})
assert(!(await readdir(output)).some(file=>file==='metrics.json'||file.endsWith('.png')),
  'Use a fresh directory for every browser attempt')
const browser = await launch(extra)
const viewport={width:1280,height:840}
const page=await browser.newPage({viewport,locale:'en-US'})
const errors=[]
page.on('pageerror',e=>errors.push(String(e)))
const capture=process.env.STREAMRUA_SCREENSHOTS==="1"
const snap=name=>capture && page.screenshot({path:output+'/'+name+'.png'})
let driverComplete=false
try {
  await page.addInitScript(()=>{
    if(location.protocol==='http:')localStorage.lang='zh'
    window.keys=[]
    addEventListener('keydown',e=>{
      if(e.key==='Enter' || e.key==='Escape')
        window.keys.push({key:e.key,at:performance.now(),timeStamp:e.timeStamp})
    },true)
  })
  const start = Date.now()
  while(true){
    try{
      const r=await fetch(new URL('/state',url),{signal:AbortSignal.timeout(2000)})
      if(!r.ok)throw Error('No console')
      await r.json()
      break
    }
    catch(e){if(Date.now()-start>120000)throw e; await page.waitForTimeout(500)}
  }
  await page.goto(url,{waitUntil:'domcontentloaded',timeout:5000})
  await page.waitForFunction(()=>!document.querySelector('#submit').disabled && window.metrics.frames.at(-1)?.step>=12,null,{timeout:120000})
  if(capture){
    await snap('ready')
    await page.locator('#config').click()
    await page.selectOption('#language','zh')
    await page.locator('#light').check()
    await snap('preferences')
    await page.locator('#close').click()
    await page.setViewportSize({width:390,height:844})
    await snap('mobile')
    await page.setViewportSize(viewport)
    await page.locator('#config').click()
    await page.locator('#light').uncheck()
    await page.locator('#close').click()
    await page.locator('#collapse').click()
    await page.locator('#reveal').click()
  }
  const send=async text=>{
    const box=page.locator('#instruction')
    await box.fill(text)
    await box.press('Enter')
  }
  const step=n=>page.waitForFunction(i=>window.metrics.frames.at(-1)?.step>=i,n,{timeout:60000})
  await send('把橙汁放进篮子里。')
  await step(37)
  await snap('reaching')
  if(test==='pause'){
    await page.keyboard.press('Escape')
    await page.waitForFunction(()=>window.metrics.frames.at(-1)?.phase==='paused')
    await snap('paused')
    await page.waitForTimeout(1350)
    await send('请解除暂停，恢复之前的任务。')
  }
  if(test==='voice'){
    await step(64)
    const mic=await page.locator('#mic').boundingBox()
    assert(mic)
    await page.mouse.move(mic.x+mic.width/2,mic.y+mic.height/2)
    await page.mouse.down()
    await page.waitForTimeout(2400)
    await snap('listening')
    await page.waitForTimeout(2300)
    await page.mouse.up()
  }else if(test==='burst'){
    // Send three successive edits from the UI. Never use model timing as a trigger.
    await step(83)
    await send('换成牛奶，放进篮子。')
    await page.waitForTimeout(125)
    await send('还是拿橙汁放进篮子。')
    await page.waitForTimeout(125)
    await send('等一下，换成牛奶，把它放进篮子里。')
  }else if(test!=='manual'){
    await step(115)
    await send('等一下，换成牛奶，把它放进篮子里。')
  }
  if(test!=='manual'){
    await page.waitForFunction(()=>window.metrics.frames.at(-1)?.target==='milk_1',null,{timeout:22000})
    await page.waitForTimeout(1200)
    await snap('revised')
  }
  if(capture){
    await page.waitForFunction(()=>state.result || window.metrics.frames.at(-1)?.phase==='carry',null,{timeout:60000})
    if(await page.evaluate(()=>!state.result))await snap('carry')
  }
  await page.waitForFunction(()=>state.result,null,{timeout:60000})
  // The state response can arrive while Chromium is still decoding the tail.
  await page.waitForFunction(()=>{
    const frame=window.metrics.frames.at(-1)
    return frame?.step===state.step && Number.isFinite(frame.present)
  },null,{timeout:8000})
  await snap('done')
  assert.equal(await page.evaluate(()=>state.result),'complete')
  assert.equal(errors.length,0)
  driverComplete=true
} finally {
  const data=await page.evaluate(()=>({keys:window.keys,...window.metrics})).catch(()=>({}))
  const result={browser:browser.version(),test,viewport,...data,errors,driverComplete}
  await writeFile(output+'/metrics.json',JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log(result.browser, data.frames?.length,'frames',data.actions?.length,'actions',errors)
  await browser.close()
}
