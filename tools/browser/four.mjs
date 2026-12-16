// Check the visible request and controller at both sides of an actual handover.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {launch} from './launch.mjs'

const base=new URL(process.argv[2]||'http://127.0.0.1:8080/')
assert.ok(['localhost','127.0.0.1'].includes(base.hostname))
const root=fileURLToPath(new URL('../../',import.meta.url))
const data=JSON.parse(readFileSync(join(root,'docs/data/four.json')))
const byId=(name,seq)=>data.episodes[name].requests.find(r=>r.seq===seq)
const browser=await launch()
try{
  const page=await browser.newPage({viewport:{width:1366,height:900}})
  page.setDefaultTimeout(12000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('response',r=>{if(r.status()>=400)errors.push(r.url())})
  await page.route(u=>u.origin!==base.origin,route=>{
    errors.push(route.request().url())
    return route.abort()
  })
  const el=s=>page.locator(s)
  const text=s=>el(s).textContent()
  const click=s=>el(s).click()
  const fit=async()=>assert.ok(await page.evaluate(async()=>{
    await document.fonts.ready
    return document.documentElement.scrollWidth<=innerWidth+1
  }),page.url()+' at '+page.viewportSize().width)
  const settle=()=>page.waitForFunction(()=>{
    const v=document.querySelector('#movie')
    return v.readyState>=2&&!v.seeking&&v.paused
  })
  async function inspect(name,seq){
    const q=byId(name,seq)
    assert.equal(await el('#request').inputValue(),String(seq))
    assert.equal(await text('#visionPrompt'),q.vision)
    const pictures=await el('.rq-pictures img').evaluateAll(images=>Promise.all(images.map(async i=>{
      await i.decode()
      return [i.dataset.rgb,i.naturalWidth,i.naturalHeight]
    })))
    assert.deepEqual(pictures,q.pixels.map((h,j)=>[h,j?128:640,j?192:480]))
    if(q.motion){
      assert.equal(await text('#motionPrompt'),q.motion)
      assert.equal(await text('#programText'),q.text)
    }else{
      assert.equal(await el('#motionPrompt,#programText').count(),0)
      assert.ok(await el('.rq-review').isVisible())
    }
    if(q.discard)assert.ok((await text('.rq-head')).includes(q.discard))
    if(q.first)assert.ok((await text('.rq-head span')).includes(String(q.first)))
  }
  async function visit(hash,file='decisions'){
    await page.goto(new URL('four.html?lang=zh&pause=1#'+hash,base).href)
    await page.waitForFunction(file=>document.querySelector('#movie').src.endsWith('/'+file+'.mp4'),file)
    await settle()
    assert.deepEqual(await el('#movie').evaluate(v=>[v.videoWidth,v.videoHeight,v.muted]),[1920,1080,true])
  }
  async function checkStep(n){
    await settle()
    const row=data.episodes.D02.steps[n-13]
    assert.equal(await text('#stepNum'),'#'+n)
    assert.equal(await text('code.current-command'),row[6])
    assert.match(await text('#spaceBody'),/XY\s+[-\d]+\s+[-\d]+.*Z\s+237/)
    assert.deepEqual(JSON.parse(await text('.drive details pre')).env_step,row[5])
    assert.deepEqual(await el('.controls7 code').allTextContents(),row[5].map(x=>x.toFixed(4)))
    assert.ok(page.url().endsWith('#D02/step/'+n))
  }

  await visit('D02/cue/6')
  assert.equal(await el('#home').getAttribute('href'),'reference.html?lang=zh')
  assert.equal(await el('#cueList option').count(),18)
  assert.equal(await el('#cueList').inputValue(),'5')
  assert.ok(await el('#autoCue').isChecked())
  await click('#cueNext')
  await settle()
  assert.equal(await el('#cueList').inputValue(),'6')
  await click('#play')
  await page.waitForFunction(()=>location.hash==='#D02/cue/8')
  await settle()
  assert.equal(await el('#cueList').inputValue(),'7')
  const frame=data.episodes.D02.frames.findIndex(row=>row[0]===data.pacing.cues[7].at)
  assert.ok(Math.abs(await el('#movie').evaluate(v=>1000*v.currentTime)-data.pacing.times[frame])<10)
  for(const [worker,seq] of data.episodes.D02.frames[frame].slice(4).entries()){
    await click('.worker[data-w="'+worker+'"]')
    assert.ok(page.url().endsWith('#D02/'+seq))
    await inspect('D02',seq)
  }
  await visit('D02/7')
  await inspect('D02',7)
  await fit()
  const download=await el('#json').evaluate(async a=>(await fetch(a.href)).json())
  const q=byId('D02',7)
  assert.deepEqual(download,{...q,image_files:q.pixels.map(h=>data.images[h].path)})
  assert.equal(await text('#visionPrompt .source-user'),'换成牛奶。')
  assert.match(await text('#motionUser .source-sim'),/Carton 1 XY = -125 -239/)
  assert.match(await text('#motionUser .source-goal'),/Put carton 1 in the basket/)
  await el('.rq-check input').check()
  assert.equal(await el('.roi:visible').count(),2)
  await visit('D02/8')
  await inspect('D02',8)
  assert.match(await text('.rq-review .rq-choice'),/牛奶.*47/)
  await visit('D02/step/42')
  await checkStep(42)
  await click('#prev')
  await checkStep(41)
  await click('#next')
  await checkStep(42)
  assert.deepEqual(await el('.space-pair dt').allTextContents(),['G X Y Z','C','O','E'])
  await click('#mode')
  await settle()
  assert.ok((await el('#movie').getAttribute('src')).endsWith('four-D02.mp4'))
  assert.equal(await text('#stepNum'),'#42')
  await visit('D05/29','four-D05')
  await inspect('D05',29)
  assert.match(await text('#motionUser'),/holding carton 2/)
  await visit('D08/6','four-D08')
  await inspect('D08',6)
  assert.match(await text('.rq-head'),/stale_version/)
  await page.selectOption('#request','7')
  await inspect('D08',7)
  console.log('Verified four workers, guided and real time views, automatic pause, swap, late reply and handover')

  await visit('D02/cue/10')
  for(const width of [375,320]){
    await page.setViewportSize({width,height:812})
    for(const lang of ['zh-CN','en']){
      assert.equal(await el('html').getAttribute('lang'),lang)
      assert.ok(await el('#readCue').isVisible())
      await click('#openRequest')
      await inspect('D02',8)
      await fit()
      await click('#openAction')
      await fit()
      await click('#language')
    }
  }
  console.log('Verified bilingual decision, review and action views at 375 and 320 px')

  // Exercise the actual HTML generator. This CI job has Python but no model or sim packages.
  const render=config=>execFileSync('python3',['-B','-c',
    'import json,sys; from streamrua.input_viewer import html; sys.stdout.buffer.write(html(**json.load(sys.stdin)))'
  ],{cwd:root,input:JSON.stringify(config),maxBuffer:8*1024*1024})
  const requests=[7,8].map(seq=>{
    const q=byId('D02',seq)
    const images=q.pixels.map(h=>readFileSync(join(root,'docs',data.images[h].path)).toString('base64'))
    return {...q,images}
  })
  const offline=render({report:{model:data.model,requests}})
  const privatePage=new URL('inputs',base)
  const key='local-test'
  const live=render({key})
  let connected=false,reads=0
  await page.route('**/*',route=>{
    const r=route.request()
    if(r.url()===privatePage.href)return route.fulfill({
      body:connected?live:offline,contentType:'text/html; charset=utf-8'
    })
    if(connected&&r.headers()['x-streamrua']===key&&r.url().startsWith(privatePage.href+'/')){
      const suffix=new URL(r.url()).pathname.split('/').at(-1)
      if(suffix==='list')return route.fulfill({json:{model:data.model,requests:[{seq:7,first:42}]}})
      if(suffix==='7'){
        reads++
        // The list supplies the disposition separately from the cached, immutable request.
        return route.fulfill({json:{...requests[0],first:undefined}})
      }
    }
    errors.push('Unexpected request '+r.url())
    return route.abort()
  })
  await page.goto(privatePage.href)
  await inspect('D02',7)
  await el('#reviews').check()
  await page.selectOption('#request','8')
  await inspect('D02',8)
  await fit()
  connected=true
  await page.reload()
  await el('#motionPrompt').waitFor()
  await inspect('D02',7)
  assert.ok(await el('#follow').isChecked())
  assert.equal(reads,1)
  assert.deepEqual(errors,[])
  console.log('Verified self-contained private export and authenticated console viewer')
}finally{await browser.close()}
