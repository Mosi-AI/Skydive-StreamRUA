// Inspect the images, prompts, model replies and controls presented in the player.
import assert from 'node:assert/strict'
import {launch} from './launch.mjs'

const base=new URL(process.argv[2]||'http://127.0.0.1:8080/')
assert.ok(['127.0.0.1','localhost'].includes(base.hostname))
const data=async file=>{
  const r=await fetch(new URL('data/camera/'+file+'.json',base))
  assert.ok(r.ok,file)
  return r.json()
}
const browser=await launch()
try{
  const errors=[]
  const page=await browser.newPage({viewport:{width:1366,height:920}})
  page.setDefaultTimeout(15000)
  page.on('pageerror',e=>errors.push(e.message))
  page.on('response',r=>{if(r.status()>=400)errors.push(r.url())})
  await page.route(u=>u.origin!==base.origin,route=>{
    errors.push(route.request().url())
    return route.abort()
  })
  const el=selector=>page.locator(selector)
  const txt=s=>el(s).textContent()
  const click=s=>el(s).click()
  const fit=async()=>assert.ok(await page.evaluate(async()=>{
    await document.fonts.ready
    return document.documentElement.scrollWidth<=innerWidth+1
  }),page.url()+' '+page.viewportSize().width)
  const pixels=s=>el(s).evaluate(async img=>{
    await img.decode()
    const c=document.createElement('canvas')
    c.width=img.naturalWidth
    c.height=img.naturalHeight
    const ctx=c.getContext('2d')
    ctx.drawImage(img,0,0)
    const rgba=ctx.getImageData(0,0,c.width,c.height).data
    const rgb=new Uint8Array(c.width*c.height*3)
    for(let i=0,j=0;i<rgba.length;i+=4){
      rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2]
    }
    const digest=await crypto.subtle.digest('SHA-256',rgb)
    return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')
  })
  const settle=()=>page.waitForFunction(()=>{
    const v=document.querySelector('#film')
    return v.readyState>=2&&!v.seeking&&v.paused&&document.querySelector('#watch').textContent.length>0
  })
  const visit=async (name,point=1,lang='zh')=>{
    await page.goto(new URL('camera.html?lang='+lang+'&recording='+name+'#'+name+'/'+point,base).href)
    await settle()
    assert.ok(await el('#pause').isChecked())
    assert.ok((await el('#trace').getAttribute('href')).endsWith('/'+name+'/trace.json'))
    assert.equal(await el('#notice').isVisible(),false)
    await fit()
  }
  const pressed=()=>el('#pointsBar button').evaluateAll(buttons=>
    buttons.findIndex(b=>b.getAttribute('aria-pressed')==='true')+1)
  const jump=async n=>{
    await el('#pointsBar button').nth(n-1).click()
    await settle()
    assert.equal(await pressed(),n)
  }
  const cases=['rapid','rush','bound','online','fast','single','swap','repeat','return','change','ambiguous','conflict','order','lost','relay','parallel','burst']
  let total=0,points=0
  for(const name of cases){
    const record=await data(name+'/trace')
    const jobs=record.events.filter(e=>e.event==='dispatch')
    await visit(name)
    if(['relay','parallel','burst'].includes(name)){
      await click('#peakButton')
      await settle()
      const report=(await data('overlap'))[name]
      assert.equal(await el('.lane').count(),4)
      assert.equal(await el('.lane[data-state="run"],.lane[data-state="obsolete"]').count(),report.peak.workers.length)
      assert.match(await txt('#stamp'),new RegExp('第 '+report.frame+' 步'))
      for(const row of report.peak.workers){
        const node=el('.lane').nth(row.worker)
        assert.equal(await node.getAttribute('data-seq'),String(row.seq))
        await node.click()
        assert.equal(await el('#calls').inputValue(),String(row.seq))
        assert.ok((await txt('#excerpts')).includes('GPU '+report.cards[row.worker]))
      }
      if(name==='relay'){
        assert.equal(await txt('#line'),'MOVE A 275')
        assert.match(await txt('#joint'),/v4.*v2/)
      }
      assert.equal(await el('.lane-strip').count(),4)
      await fit()
    }
    const dimensions=await el('#film').evaluate(v=>[v.videoWidth,v.videoHeight,v.muted])
    assert.deepEqual(dimensions,[640,480,true])
    assert.equal(await el('#calls option').count(),jobs.length)
    assert.equal(await el('#film').getAttribute('src'),'media/'+record.video)
    for(let n=1;n<=await el('#pointsBar button').count();n++){
      await jump(n)
      const index=Number(await el('#time').inputValue())
      const row=record.steps[index]
      assert.ok(Math.abs((await el('#film').evaluate(v=>v.currentTime))*1000-record.times[index])<1)
      assert.ok((await txt('#stamp')).includes(String(row.step)))
      const handover=record.config.clock==='step'&&record.events.some(e=>e.event==='commit'&&e.after_step===row.step)
      const control=handover?record.steps[index+1].control:row.control
      if(control){
        const drive='env.step(['+control.action.map(x=>x.toFixed(5)).join(', ')+'])'
        assert.ok((await txt('#drive')).includes(drive),name+' '+n+' '+drive)
      }
      points++
    }
    for(const job of jobs){
      await el('#calls').selectOption(String(job.seq))
      assert.equal(await pixels('#actual'),job.rgb,name+' '+job.seq)
      const parts=record.events.filter(e=>e.event==='reply'&&e.seq===job.seq&&['resolve','vision','plan','motion'].includes(e.kind))
      assert.deepEqual(await el('#excerpts code').allTextContents(),parts.map(r=>r.text))
      assert.deepEqual(await el('#excerpts pre').allTextContents(),parts.flatMap(r=>[r.prompt,JSON.stringify(r.ids)]))
      for(const message of job.messages)assert.ok((await txt('#excerpts')).includes(message))
      if(job.task==='check'){
        const permitted=record.config.strategy==='planned'?['resolve','vision']:['vision']
        assert.ok(parts.every(r=>permitted.includes(r.kind)))
        assert.ok(parts.length<=permitted.length)
      }
      total++
    }
    if(name==='rapid'){
      await jump(4)
      assert.equal(await txt('#user'),'换成牛奶。')
      assert.equal(await txt('#line'),'MOVE A 280')
      await jump(6)
      assert.equal(await txt('#user'),'先把手里的放回原处。')
      assert.match(await txt('#joint'),/v3.*v1/)
      await jump(7)
      assert.match(await txt('#intent'),/MOVE G 270/)
      assert.equal(await txt('#line'),'MOVE A 280')
      await jump(9)
      assert.equal(await txt('#line'),'MOVE G 278')
      assert.match(await txt('#armStep'),/169/)
      await page.evaluate(()=>{location.hash='rapid/6'})
      await page.waitForFunction(()=>document.querySelector('#stage').textContent.includes('再次改口'))
      await settle()
      await click('#play')
      await page.waitForFunction(()=>location.hash==='#rapid/7')
      await settle()
      assert.equal(await pressed(),7)
      await click('#jump')
      assert.equal(await el('#calls').inputValue(),String(jobs.find(e=>e.version===2).seq))
    }else if(name==='rush'){
      await jump(4)
      assert.equal(await el('#actual').isVisible(),false)
      assert.match(await txt('#excerpts'),/队列/)
      await jump(5)
      assert.match(await txt('#stage'),/再次改口/)
      await click('#play')
      await page.waitForFunction(()=>location.hash==='#rush/6')
      await settle()
      assert.match(await txt('#stage'),/丢弃旧结果/)
    }else if(name==='order'){
      await jump(9)
      assert.match(await txt('#intent'),/G A.*D A.*240/)
      await jump(16)
      assert.match(await txt('#user'),/最开始要的那盒/)
      assert.match(await txt('#joint'),/v4.*v2/)
      await jump(18)
      assert.match(await txt('#resolved'),/把橙汁放进篮子里/)
      await jump(20)
      assert.match(await txt('#transfer'),/BACK D, SEND G A/)
      await jump(21)
      assert.match(await txt('#armStep'),/436/)
      assert.match(await txt('#joint'),/991 ms/)
    }else if(name==='lost')assert.match(await txt('#joint'),/E.*C.*G/)
    else if(name==='bound')assert.match(await txt('#joint'),/下降/)
    else if(name==='conflict')assert.match(await txt('#joint'),/不一致/)
    else if(name==='ambiguous')assert.match(await txt('#joint'),/BACK C/)
    assert.equal(await el('#notice').isVisible(),false)
    console.log(name,'OK',jobs.length,'requests')
  }
  await visit('rapid',9,'en')
  assert.equal(await txt('#armStep'),'Step 169')
  assert.equal(await el('#shortFilm').getAttribute('href'),'media/camera-live-en.mp4')
  assert.equal(await el('#carryPlot .tline').count(),4)
  assert.equal(await el('#interruptPlot .tline').count(),3)
  assert.match(await txt('#interruptPlot'),/603 ms728 ms6 \/ 6/)
  const study=await data('pairs')
  const large=await data('qa35')
  assert.equal(await el('#sample option').count(),23)
  for(const row of study.samples){
    await el('#sample').selectOption(row.key)
    assert.equal(await pixels('#pairImage'),row.rgb)
    const q4=large.answers.find(q=>q.key===row.key)
    assert.deepEqual(await el('#pairAnswers strong').allTextContents(),[row['4b'].text,row['9b'].text,q4.text])
    assert.ok((await txt('#pairPrompt')).includes(q4.prompt))
    assert.ok((await txt('#pairPrompt')).includes(row.prompt))
  }
  assert.equal(await el('#seed option').count(),7)
  await el('#seed').selectOption('6')
  await el('#drink').selectOption('1')
  assert.ok((await txt('#difference')).includes('mm'))
  assert.equal(await el('#overlay path').count(),4)
  await el('#reveal').uncheck()
  assert.equal(await el('#overlay path').count(),0)
  for(const [lang,w] of [['zh',390],['en',360]]){
    await page.setViewportSize({width:w,height:800})
    await visit('relay','peak',lang)
    assert.ok((await txt('#laneCount')).includes('4 / 4'))
    await fit()
    await visit('rapid',7,lang)
    await el('#excerpts details').first().evaluate(d=>{d.open=true})
    await fit()
    await click('#cases button[data-code="online"]')
    await page.waitForFunction(()=>document.querySelector('#trace').href.endsWith('online/trace.json'))
    await settle()
    await fit()
  }
  await page.setViewportSize({width:1366,height:900})
  await visit('relay','peak')
  assert.equal(await el('#fullChart .stream-track').count(),6)
  assert.equal(await el('#fullChart .stream-track:last-of-type [data-version="3"]').count(),0)
  assert.equal(await el('#fullChart button.now[data-seq]').count(),4)
  assert.equal(await el('#scaleTable .meter').count(),4)
  await page.waitForSelector('#historyTimes strong')
  assert.match(await txt('#historyTimes'),/51\.2\s+→\s+7\.2/)
  assert.match(await txt('#prefillCount'),/1928/)
  assert.equal(await el('#routeRows .routeLine').count(),2)
  assert.match(await txt('#routeNote'),/212/)
  const batches=await Promise.all(['1','4'].map(n=>data('scaling-'+n)))
  for(const mode of ['image','overlap']){
    await el('#trialPhase').selectOption(mode)
    for(let block=1;block<=6;block++){
      await el('#trialPair').selectOption(String(block))
      const lines=el('#scaleSteps .striprow')
      assert.equal(await lines.count(),2)
      for(const [n,batch] of batches.entries()){
        const r=batch.rows.find(r=>r.block===block&&r.variant===mode)
        const last=r.edits.find(e=>e.version===4)
        assert.equal(await lines.nth(n).locator('b').last().textContent(),Math.round(last.start/1e6)+' ms')
        assert.equal(await lines.nth(n).locator('i').count(),4)
      }
    }
  }
  console.log('Matched scaling and route comparisons OK')
  const pacing=await data('pacing'), relay=await data('relay/trace')
  const settleCut=()=>page.waitForFunction(()=>{
    const v=document.querySelector('#cut')
    return v.readyState>=2&&v.paused&&!v.seeking&&document.querySelector('#control').textContent!==''
  })
  await page.goto(new URL('handover.html?lang=zh&pause=1#410',base).href)
  await settleCut()
  await fit()
  assert.equal(await el('#flow .stream-track').count(),6)
  assert.equal(await el('#flow [data-kind="arm"][data-version="3"]').count(),0)
  assert.equal(await el('#flow [data-kind="arm"][data-version="4"]').count(),1)
  assert.ok(await el('#pause').isChecked())
  assert.equal(await el('#chapters button').count(),pacing.cues.length)
  assert.equal(await el('#cut').evaluate(v=>[v.videoWidth,v.videoHeight].join('x')),'1920x1080')
  let inspected=0
  for(const cue of pacing.cues){
    await click('#chapters button[data-key="'+cue.key+'"]')
    await settleCut()
    const f=pacing.frames.find(f=>f.at===cue.at)
    assert.equal(await el('#chapters [aria-current=true]').getAttribute('data-key'),cue.key)
    assert.ok(Math.abs((await el('#cut').evaluate(v=>v.currentTime))*1000-cue.at)<2)
    assert.ok((await txt('#control')).includes('v'+f.arm+'   '+f.move))
    assert.equal(await el('#flow .now[data-kind=arm]').getAttribute('data-version'),String(f.arm))
    assert.ok((await txt('#sourceTime')).includes(f.elapsed.toFixed(3)))
    for(const [i,pair] of f.lanes.entries()){
      const tab=el('#tabs button').nth(i)
      assert.equal(await tab.isDisabled(),!pair)
      if(!pair)continue
      await tab.click()
      const job=relay.events.find(e=>e.seq===pair.seq&&e.event==='dispatch')
      const call=relay.events.find(e=>e.seq===pair.seq&&e.kind===pair.stage)
      assert.ok((await txt('#source')).includes('GPU '+pacing.cards[i].cuda_index))
      assert.equal(await txt('#prompt'),call.prompt)
      assert.equal(await el('#largeImage').isVisible(),pair.stage==='vision')
      if(pair.stage==='vision')assert.equal(await pixels('#actual'),job.rgb)
      const ans=pair.stage==='motion'?
        relay.events.filter(e=>e.seq===pair.seq&&e.kind==='call'&&e.received_ns<=f.ns).map(e=>e.line).join('\n'):
        call.received_ns<=f.ns?call.text:''
      assert.equal(await txt('#answer'),ans||'尚未返回')
      inspected++
    }
  }
  await click('#flow [data-kind=plan][data-seq="15"]')
  await settleCut()
  assert.equal(await txt('#prompt'),relay.events.find(e=>e.seq===15&&e.kind==='plan').prompt)
  assert.equal(await txt('#answer'),'尚未返回')
  await click('#follow')
  assert.equal(await txt('#answer'),'G A')
  await click('#chapters [data-key="line"]')
  await settleCut()
  await el('#speed').selectOption('2')
  const x=()=>el('#flow .flow-cursor').evaluate(c=>parseFloat(c.style.left))
  const before=await x()
  await click('#play')
  await page.waitForFunction(t=>parseFloat(document.querySelector('#flow .flow-cursor').style.left)>t+0.3,before)
  await settleCut()
  assert.equal(await el('#chapters [aria-current=true]').getAttribute('data-key'),'428')
  assert.equal(await el('#control').getAttribute('data-arm'),'4')
  await el('#time').fill(String(pacing.cues.find(c=>c.key==='413').at+3))
  await settleCut()
  assert.equal(await el('#flow button.now[data-seq]').count(),4)
  assert.equal(await el('#control').getAttribute('data-arm'),'2')
  assert.ok((await x())<before)
  // Keep both the recording and the active arm row visible on a laptop.
  const visibleFilm=async()=>assert.ok(await page.evaluate(()=>{
    const rect=s=>document.querySelector(s).getBoundingClientRect()
    return rect('#window').top>=0&&rect('#flow').bottom<=innerHeight&&
      rect('#flow').width>0&&rect('#window').height>0
  }))
  for(const [width,height] of [[1024,600],[1280,720]]){
    await page.setViewportSize({width,height})
    await page.evaluate(()=>window.scrollTo(0,0))
    await fit()
    await visibleFilm()
  }
  const frozen=await el('#cut').evaluate(v=>v.currentTime)
  await click('#max')
  await page.waitForFunction(()=>document.fullscreenElement?.tagName==='MAIN')
  await visibleFilm()
  assert.equal(await el('#flow button.now[data-seq]').count(),4)
  await click('#max')
  await page.waitForFunction(()=>!document.fullscreenElement)
  assert.equal(await el('#cut').evaluate(v=>v.currentTime),frozen)
  const chart=el('#flow .track-data')
  await chart.scrollIntoViewIfNeeded()
  const area=await chart.boundingBox()
  await page.mouse.move(area.x+area.width*.22,area.y+area.height*.9)
  await page.mouse.down()
  await page.mouse.move(area.x+area.width*.74,area.y+area.height*.9,{steps:10})
  await page.mouse.up()
  await settleCut()
  assert.ok(Math.abs(await x()-74)<.5)
  assert.equal(await el('#control').getAttribute('data-arm'),'4')
  console.log('Film clock, selected prompts, seek, auto-pause and active arm checked for',pacing.cues.length,'chapters and',inspected,'I/O pairs')
  for(const [lang,w] of [['zh',390],['en',360]]){
    await page.setViewportSize({width:w,height:820})
    await page.goto(new URL('handover.html?lang='+lang+'#421',base).href)
    await settleCut()
    const instant=await el('#cut').evaluate(v=>v.currentTime)
    for(const zoom of ['models','arm','all']){
      await click('#crop [data-view="'+zoom+'"]')
      assert.equal(await el('#window').getAttribute('data-view'),zoom)
      assert.equal(await el('#cut').evaluate(v=>v.currentTime),instant)
      await fit()
    }
    await el('#fixed').evaluate(d=>{d.open=true})
    assert.equal(await txt('#answer'),'G A')
    assert.equal(await el('#cut').getAttribute('src'),'media/camera-decisions'+(lang==='en'?'-en':'')+'.mp4')
    await fit()
  }
  await page.setViewportSize({width:1366,height:900})
  const orders=[['juicefirst','milkfirst'],['juiceagain','milkagain']]
  const settlePair=()=>page.waitForFunction(()=>{
    // Hash-only navigation can return while the previous two videos are ready.
    const pair=document.querySelector('#pair')
    if(!pair||pair.hidden||pair.getAttribute('aria-busy')!=='false')return false
    const prefix=location.hash.startsWith('#shuffled/')?'juiceagain':'juicefirst'
    const vs=Array.from(pair.querySelectorAll('video'))
    return pair.firstElementChild?.dataset.case===prefix&&vs.length===2&&
      vs.every(v=>v.paused&&!v.seeking&&v.readyState>=2)
  })
  for(const [group,codes] of orders.entries()){
    const traces=await Promise.all(codes.map(code=>data(code+'/trace')))
    await page.goto(new URL('choices.html?lang=zh#'+(group?'shuffled':'original')+'/7',base).href)
    await settlePair()
    await fit()
    if(group===0){
      // Keep the new captures pending across rapid changes of mind.
      let release
      const blocked=new Promise(done=>{release=done})
      const pattern=/(juiceagain|milkagain)\/trace\.json$/
      const downloads=[]
      await page.route(pattern,async route=>{
        downloads.push(route.request().url().split('/').at(-2))
        await blocked
        await route.continue()
      })
      try{
        await click('#shuffled')
        for(const i of [3,1,6])await el('#moments button').nth(i).click()
        assert.equal(await el('#loading').isVisible(),true)
        assert.equal(await el('#pair').isVisible(),false)
        await click('#original')
        await settlePair()
        await click('#shuffled')
        await el('#moments button').first().click()
      }finally{release()}
      await settlePair()
      await page.unroute(pattern)
      assert.deepEqual(downloads.sort(),['juiceagain','milkagain'])
      assert.equal(await txt('[data-case="juiceagain"] .prompts>code:first-of-type'),'C G')
      await click('#original')
      await settlePair()
    }
    for(let n=0;n<8;n++){
      await el('#moments button').nth(n).click()
      await settlePair()
      for(const trace of traces){
        const side='[data-case="'+trace.code+'"]'
        const ver=[1,2,3,4,4,4,4,4][n]
        const job=trace.events.find(e=>e.event==='dispatch'&&e.task==='plan'&&e.version===ver)
        const replies=trace.events.filter(e=>e.seq===job.seq&&[ 'resolve','vision','motion'].includes(e.kind))
        assert.deepEqual(await el(side+' .prompts>code').allTextContents(),replies.map(e=>e.text))
        assert.deepEqual(await el(side+' .prompts>pre').allTextContents(),replies.map(e=>e.prompt))
        if(n===2)assert.equal(await el(side+' .proof img').getAttribute('src'),null)
        else assert.equal(await pixels(side+' .proof img'),job.rgb)
        const step=Number((await txt(side+' .step')).match(/[0-9]+/)[0])
        const index=trace.steps.findIndex(r=>r.step===step)
        assert.ok(index>=0)
        assert.ok(Math.abs((await el(side+' video').evaluate(v=>v.currentTime))*1000-trace.times[index])<1)
        assert.equal(await txt(side+' .move'),trace.steps[index].control.line)
      }
    }
  }
  for(const [lang,w] of [['zh',390],['en',360]]){
    await page.setViewportSize({width:w,height:820})
    await page.goto(new URL('choices.html?lang='+lang+'#shuffled/7',base).href)
    await settlePair()
    await fit()
  }
  console.log('Two histories and two letter assignments, 32 paired decisions OK')
  assert.deepEqual(errors,[])
  console.log('Camera UI verified',cases.length,'recordings',total,'RGB inputs',points,'cues',study.samples.length,'questions')
}finally{await browser.close()}
