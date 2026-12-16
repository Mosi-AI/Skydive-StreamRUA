import assert from 'node:assert/strict'
import {launch} from './launch.mjs'

const [base,out]=process.argv.slice(2)
const browser=await launch()
try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('response',r=>{if(r.status()>399)errors.push(r.url())})
  const p=page.locator('#movie')
  const clock=()=>p.evaluate(v=>v.currentTime)
  const paused=()=>p.evaluate(v=>v.pause())
  const snap=name=>out?page.screenshot({path:out+'/'+name+'.png',fullPage:true}):null
  const board=page.locator('#clockLab')
  async function tick(example,ms){
    await page.goto(new URL('inside.html?lang='+example.lang+'#time/'+example.key+'/'+Math.round(1000*ms),base).href)
    await page.waitForFunction(([key,ms])=>{
      const lab=document.querySelector('#clockLab'),v=document.querySelector('#clockView')
      return lab.dataset.case===key&&v.readyState>=2&&!v.seeking&&Number(document.getElementById('clockRange').value)===ms
    },[example.key,ms])
    const cam=example.data.cameras.findLast(c=>c.at<=ms)
    const step=example.data.controls.findLast(s=>s.at<=ms)
    assert.equal(await board.getAttribute('data-control'),String(step.step))
    assert.equal(await board.getAttribute('data-owner'),String(step.owner))
    const el=page.locator('#clockView')
    assert.equal(await el.getAttribute('data-step'),String(cam.step))
    assert.ok(Math.abs((await el.evaluate(v=>v.currentTime))*1000-cam.pts-1)<.01)
  }
  const fit=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
  let plan
  for(const lang of ['zh','en']){
    const url=new URL('inside.html?lang='+lang+'#c',base)
    await page.goto(url.href,{waitUntil:'domcontentloaded'})
    await page.waitForFunction(()=>document.documentElement.dataset.ready&&document.querySelector('video').readyState>=2)
    assert.equal(await page.locator('#home').getAttribute('href'),'reference.html?lang='+lang)
    assert.ok((await page.locator('#inspect').getAttribute('href')).startsWith('reference.html?lang='+lang+'#action/'))
    plan=await page.evaluate(async()=>(await fetch('data/inside.json')).json())
    assert.equal(await page.locator('#chapters button').count(),11)
    assert.equal(await page.locator('#pictures img').count(),3)
    assert.equal(await page.locator('#speech button').count(),plan.cues.length)
    assert.equal(await p.evaluate(v=>v.videoWidth),1920)
    assert.ok(Math.abs((await clock())-plan.chapters[2].start/1000)<.1)
    assert.ok(Math.abs(await p.evaluate(v=>v.duration)-plan.duration_ms/1000)<.15)
    await fit()
    if(out)await snap(lang+'-desktop')
    for(const key of ['b5','e2','e4c','f','j4']){
      await page.locator('button[data-seek="'+key+'"]').click()
      const start=[...plan.chapters,...plan.cues].find(e=>e.key===key).start
      await page.waitForFunction(m=>{
        const v=document.querySelector('video')
        return v.readyState>=2&&!v.seeking&&!v.paused&&v.currentTime*1000>=m+50&&v.currentTime*1000<m+3000
      },start)
      await paused()
      const tab={b5:'vision',e2:'motion',e4c:'result',f:'result',j4:'vision'}[key]
      assert.equal(await page.locator('[data-view][aria-pressed=true]').getAttribute('data-view'),tab)
    }
    for (const name of ['D05-2','D05-1','D07-1','D07-2','D08-1','D08-3','D08-2']){
      const [key,v]=name.split('-')
      await page.selectOption('#request',name)
      await page.locator('#pictures img').evaluateAll(imgs=>Promise.all(imgs.map(i=>i.decode())))
      const raw=await page.evaluate(([key,v])=>window.DECISIONS.episodes[key].commands.find(c=>c.version===+v),[key,v])
      for(const [tab,expected] of Object.entries({vision:raw.prompt,motion:raw.program.prompt,result:raw.program.text})){
        await page.locator('[data-view="'+tab+'"]').click()
        assert.equal(await page.locator('#prompt').textContent(),expected)
      }
    }
    assert.equal(await page.locator('#follow').getAttribute('aria-pressed'),'false')
    await page.locator('#follow').click()
    assert.equal(await page.locator('#request').inputValue(),'D07-2')
    await page.locator('#originalChart summary').click()
    for(const id of ['lanes','burst','voice']){
      await page.locator('button[data-diagram="'+id+'"]').click()
      await page.locator('#still').scrollIntoViewIfNeeded()
      assert.equal(await page.locator('#still').evaluate(async im=>{await im.decode();return im.naturalWidth}),1920)
    }
    for(const width of [1100,768,390,320]){
      await page.setViewportSize({width,height:812})
      await fit()
      if(width===390&&out)await snap(lang+'-phone')
    }
    await page.setViewportSize({width:1440,height:1000})
    const detail=await page.evaluate(async()=>(await fetch('data/handover.json')).json())
    for(const key of ['D05','D08','D07']){
      const lane=plan.lanes[key]
      const example={lang,key,data:detail[key]}
      const program=example.data.program.at(-1)
      for(const t of [0,program.first,lane.check,lane.pivot]){
        await tick(example,t)
        assert.equal(await board.getAttribute('data-owner'),String(t<lane.pivot?1:lane.task.version))
        const text=await page.locator('#tokenCount').textContent()
        const current=example.data.program.findLast(p=>lane.requests[p.v-1].t<=t)
        assert.equal(text,current.at.filter(a=>a<=t).length+' / '+current.at.length+' tokens')
        const owner=await board.getAttribute('data-owner')
        const step=Number(await board.getAttribute('data-control'))
        const hash=await page.locator('#clockInspect').evaluate(a=>a.hash)
        assert.equal(hash,'#action/'+key+'/'+owner+'/1/'+step)
      }
      await page.locator('#clockPrev').click()
      assert.equal(await board.getAttribute('data-owner'),'1')
      await page.locator('#clockNext').click()
      assert.equal(await board.getAttribute('data-control'),String(lane.step))
      await page.locator('#kinematics summary').click()
      const xyz=example.data.controls.find(c=>c.step===lane.step).pose.map(x=>(x*1000).toFixed(3)).join('   ')
      await page.waitForFunction(value=>document.querySelector('#pointXYZ').textContent===value,xyz)
      await page.locator('#kinematics summary').click()
      if(key==='D08'){
        await page.locator('#timepoints button[data-ms="664.311"]').click()
        assert.equal(await board.getAttribute('data-owner'),'1')
        assert.equal(await board.getAttribute('data-request'),'3')
        assert.match(await page.locator('#conflict').textContent(),/664.311/)
        await page.locator('#oldPrompt').click()
        assert.equal(await page.locator('#request').inputValue(),'D08-2')
      }
      if(key==='D05'){
        await page.locator('#clockLink').click()
        assert.match(page.url(),/#time\/D05\/471153$/)
        await page.locator('#clockPlay').click()
        await page.waitForFunction(()=>Number(document.querySelector('#clockRange').value)>510)
        await page.locator('#clockPlay').click()
        assert.match(await page.locator('#clockOwner').textContent(),/v2/)
      }
    }
    console.log(lang,'11 chapters, three interactive timelines, seven requests and mobile layout verified')
  }
  assert.deepEqual(errors,[])
}finally{await browser.close()}
