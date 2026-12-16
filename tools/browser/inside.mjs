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
  const fit=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
  let plan
  for(const lang of ['zh','en']){
    const url=new URL('inside.html?lang='+lang+'#c',base)
    await page.goto(url.href,{waitUntil:'domcontentloaded'})
    await page.waitForFunction(()=>document.documentElement.dataset.ready&&document.querySelector('video').readyState>=2)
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
    for (const name of ['D05-2','D05-1','D07-2','D08-3','D08-2']){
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
    for(const id of ['lanes','burst','voice']){
      await page.locator('button[data-diagram="'+id+'"]').click()
      assert.equal(await page.locator('#still').evaluate(async im=>{await im.decode();return im.naturalWidth}),1920)
    }
    for(const width of [1100,768,390,320]){
      await page.setViewportSize({width,height:812})
      await fit()
      if(width===390&&out)await snap(lang+'-phone')
    }
    await page.setViewportSize({width:1440,height:1000})
    console.log(lang,'11 chapters, three diagrams, five requests and mobile layout verified')
  }
  assert.deepEqual(errors,[])
}finally{await browser.close()}
