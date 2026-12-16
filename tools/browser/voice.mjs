// Local Chromium exercises all seven MP4 choices in both languages.
import assert from 'node:assert/strict'
import {launch} from './launch.mjs'

const url = new URL(process.argv[2] || 'http://127.0.0.1:8080/')
assert.ok(['127.0.0.1','localhost'].includes(url.hostname))
const browser = await launch(['--disable-background-networking','--disable-extensions'])
try {
  const failures=[]
  const page=await browser.newPage({viewport:{width:1440,height:900}})
  page.setDefaultTimeout(13000)
  page.on('pageerror',e=>failures.push(e.message))
  page.on('response',r=>{if(r.status()>=400)failures.push(r.status()+' '+r.url())})
  await page.route(u=>u.origin!==url.origin && ['http:','https:'].includes(u.protocol),route=>{
    failures.push('External request '+route.request().url())
    return route.abort()
  })
  const layout=async (width,height)=>{
    await page.setViewportSize({width,height})
    await page.evaluate(()=>document.fonts.ready)
    const dimensions=await page.evaluate(()=>{
      const overflow=document.documentElement.scrollWidth-innerWidth
      const film=document.querySelector('#film').getBoundingClientRect()
      const transport=document.querySelector('.transport').getBoundingClientRect()
      return {overflow,overlap:film.bottom-transport.top}
    })
    assert.ok(dimensions.overflow<=0 && dimensions.overlap<=1, JSON.stringify({width,dimensions}))
  }
  const waitPlay=()=>page.waitForFunction(()=>{
    const v=document.querySelector('#film')
    return !v.paused && !v.muted && v.currentTime>0.1 && v.readyState>=2
  })
  for (const lang of ['zh','en']){
    await page.goto(new URL('?lang='+lang,url).href)
    await page.waitForFunction(()=>document.querySelector('#film').readyState>=1)
    assert.equal(await page.locator('html').getAttribute('lang'),lang==='en'?'en':'zh-CN')
    for (const [w,h] of [[320,640],[375,812],[430,920],[768,1024],[1024,768],[1440,900]])await layout(w,h)
    await page.click('#begin')
    await waitPlay()
    await page.click('#sound')
    assert.equal(await page.locator('#film').evaluate(v=>v.muted),true)
    await page.click('#sound')
    await page.click('#play')
    await page.waitForFunction(()=>document.querySelector('#film').paused)
    await page.click('#expand')
    await page.waitForFunction(()=>document.fullscreenElement?.id==='player')
    await page.click('#expand')
    await page.waitForFunction(()=>!document.fullscreenElement)
    const episodes=await page.evaluate(()=>window.StreamRUAFilms)
    assert.equal(Object.keys(episodes).length,7)
    for (const [name,d] of Object.entries(episodes)){
      if (d.file.startsWith('bench-')) await page.locator('[data-case="'+name+'"]').click()
      else await page.selectOption('#more',name)
      await waitPlay()
      const src='media/'+d.file+(d.file.startsWith('bench-')?'-'+lang:lang==='en'?'-en':'')+'.mp4'
      assert.equal(await page.locator('#download').getAttribute('href'),src)
      assert.equal(await page.locator('#film').getAttribute('src'),src)
      assert.equal(await page.locator('#next').textContent(),d.action)
      assert.equal(new URL(page.url()).searchParams.get('demo'),name)
      const video=await page.evaluate(async()=>{
        const v=document.querySelector('#film'),img=new Image()
        img.src=v.poster
        await img.decode()
        return [v.videoWidth,v.videoHeight,Math.round(v.duration*1000),img.naturalWidth,v.controls]
      })
      assert.deepEqual(video.slice(0,2),[1920,1320])
      assert.ok(Math.abs(video[2]-d.duration)<=24)
      assert.deepEqual(video.slice(3),[1280,false])
      for (const [jump,start] of [['voice',d.voices[1]-200],['turn',d.at-430],['end',d.duration-3150]]){
        await page.locator('[data-jump="'+jump+'"]').click()
        await page.waitForFunction(expected=>{
          const v=document.querySelector('#film')
          return v.currentTime*1000>=expected-10 && v.currentTime*1000<expected+1600 && !v.seeking && !v.paused
        },start)
      }
      console.log('Played',src,d.steps)
    }
    await page.click('#play')
    await page.locator('#seek').evaluate(input=>{input.value='2.25';input.dispatchEvent(new Event('input'))})
    await page.click('#language')
    await page.waitForFunction(()=>Math.abs(document.querySelector('#film').currentTime-2.25)<.06)
    await page.click('#language')
    await page.waitForFunction(()=>document.querySelector('#film').readyState>=1)
    await page.click('#sync')
    await page.waitForFunction(l=>document.documentElement.lang===l,lang==='en'?'en':'zh-CN')
    assert.equal(new URL(page.url()).pathname,'/bench/showcase/StreamRUA-Sync.html')
  }
  await page.goto(new URL('?lang=en&at=vision#io',url).href)
  await page.waitForURL('**/history.html?lang=en&at=vision#io')
  await page.waitForFunction(()=>document.querySelector('#film').currentSrc.includes('legacy-camera-stream'))
  await page.goto(new URL('?lang=zh#D01',url).href)
  await page.waitForURL('**/reference.html*')
  assert.deepEqual(failures,[])
  console.log('Voice player, layout, captions, chapters, editions, sync and archived links passed')
} finally { await browser.close() }
