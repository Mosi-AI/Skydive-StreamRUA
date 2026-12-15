// Browser-only contention tests with stub HTTP replies. These are unit tests,
// never tasks, frames, robot actions, latency observations or model results.
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {launch} from './launch.mjs'

const folder=process.argv[2] || fileURLToPath(new URL('../../',import.meta.url))
const pageHTML=await readFile(resolve(folder,'streamrua/live.html'),'utf8')
const browser=await launch()
const page=await browser.newPage({viewport:{width:390,height:844},locale:'zh-CN'})
const submitted=[],audio=[],errors=[]
let ready
const firstAck=new Promise(resolve=>{ready=resolve})
let releasePause
const pauseRace=new Promise(resolve=>{releasePause=resolve})
const state={
  active:1,requested:1,ready:true,can_send:true,step:60,phase:'approach',
  mode:'event-1',target:'orange_juice_1',commands:[],checkpoint:'Fast-RUA-Qwen4-35B-A3B-SFT'
}
page.setDefaultTimeout(6000)
page.on('pageerror',e=>errors.push(e.message))
await page.addInitScript(()=>{
  window.permissions=[]
  window.stopped=[]
  Object.defineProperty(navigator,'mediaDevices',{value:{
    getUserMedia:constraints=>new Promise((resolve,reject)=>{
      const n=permissions.length
      permissions.push({
        constraints,
        grant:()=>resolve({getTracks:()=>[{stop:()=>stopped.push(n)}]}),
        deny:()=>reject(Error('Permission refused'))
      })
    })
  }})
})
await page.route('**/*',async route=>{
  const request=route.request(),url=new URL(request.url())
  if(url.origin!=='http://127.0.0.1:8765')return route.abort()
  if(url.pathname==='/')return route.fulfill({body:pageHTML,contentType:'text/html; charset=utf-8'})
  if(url.pathname==='/fonts/SkydiveHan.ttf')return route.fulfill({path:resolve(folder,'docs/fonts/SkydiveHan.ttf'),contentType:'font/ttf'})
  if(url.pathname==='/state')return route.fulfill({json:{...state,clock_ns:1000}})
  if(url.pathname==='/frames')return route.fulfill({body:Buffer.alloc(0)})
  if(url.pathname.startsWith('/voice/')){
    const h=request.headers()
    audio.push([url.pathname,h['x-utterance'],h['x-request-version']])
    return route.fulfill({json:{}})
  }
  if(url.pathname==='/command'){
    const body=request.postDataJSON()
    submitted.push(body)
    const version=++state.requested
    state.commands.push({...body,version})
    if(body.control==='pause')Object.assign(state,{pausing:true,can_send:false})
    if(version===2)await firstAck
    if(version===4)await pauseRace
    return route.fulfill({json:{version}})
  }
  return route.abort()
})
const text=async value=>{
  await page.fill('#instruction',value)
  await page.press('#instruction','Enter')
}
try{
  await page.goto('http://127.0.0.1:8765/')
  assert.equal(await page.evaluate(async()=> (await document.fonts.load('15px "Skydive Han"','牛奶')).length),1)
  await page.waitForFunction(()=>!document.getElementById('submit').disabled)
  const measured=await page.evaluate(()=>{
    const current={active:3,requested:5,begin_ns:5000e6,seen:5110,present:5120}
    const first={active:3,requested:3,seen:4700,present:4720}
    const clock={at:4000,after:4002,server:4101}
    const edits=[{version:3,at:4100},{version:4,at:4350},{version:5,at:4900}]
    const spoken=[{version:3,end:4010,cancelled:false},{version:3,end:4500,cancelled:true}]
    return [
      feedbackMs(current,first,clock,edits,[]),
      feedbackMs(current,first,null,[],spoken),
      feedbackMs(current,{...first,active:4},clock,edits,spoken),
      feedbackMs(current,first,clock,[{version:3,at:4810}],[]),
      feedbackMs(current,first,clock,[],spoken.slice(1)),
      feedbackMs({...current,present:undefined},first,clock,edits,[]),
    ]
  })
  assert.deepEqual(measured,[
    {version:3,source:'submit',elapsed:620,age:220},
    {version:3,source:'release',elapsed:710},
    {age:220},{age:220},{age:220},{},
  ])
  await page.click('#config')
  await page.check('#telemetry')
  await page.click('#close')
  assert.ok(await page.isVisible('#display'))
  assert.match(await page.textContent('#versions'),/v1/)
  assert.equal(await page.textContent('#latency'),'')
  assert.match(await page.textContent('#model'),/35B/)
  await page.click('#model')
  assert.match(await page.textContent('#wireList'),/还没有接管机械臂的指令/)
  state.program={seq:5,lines:['G 150 30 237','G 150 30 100'],applied:0,complete:false,frozen:false}
  await page.waitForSelector('#wireList [aria-current=step]')
  assert.equal(await page.textContent('#wireList [aria-current=step]'),'G 150 30 237')
  state.program.lines.push('C','G 150 30 286')
  state.program.applied=2
  await page.waitForFunction(()=>document.querySelector('#wireList [aria-current]')?.textContent==='C')
  assert.equal(await page.locator('#wireList li').count(),4)
  state.program.frozen=true
  await text('换成牛奶')
  await page.waitForFunction(()=>document.getElementById('wireStatus').textContent.includes('等待 v2'))
  assert.equal(await page.textContent('#wireList [aria-current=step]'),'C')
  await text('还是牛奶')
  await text('改回橙汁')
  await page.fill('#instruction','还没发出的草稿')
  ready()
  await page.waitForFunction(()=>window.metrics.actions.length===2)
  assert.deepEqual(submitted.map(x=>x.text),['换成牛奶','改回橙汁'])
  assert.deepEqual(submitted.map(x=>x.version),[1,2])
  assert.equal(await page.evaluate(()=>window.metrics.merged),1)
  assert.equal(await page.inputValue('#instruction'),'还没发出的草稿')
  await text('选牛奶')
  await page.waitForFunction(()=>state.requested===4)
  await text('选橙汁')
  await page.keyboard.press('Escape')
  await page.waitForFunction(()=>window.metrics.actions.some(r=>r.version===5))
  releasePause()
  await page.waitForFunction(()=>window.metrics.actions.length===4)
  assert.equal(submitted.at(-1).control,'pause')
  assert.equal(await page.evaluate(()=>state.requested),5)
  await page.waitForFunction(()=>state.pausing)
  assert.equal(await page.textContent('#state'),'正在暂停…')
  assert.ok(await page.isDisabled('#stop'))
  assert.ok(await page.isDisabled('#submit'))
  await page.keyboard.press('Escape')
  await page.evaluate(()=>document.getElementById('form').requestSubmit())
  assert.equal(await page.evaluate(()=>pausing||busy),false)
  assert.equal(submitted.length,4)
  assert.equal(await page.inputValue('#instruction'),'选橙汁')
  for(const width of [320,390,540,620,768,1280]){
    await page.setViewportSize({width,height:800})
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth===innerWidth))
    assert.ok(await page.evaluate(()=>{
      const r=document.getElementById('wire').getBoundingClientRect()
      return r.left>=0 && r.right<=innerWidth && r.bottom<document.getElementById('bar').getBoundingClientRect().top
    }))
  }
  await page.click('#wireClose')
  assert.equal(await page.getAttribute('#model','aria-expanded'),'false')
  assert.equal(await page.locator('#noiseOption').evaluate(el=>el.hidden),true)
  Object.assign(state,{active:5,phase:'paused',pausing:false,can_send:true,voice:true})
  const mic=page.locator('#mic')
  await mic.waitFor({state:'visible'})
  assert.ok(await page.isEnabled('#submit'))
  const press=async()=>{
    await mic.hover()
    await page.mouse.down()
    await page.waitForFunction(()=>document.getElementById('mic').getAttribute('aria-pressed')==='true')
  }
  const settled=()=>page.waitForFunction(()=>!recording)
  await press()
  assert.equal(await page.evaluate(()=>permissions[0].constraints.audio.noiseSuppression),false)
  assert.match(await page.textContent('#state'),/开启麦克风/)
  await page.mouse.up()
  await settled()
  assert.match(await page.textContent('#response'),/请按住/)
  await page.click('#config')
  await page.check('#suppressNoise')
  await page.click('#close')
  await press()
  assert.equal(await page.evaluate(()=>permissions[1].constraints.audio.noiseSuppression),true)
  await page.evaluate(()=>permissions[0].deny())
  assert.equal(await mic.getAttribute('aria-pressed'),'true')
  await page.evaluate(()=>window.dispatchEvent(new Event('blur')))
  await page.mouse.up()
  await settled()
  await mic.focus()
  await page.keyboard.down('Space')
  await page.waitForFunction(()=>permissions.length===3)
  await page.evaluate(()=>permissions[1].grant())
  assert.deepEqual(await page.evaluate(()=>stopped),[1])
  assert.equal(await mic.getAttribute('aria-pressed'),'true')
  await page.keyboard.up('Space')
  await settled()
  await press()
  await text('先换成牛奶')
  await page.mouse.up()
  await page.waitForFunction(()=>state.requested===6&&!recording)
  await page.evaluate(()=>{permissions[2].grant();permissions[3].grant()})
  assert.deepEqual(await page.evaluate(()=>stopped),[1,2,3])
  assert.equal(audio.length,8)
  for(let i=0;i<8;i+=2){
    const [,id]=audio[i]
    assert.ok(id)
    assert.deepEqual(audio[i],['/voice/start',id,'5'])
    assert.deepEqual(audio[i+1],['/voice/cancel',id,undefined])
  }
  assert.equal(new Set(audio.map(a=>a[1])).size,4)
  assert.ok(await page.evaluate(()=>metrics.utterances.every(u=>u.cancelled&&!u.firstSample)))
  state.phase='paused'
  state.active=state.requested
  const resume=page.locator('#actions button').first()
  await page.waitForFunction(()=>document.querySelector('#actions button')?.textContent==='继续')
  assert.equal(await resume.getAttribute('title'),'请解除暂停，恢复之前的任务。')
  await resume.click()
  await page.waitForFunction(()=>state.requested===7)
  assert.deepEqual(submitted.at(-1),{text:'请解除暂停，恢复之前的任务。',version:6,control:'text'})
  state.phase='carry'
  state.active=state.requested
  state.held='orange_juice_1'
  state.accepted={tool:'pick_place',target:state.held}
  const labels=expected=>page.waitForFunction(expected=>
    Array.from(document.querySelectorAll('#actions button'),b=>b.textContent).join(',')===expected,expected)
  await labels('放回原位,换成牛奶')
  await page.click('#actions button')
  await labels('放回原位,换成牛奶,橙汁入篮')
  assert.equal(submitted.at(-1).text,'不要放篮子了，把手里这盒放回原位。')
  await page.locator('#actions button').last().click()
  await page.waitForFunction(()=>state.requested===9)
  assert.deepEqual(submitted.at(-1),{text:'还是把手里的橙汁放进篮子。',version:8,control:'text'})
  state.active=state.requested
  state.accepted={tool:'return_then_pick',target:'milk_1'}
  await labels('橙汁入篮,换成牛奶')
  state.held='milk_1'
  await labels('放回原位,换成橙汁')
  state.accepted={tool:'return_held',target:'milk_1'}
  await labels('牛奶入篮,换成橙汁')
  assert.deepEqual(errors,[])
  console.log('Console UI unit checks passed. Stub HTTP only.')
}finally{
  ready();releasePause()
  await browser.close()
}
