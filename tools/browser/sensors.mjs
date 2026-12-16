// Exercise the loopback camera console. The speech test uses a virtual microphone.
import assert from 'node:assert/strict'
import { launch } from './launch.mjs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
const [url, out, mode='voice'] = process.argv.slice(2)
assert(['127.0.0.1','localhost'].includes(new URL(url).hostname))
assert(['voice','text','held','wall-text'].includes(mode))
await mkdir(out)
const wall=['held','wall-text'].includes(mode)
const voice=mode==='voice'||mode==='held'
let fixture=process.env.STREAMRUA_FIXTURE||fileURLToPath(new URL('../../assets/zh-correction-01.wav',import.meta.url))
if(mode==='held'){
  // Use the middle phrase of the public fixture. Both cuts are in silence.
  // Keep the samples and clock untouched. The arm is already carrying juice.
  const source=await readFile(fixture)
  assert.equal(source.toString('ascii',36,40),'data')
  assert.equal(source.readUInt32LE(28),32000)
  const pcm=source.subarray(44+36800,44+92800)
  const file=Buffer.concat([source.subarray(0,44),pcm])
  file.writeUInt32LE(file.length-8,4)
  file.writeUInt32LE(pcm.length,40)
  fixture=out+'/phrase.wav'
  await writeFile(fixture,file,{flag:'wx'})
}
const browser=await launch(voice?['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',
  '--use-file-for-fake-audio-capture='+resolve(fixture)+'%noloop']:[])
const p=await browser.newPage({viewport:{width:1390,height:935}})
const errors=[]
p.on('pageerror',e=>errors.push(String(e)))
p.on('console',msg=>{if(msg.type()==='error')console.log(msg.text().slice(0,300))})
const snap=async label=>p.screenshot({path:out+'/'+label+'.png'})
const wait=async fn=>p.waitForFunction(fn,null,{timeout:1200000})
const send=async text=>{
  await p.locator('#instruction').fill(text)
  await p.locator('#instruction').press('Enter')
}
try{
  await p.goto(url,{waitUntil:'domcontentloaded'})
  await wait(()=>frame?.step>=12&&!document.querySelector('#go').disabled)
  await snap('ready')
  await send('把橙汁放进篮子里。')
  await wait(()=>state.requested===1)
  await p.locator('#stop').click()
  await wait(()=>state.paused)
  await snap('pause')
  await p.locator('#stop').click()
  await wait(()=>!state.paused)
  if(wall){
    await wait(()=>state.hand&&state.step>=104||closed)
    assert.equal(await p.evaluate(()=>state.hand),'G')
    console.log('Holding at step',await p.evaluate(()=>state.step))
  }else{
    await wait(()=>state.step===40&&Object.values(state.workers).some(w=>w.kind==='check')||closed)
    assert.equal(await p.evaluate(()=>state.step),40)
  }
  await snap('review')
  if(voice){
    const box=await p.locator('#mic').boundingBox()
    assert(box)
    await p.mouse.move(box.x+box.width/2,box.y+box.height/2)
    await p.mouse.down()
    await p.waitForTimeout(wall?1200:2400)
    await snap('listen')
    await p.waitForTimeout(wall?900:2300)
    await p.mouse.up()
    await p.waitForFunction(()=>state.requested===2||state.asr_failed||closed,null,{timeout:12000})
  }else{
    await send('等一下，换成牛奶，把它放进篮子里。')
    await wait(()=>state.requested===2||closed)
  }
  const corrected=await p.evaluate(()=>state.latest)
  console.log('Corrected instruction',corrected)
  assert.match(corrected,/牛奶/)
  await snap('pending')
  await wait(()=>state.active===2||closed)
  await snap('handover')
  await wait(()=>closed)
  await p.waitForTimeout(450)
  const result=await p.evaluate(()=>({state,frame,fault:document.querySelector('#fault').textContent,questions:document.querySelector('#pick').options.length}))
  await writeFile(out+'/result.json',JSON.stringify({result,errors},null,2),{flag:'wx'})
  console.log(result.state.phase,result.state.step,result.questions,errors)
  await snap('finished')
  assert.equal(result.state.phase,'finished')
  assert.equal(result.state.active,2)
  if(wall)assert.ok(result.questions>=3&&result.questions<=8)
  else assert.equal(result.questions,3)
  assert.equal(result.fault,'')
  assert.deepEqual(errors,[])
} catch(e) {
  console.log('Console',await p.locator('body').innerText().then(text=>text.slice(0,420)))
  await snap('failed')
  throw e
} finally {
  await browser.close()
}
