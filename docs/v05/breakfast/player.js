const $ = id => document.getElementById(id)
const video = $('film'), slider = $('slider'), panel = $('inspect')
const en = [
  'Put the orange juice in the basket, please.',
  'Oh, get the milk first.',
  'Yes, that carton. Put it in the basket.',
  'Actually, put the milk in the middle of the table.',
  'A little more to the left… yes, right there.',
  'Wait, don’t let go yet.',
  'Okay, set it down and finish what you started.',
  'Yes, still in the basket.'
]
const pad = n => String(n).padStart(2, '0')
const time = v => pad(Math.floor(v/60)) + ':' + pad(Math.floor(v%60))
const attr = (id,icon) => $(id).querySelector('use').setAttribute('href','#'+icon)
const report = err => {
  $('error').hidden = false
  $('error').textContent = String(err)
}
const get = async path => {
  const response = await fetch(path)
  if (!response.ok) throw new Error(path + ' ' + response.status)
  return response.json()
}
const bilingual = [...document.querySelectorAll('[data-en]')]
bilingual.forEach(el => el.dataset.zh = el.textContent)
const params = new URLSearchParams(location.search)
let english = params.get('lang') === 'en'
let studio = null, base = ''
let trace, sample = 0, selected = null
const buttons = []

function translate() {
  document.documentElement.lang = english ? 'en' : 'zh-CN'
  $('lang').textContent = english ? '中文' : 'EN'
  bilingual.forEach(el => el.textContent = english ? el.dataset.en : el.dataset.zh)
  buttons.forEach((el,i) => {
    const a=trace.audio[i]
    el.querySelector('div').textContent = english ? a.en || en[i] : a.zh || a.caption
  })
  studio?.translate(english)
  const labels = {play:'Play or pause',overlay:'Play',volume:'Mute or unmute',wide:'Fullscreen',
    slider:'Seek',prev:'Previous control sample',step:'Next control sample'}
  for (const [id,label] of Object.entries(labels)) {
    const el=$(id)
    el.dataset.zhLabel ||= el.getAttribute('aria-label')
    el.setAttribute('aria-label',english ? label : el.dataset.zhLabel)
  }
  paint()
}

function indexAt(t) {
  let lo=0, hi=trace.packets.length
  while (lo<hi) {
    const mid=(lo+hi)>>>1
    if(trace.packets[mid][1]<=t) lo=mid+1
    else hi=mid
  }
  return Math.max(0,lo-1)
}

function paint() {
  if (!trace) return
  // The movie presents the last fully integrated sample at the display PTS.
  const pts=Math.min(trace.length,Math.floor(video.currentTime*30+1e-5)/30)
  const shown=indexAt(pts)
  sample=selected ?? shown
  const row=trace.packets[sample]
  // When two ticks fit into a single 30 fps frame, still allow inspecting
  // both sets of measurements and only the output received by that tick.
  const t=selected===null ? pts : row[1]
  $('clock').textContent=time(video.ended ? Math.round(trace.length) : t)
  $('tick').textContent='#'+String(sample).padStart(4,'0')+' / '+(trace.packets.length-1)
  slider.value=t
  slider.style.setProperty('--value',Math.min(100,t*100/trace.length)+'%')
  const i=trace.audio.findLastIndex(a=>a.start<=t)
  buttons.forEach((el,k)=>el.setAttribute('aria-current',String(i===k)))
  $('instant').textContent=t.toFixed(selected===null ? 2 : 3)+' s'
  if (!panel.open) return
  const [, ,xyz,gap,joints,seq,idx,hold]=row
  const action=hold ? null : trace.actions.find(a=>a.seq===seq && a.index===idx)
  $('actual').textContent=hold ? (english?'Holding position':'保持当前位置') : action?.raw || '—'
  const number=(n,d)=>n.toFixed(d)
  $('robot').textContent=[
    'TCP   '+xyz.map(v=>number(v*1000,1)).join('  ')+' mm',
    'Gap   '+number(gap,2)+' mm',
    'J1–'+joints.length+'  '+joints.map(v=>number(v,3)).join('  ')+' rad'
  ].join('\n')
  if (row[11]) {
    $('robot').textContent+='\n\nR TCP '+row[11].map(v=>number(v*1000,1)).join('  ')+' mm'
      +'\nR Gap '+number(row[12],2)+' mm'
      +'\nR J1–7 '+row[13].map(v=>number(v,3)).join('  ')+' rad'
  }
  const latest=trace.models.findLast(m=>m.start<=t)
  const source=studio?.stream(latest,action,english,sample!==shown)
  const q=source===undefined || source===latest?.seq ? latest : trace.models.find(m=>m.seq===source)
  if ($('request').open) {
    for (const [id,hash] of [['original',q?.first_rgb],['view',q?.wire_image && q.rgb]]) {
      const el=$(id)
      el.hidden=!hash
      if(hash && el.dataset.hash!==hash) {
        el.dataset.hash=hash
        el.src=base+'views/'+hash+'.webp'
      }
    }
  }
  $('prompt').textContent=q?.prompt || '—'
  if (!q) { $('raw').textContent='—'; return }
  const stream=q.deltas.filter(a=>a[0]<=t).map(a=>a[1]).join('')
  const status=t<q.end?'…':q.cancelled?(english?'cancelled':'已取消'):''
  const raw=$('raw')
  raw.textContent='#'+q.seq+'   '+(q.start<0?'PRE':time(q.start))+'   '+status+'\n'
  if (studio && action?.seq===q.seq) {
    let line=-1
    for (const part of stream.split(/(?<=\n)/)) {
      if (part.trim()) line++
      if (line===action.index+1 && part.trim()===action.raw) {
        const mark=document.createElement('mark')
        mark.textContent=part
        raw.append(mark)
      } else raw.append(part)
    }
  } else raw.append(stream)
}

function seek(seconds, tick=null) {
  selected=tick
  const last=Math.ceil(trace.length*30)/30
  video.currentTime=seconds>=trace.length ? last : Math.max(0,seconds)
  paint()
}
function selectTick(target) {
  video.pause()
  const next=Math.max(0,Math.min(trace.packets.length-1,target))
  seek(Math.ceil(trace.packets[next][1]*30)/30+.0001,next)
}
function step(delta) {
  selectTick(sample+delta)
}
function change() {
  attr('play',video.paused?'go':'stop')
  attr('volume',video.muted?'muted':'sound')
  $('overlay').hidden=!video.paused || (video.currentTime>0 && !video.ended)
  paint()
}
function toggle() {
  if(video.paused) video.play().catch(report)
  else video.pause()
}
function sync(){
  if(video.paused) return
  paint()
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(sync)
  else requestAnimationFrame(sync)
}
async function init() {
  if (document.body.hasAttribute('data-studio')) {
    const {prepare}=await import('../demos/studio.js')
    studio=await prepare(params,tick=>{
      panel.open=true
      selectTick(tick<0 ? trace.packets.length+tick : tick)
    })
    base=studio.base
  }
  trace=await get(base+'trace.json')
  $('total').textContent=time(Math.round(trace.length))
  slider.max=trace.length
  trace.audio.forEach((cue,i)=>{
    const el=document.createElement('button')
    el.type='button'
    el.className='cue'
    const mark=document.createElement('i')
    mark.style.left=100*cue.start/trace.length+'%'
    $('markers').append(mark)
    const order=document.createElement('span'), label=document.createElement('div'), when=document.createElement('time')
    order.textContent=pad(i+1)
    when.textContent=time(cue.start)
    el.append(order,label,when)
    el.onclick=()=>{
      seek(Math.ceil(cue.start*30)/30+.001)
      video.play().catch(report)
    }
    buttons.push(el)
    $('chapters').append(el)
  })
  $('lang').onclick=()=>{english=!english; translate()}
  $('prev').onclick=()=>step(-1)
  $('step').onclick=()=>step(1)
  $('volume').onclick=()=>{video.muted=!video.muted}
  $('wide').onclick=async()=>{
    try {
      if(document.fullscreenElement) await document.exitFullscreen()
      else if($('cinema').requestFullscreen) await $('cinema').requestFullscreen()
      else if(video.webkitEnterFullscreen) video.webkitEnterFullscreen()
    } catch(e) { report(e.message) }
  }
  $('overlay').onclick=$('play').onclick=video.onclick=toggle
  panel.ontoggle=$('request').ontoggle=paint
  slider.oninput=()=>seek(Number(slider.value))
  video.addEventListener('seeking',()=>{
    if(selected!==null && Math.abs(video.currentTime-Math.ceil(trace.packets[selected][1]*30)/30)>.001)
      selected=null
  })
  video.addEventListener('play',()=>{selected=null;sync()})
  for(const k of ['pause','play','volumechange','seeked','loadedmetadata','ended']) video.addEventListener(k,change)
  document.addEventListener('keydown',e=>{
    if(e.target.closest('button,input,summary,a') || e.ctrlKey || e.altKey || e.metaKey) return
    if(e.key===' ') { e.preventDefault();toggle() }
    if(e.key==='ArrowRight' || e.key==='ArrowLeft') { e.preventDefault();step(e.key==='ArrowRight'?1:-1) }
  })
  video.controls=false
  $('controls').hidden=false
  translate()
  if (studio) {
    const follow=$('follow')
    follow.onclick=()=>{
      follow.setAttribute('aria-pressed',String(follow.getAttribute('aria-pressed')!=='true'))
      paint()
    }
    if(params.get('inspect')==='1') panel.open=true
    const seconds=Number(params.get('t'))
    if (Number.isFinite(seconds) && seconds>0) seek(seconds)
  }
  change()
}
init().catch(report)
