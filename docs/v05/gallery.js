import {openSync} from './sync.js'

const $ = id => document.getElementById(id)
const vid = $('video')
const pauseFor = node => { if (!node.paused) node.pause() }
const tex = (id, str) => { if ($(id).textContent !== str) $(id).textContent = str }
const el = (tag, str, cls) => {
  const node = document.createElement(tag)
  if (str !== undefined) node.textContent = str
  if (cls) node.className = cls
  return node
}
const time = x => {
  const v = Math.floor(Math.max(0, x || 0)*10+0.000001)
  const s = Math.floor(v/10)
  return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')+'.'+v%10
}
const fmt = (n, unit, decimals=2) => n == null ? '—' : n.toFixed(decimals)+' '+unit
let en = new URLSearchParams(location.search).get('lang')==='en'
const l = (zh, english) => en ? english : zh
const labels = [...document.querySelectorAll('[data-en]')].map(n=>[n,n.innerHTML,n.dataset.en])
const films = {
  trailer: ['Skydive StreamRUA', '精华合辑', 'Showreel'],
  libero: ['LIBERO', '移动中抓取', 'On the move'],
  twin: ['RoboTwin', '空中交接', 'Hand to hand'],
  dojo: ['RoboDojo', '撤销与恢复', 'Undo and resume']
}
const store = new Map()
async function json(url) {
  if (!store.has(url)) store.set(url,fetch('v05/'+url).then(r=>{
    if (!r.ok) throw Error(r.status+' '+url)
    return r.json()
  }))
  return store.get(url)
}
const entry = name => json('trace/'+name+'.json')
const clip = id => 'v05/film/'+id
let catalog, keys, selected, trace, duration=0, mode=false, spans=[], covered=true, epoch=0, selector, sheetKey=''
const active = (items, field, t) => items.findLast(item => item[field] <= t)
const fresh = () => selected !== 'trailer' && !!trace
const icons = (node,symbol) => $(node).querySelector('use').setAttribute('href','#p-'+symbol)
function fail(e) {
  $('notice').hidden=false
  tex('notice', l('无法载入本地记录。请确认已启动 v0.5 预览。','Could not load this local record. Check the v0.5 preview server.')+' '+e.message)
  console.error(e)
}

function language() {
  document.documentElement.lang=en?'en':'zh-CN'
  labels.forEach(([n,a,b])=>{n.innerHTML=en?b:a})
  tex('lang', l('English','简体中文'))
  $('lang').lang=en?'zh-CN':'en'
  for (const [name,a,b] of [
    ['start','播放','Play'],['menu','影片','Films'],
    ['prev','上一帧','Previous frame'],['next','下一帧','Next frame'],
    ['scrub','定位视频','Seek'],['wide','全屏','Fullscreen'],['jump','按时间定位','Select time'],
    ['download','下载原片','Download'],['close','关闭','Close'],['sync-range','相对改口时间','Time from edit']
  ]) $(name).setAttribute('aria-label',l(a,b))
  if (!catalog) return
  menu()
  if (selected) {
    story()
    renderControls()
    update(vid.currentTime)
  }
}

function menu() {
  const nodes=keys.map((key,i)=>{
    const ready=key==='trailer'?catalog.film:catalog.available.includes(key)
    const btn=el('button',undefined,'item')
    btn.type='button'
    btn.disabled=!ready
    btn.dataset.id=key
    btn.setAttribute('aria-current',String(key===selected))
    const pic=el('picture')
    if (ready) {
      const im=new Image()
      im.src=clip(key)+'.webp'
      im.alt=''
      pic.append(im)
    } else pic.textContent=String(i+1).padStart(2,'0')
    const caption=el('div')
    caption.append(el('strong',films[key][en?2:1]))
    const small=el('div',undefined,'small')
    small.append(el('span',films[key][0]))
    if (ready) {
      const clock=el('time')
      small.append(clock)
      json('film/'+key+'.json').then(r=>clock.textContent=time(r.duration).slice(0,5)).catch(fail)
    } else {
      const pending=key==='dojo' ? l('等待空闲 GPU','Awaiting GPU') : l('正在审片','In review')
      small.replaceChildren(el('span',films[key][0]+' · '+pending))
    }
    caption.append(small)
    btn.append(pic,caption)
    btn.onclick=()=>select(key).catch(fail)
    return btn
  })
  $('menu').style.setProperty('--count',keys.length)
  $('menu').replaceChildren(...nodes)
}

function story() {
  const isTake=fresh()
  $('lab').hidden=!isTake
  $('chapters').hidden=isTake
  $('edit').hidden=!isTake
  if (!selected || (selected!=='trailer'&&!trace)) return
  tex('edition',films[selected][0]+(isTake?'   /   1×':'   /   v0.5'))
  $('start').querySelector('span').textContent=isTake?l('播放原片','Play take'):l('播放宣传片','Play film')
  const s=selected
  tex('chapter',films[s][en?2:1])
  let pairs=[]
  if (isTake) {
    const data=trace.physics
    const turn=trace.timing[1]
    tex('engine',trace.model.toUpperCase()+'     /     '+trace.engine)
    if (s==='libero') {
      tex('synopsis',l('机械臂伸向橙汁时，用户改要牛奶。模型多次重看桌面，修正落点，在滑台仍在运动时夹住牛奶并抬起。',
        'The arm reaches for orange juice. The speaker asks for milk instead. New camera views let the model revise its aim and grasp the carton while the tray is still moving.'))
      pairs=[[fmt(turn.onset_to_interrupt_ms,'ms',1),l('听到改口至中断','Voice to interrupt')],
             [fmt(turn.final_to_physics_ms/1000,'s'),l('识别至新动作','ASR to new drive')],
             [fmt(data.grasp.min_terminal_lift_mm,'mm',1),l('最终抬升','Lift held')]]
    } else if (s==='twin') {
    tex('synopsis',l('两只手在空中交接同一根红色长条。听到改放橙色托盘后，空手先让路，持物手再转向。模型有一行格式错误，收到拒绝反馈后重新观察并继续。',
        'Two hands pass a red bar in midair. When the speaker changes the destination, the empty hand clears the way before the other turns. The model also recovers from a rejected line.'))
      pairs=[[fmt(data.handoff.four_pad_ms/1000,'s'),l('四指同时接触','Four-pad contact')],
        [fmt(data.edit.receiver_after_final_ms/1000,'s',3),l('识别至持物手接管','ASR to carrying hand')],
        [fmt(data.edit.turn_after_final_ms/1000,'s'),l('识别至实际转向','ASR to reversal')]]
    } else {
      tex('synopsis',l('把白色玩具车放回原处，再整理洗发水。过了几轮对话，用户只说“接着做最开始那件事”。模型需要记住最初的请求。','Put the car back, then move the shampoo. Several turns later, the speaker asks to resume the original request without naming the object.'))
      pairs=[[String(trace.speech.length),l('语音轮次','Utterances')],[fmt(turn.onset_to_interrupt_ms,'ms',1),l('听到改口至中断','Voice to interrupt')],[fmt(turn.final_to_physics_ms/1000,'s'),l('识别至新动作','ASR to new drive')]]
    }
    tex('model',trace.model.toUpperCase())
    tex('scope',l('自定义仿真任务，展示单个回合。预录合成语音按原速进入语音识别。计时从识别完成到新指令下第一个物理采样点。标环表示模型给出的终点，细线连接已测量的夹爪位置。','A single custom simulation run. Recorded synthetic speech reached ASR at playback speed. Drive timing starts at final recognition and ends on the first measured solver sample. Rings mark commanded endpoints. Trails connect measured gripper positions.'))
    $('cues').replaceChildren(...trace.speech.map((v,index)=>{
      const b=el('button')
      b.append(el('time',time(v.start)), el('span',en?v.en:v.zh))
      b.onclick=()=>{ setMode(false); seek(v.start); play() }
      b.dataset.n=index+1
      return b
    }))
    $('files').replaceChildren(...[
      ['trace/'+s+'.json',l('时钟与模型记录','Events and model I/O')],
      ['trace/'+s+'-path.json',l('实测轨迹','Measured paths')],
      ['film/'+s+'.json',l('音画校验','Media verification')],
      ['evidence/'+s+'-'+trace.attempt+'-audit.json',l('物理复核','Physics audit')],
      [s+(s==='twin' ? en?'.en.md':'.md' : en?'.md':'.zh-CN.md'),l('验收协议','Protocol')]
    ].map(([url,title])=>{const a=el('a',title);a.href='v05/'+url;a.target='_blank';a.rel='noopener';return a}))
    tex('tip',l('点时间轴查看这一刻的模型输入和动作。橙线标出改口，虚线表示预热。','Choose a moment to inspect the model and arm. Orange marks speech edits. Dashed lines show prefill.'))
    milestones()
    draw()
  } else {
    tex('engine','SKYDIVE STREAMRUA     /     V0.5')
    tex('synopsis',l('追踪滑动的牛奶盒、在空中换手，再从多轮对话中找回第一条指令。三段画面均来自同一页的原速记录。','A moving carton, a midair exchange and an interrupted errand. All excerpts come from the full takes on this page.'))
    tex('scope',l('剪辑版标注了片段的原始时钟和速度。选择单个场景查看原速、声音、模型输入和物理执行记录。','The edit labels source time and playback speed. Choose a scene to see its original timing, voice, model inputs and physical execution.'))
    $('chapters').replaceChildren(...catalog.available.map(id=>{ const b=el('button',films[id][0]+'   ↗'); b.onclick=()=>select(id).catch(fail);return b }))
    pairs=[[String(catalog.available.length),l('物理场景','Simulations')],['1080p',l('画面分辨率','Resolution')],['30 fps',l('视频帧率','Video rate')]]
  }
  $('metrics').replaceChildren(...pairs.map(([v,title])=>{ const div=el('div');div.append(el('b',v),el('span',title));return div }))
}

function milestones() {
  const records=trace.timing.map((turn,i)=>{
    const voice=trace.speech[i], box=el('div')
    const heading=el('p',en?voice.en:voice.zh), audio=el('a',l('原始音频 ↗','Source audio ↗'))
    audio.href='v05/voice/'+selected+'/'+voice.v+'.wav'
    audio.target='_blank'
    audio.rel='noopener'
    heading.append(audio)
    const events=[
      [-turn.onset_to_final_ms,l('有声包到达','Voice onset')],
      [turn.onset_to_interrupt_ms==null?null:turn.onset_to_interrupt_ms-turn.onset_to_final_ms,l('旧动作中断','Interrupted')],
      [0,l('识别完成','ASR final')],
      [turn.final_to_request_ms,l('发出请求','Request')],
      [turn.final_to_first_delta_ms,l('首段模型输出','First text')],
      [turn.final_to_line_ms,l('首条执行指令到齐','First drive line')],
      [turn.final_to_physics_ms,l('首个物理采样','First drive sample')]
    ]
    if (selected==='twin' && i===1) {
      const hand=trace.physics.edit
      events.push([hand.receiver_after_final_ms,l('持物手接管','Carrying hand')],[hand.turn_after_final_ms,l('实测转向','Reversal')])
    }
    const buttons=el('div',undefined,'moments')
    for (const [ms,title] of events) {
      if (ms==null) continue
      const moment=voice.final+ms/1000
      const b=el('button')
      b.append(el('time',(ms>0?'+':'')+(ms/1000).toFixed(3)+' s'),el('span',title))
      b.title=time(moment)
      b.onclick=()=>{
        vid.pause()
        setMode(false)
        seek(Math.ceil(moment*30)/30+.00001)
        $('player').scrollIntoView({block:'center'})
      }
      buttons.append(b)
    }
    box.append(heading,buttons)
    return box
  })
  $('milestones').replaceChildren(...records)
}

function draw() {
  if (!fresh()) return
  const canvas=$('signal')
  const w=canvas.clientWidth
  if (!w) return
  const d=window.devicePixelRatio||1
  canvas.width=Math.round(w*d)
  canvas.height=87*d
  const c=canvas.getContext('2d')
  c.scale(d,d)
  const x=t=>Math.max(0,t*w/duration)
  c.fillStyle='#f1f4f2'
  for (const row of [0,29,58]) c.fillRect(0,row+1,w,26)
  for (const v of trace.speech) {
    c.fillStyle=v.v>1?'#b75526':'#178866'
    v.wave.forEach((n,i)=>{ const r=1+11*Math.sqrt(n/255);c.fillRect(x(v.start+i*.02),14-r,Math.max(1,x(.02)),2*r) })
  }
  for (const q of trace.requests) {
    if (q.end<=0) continue
    c.fillStyle='#8b90c5'
    if (q.kind==='prefill') {
      for(let i=x(q.sent);i<x(q.end);i+=5) c.fillRect(i,42,3,3)
    } else c.fillRect(x(q.sent),36,Math.max(2,x(q.end)-x(q.sent)),15)
  }
  c.fillStyle='#1a8d70'
  for (const a of trace.actions) c.fillRect(x(a.first),65,Math.max(1,x(a.end)-x(a.first)),15)
  c.fillStyle='#d76e34'
  for (const v of trace.speech.slice(1)) c.fillRect(x(v.onset),0,1.6,87)
}

function setMode(value) {
  mode=value
  $('cut-label').hidden=!mode
  $('highlights').setAttribute('aria-pressed',String(mode))
  $('all').setAttribute('aria-pressed',String(!mode))
  if (trace) tex('tip', mode ? l('精华模式跳过较长的等待，动作和语音均按原速播放。时钟沿用完整记录。','Highlights skip extended waits. Motion, speech and timecodes keep the original clock.') : l('点时间轴查看模型输入和动作。橙线标出改口，虚线表示预热。','Select a moment for the model and arm. Orange marks speech edits. Dashes show prefill.'))
}
function cuts(record) {
  const parts=[...record.speech.map(s=>[s.start-.65,s.final+.7]),...record.actions.map(a=>[a.first-.55,a.end+.65]),
    ...record.events.filter(e=>e.type==='rejected').map(e=>[e.at-.1,e.at+2.2])]
  const sorted=parts.sort((a,b)=>a[0]-b[0]), result=[]
  for(const [start,end] of sorted) {
    const last=result.at(-1)
    if (last && start-last[1]<1.6) last[1]=Math.max(last[1],end)
    else result.push([Math.max(0,start),end])
  }
  return result
}

async function select(id, keepURL=false) {
  const request=++epoch
  pauseFor(vid)
  trace=null
  sheetKey=''
  covered=true
  $('subtitle').hidden=true
  $('cut-label').hidden=true
  $('notice').hidden=true
  $('details').hidden=true
  $('start').hidden=false
  $('edition').hidden=false
  if (!keys.includes(id)||!catalog.available.includes(id)&&id!=='trailer') id=catalog.film?'trailer':catalog.available[0]
  selected=id
  if (!keepURL) {
    const loc=new URL(location.href)
    loc.searchParams.delete('t')
    loc.hash=id
    history.replaceState(null,'',loc)
  }
  menu()
  const [info,record]=await Promise.all([json('film/'+id+'.json'),id==='trailer'?null:entry(id)])
  if (request!==epoch) return
  duration=info.duration
  trace=record
  vid.poster=clip(id)+'.webp'
  vid.src=clip(id)+'.mp4'
  vid.load()
  $('download').href=vid.src
  $('length').textContent=time(duration)
  $('scrub').max=duration
  $('flags').replaceChildren(...(trace?.speech.slice(1)||[]).map(v=>{const i=el('i');i.style.left=(100*v.onset/duration)+'%';return i}))
  $('details').hidden=false
  spans=trace?cuts(trace):[]
  story()
  setMode(false)
  renderControls()
  update(0)
}

function renderControls() {
  icons('play', vid.paused?'play':'pause')
  icons('volume',vid.muted?'mute':'volume')
  $('play').setAttribute('aria-label',vid.paused?l('播放','Play'):l('暂停','Pause'))
  $('volume').setAttribute('aria-label',vid.muted?l('取消静音','Unmute'):l('静音','Mute'))
}

function uncover() {
  if (!covered) return
  covered=false
  $('start').hidden=true
  $('edition').hidden=true
  $('subtitle').hidden=!fresh()
}
function seek(t) {
  uncover()
  vid.currentTime=Math.min(Math.max(0,t),duration)
  update(vid.currentTime)
}
async function play() {
  uncover()
  try { await vid.play() } catch(e) { if (e.name!=='AbortError') fail(e) }
}
function toggle() { if (vid.paused) play(); else vid.pause() }
function step(dir) {
  vid.pause()
  setMode(false)
  seek((Math.floor(vid.currentTime*30+.0001)+dir+.001)/30)
}

function update(t) {
  if (!duration) return
  const pct=Math.max(0,Math.min(100,100*t/duration))+'%'
  $('scrub').value=t
  $('scrub').style.setProperty('--played',pct)
  tex('clock',time(t))
  tex('frame',String(Math.min(Math.floor(t*30+.0001),Math.round(duration*30)-1)).padStart(4,'0')+' / '+Math.round(duration*30))
  if (!fresh()) return
  const q=active(trace.requests,'sent',t)
  const voice=active(trace.speech,'start',t)
  const row=active(trace.samples,0,t)
  const action=active(trace.actions,'first',t)
  if(!q || !voice || !row) return
  const speaking=t<voice.final
  const phrase=speaking ? active(voice.partials,0,t)?.[1] || '…' : voice.asr
  const drive=action && t<=action.end
  const evt=active(trace.events,'at',t)
  const cut=evt?.type==='interrupt' && speaking && !drive
  const rejected=evt?.type==='rejected' && t-evt.at<2.2
  $('needle').style.left=pct
  for(const btn of $('cues').children) btn.classList.toggle('current',Number(btn.dataset.n)===voice.v)
  const text=q.parts.filter(p=>p[0]<=t).map(p=>p[1]).join('')
  const job=q.kind==='prefill' ? l('预热','Prefill') : q.end>t ? l('生成中','Decoding') : q.cancelled ? l('已取消','Cancelled') : l('已结束','Complete')
  tex('req','Q'+String(q.id).padStart(2,'0')+'   /   '+job)
  tex('viewId',l('控制步 ','Step ')+q.step)
  tex('transcript',phrase+(!speaking&&en?'   ·   '+voice.en:''))
  tex('subtitle',speaking ? phrase : en ? voice.en : voice.zh)
  tex('tokens',text || (q.end>t ? l('等待首段输出…','Waiting for the first delta…') : '—'))
  tex('owner',rejected?l('无效行已拒绝','Invalid line rejected'):cut?l('已中断','Interrupted'):drive?'Q'+action.q+' · '+l('运动中','Moving'):l('保持','Holding'))
  tex('drive', drive ? action.line : cut ? '×  '+evt.line : l('保持当前驱动','Hold the applied setpoints'))
  tex('raw',text||'—')
  const tip=arm=>arm.slice(0,3).map(v=>Math.round(v)).join(' / ')+' mm'
  tex('pose',(row[4]?'L ':'TCP ')+tip(row[3])+(row[4]?'    R '+tip(row[4]):''))
  tex('q','STEP '+row[1]+'    '+row[0].toFixed(3)+' s   ·   qpos  (rad, m)\n'+JSON.stringify(row[5])+'\n\n'+l('夹爪开口','Jaw gap')+'   '+row[3][3].toFixed(2)+(row[4]?'   /   '+row[4][3].toFixed(2):'')+' mm\nSHA-256   '+trace.source)
  if (sheetKey!==selected+'-'+q.id) {
    sheetKey=selected+'-'+q.id
    tex('prompt',q.prompt)
    const img=$('rgb'), {width,height,cols}=trace.sheet
    img.parentNode.style.aspectRatio=width+' / '+height
    if (!img.src.endsWith('/'+selected+'.webp')) img.src='v05/trace/'+selected+'.webp'
    img.style.width=100*cols+'%'
    img.style.left=(-(q.id-1)%cols)*100+'%'
    img.style.top=-Math.floor((q.id-1)/cols)*100+'%'
  }
}

function tick() {
  if (!vid.paused&&!vid.seeking) {
    const t=vid.currentTime
    if (mode && spans.length) {
      const next=spans.find(r=>r[1]>t)
      if (!next) { vid.pause(); setMode(false) }
      else if (next[0]>t+.05) seek(next[0])
    }
    update(vid.currentTime)
  }
  requestAnimationFrame(tick)
}

function bind() {
  $('lang').onclick=()=>{
    en=!en
    const loc=new URL(location.href)
    loc.searchParams.set('lang',en?'en':'zh')
    history.replaceState(null,'',loc)
    language()
    setMode(mode)
  }
  $('play').onclick=toggle
  $('start').onclick=play
  vid.onclick=toggle
  vid.onpause=vid.onplay=vid.onvolumechange=renderControls
  vid.onseeked=vid.onended=()=>update(vid.currentTime)
  vid.onerror=()=>fail(Error(vid.error?.message || 'media'))
  $('volume').onclick=()=>{vid.muted=!vid.muted}
  $('scrub').oninput=e=>{setMode(false);seek(+e.target.value)}
  $('wide').onclick=async()=>{
    if(document.fullscreenElement) await document.exitFullscreen()
    else if($('player').requestFullscreen) await $('player').requestFullscreen()
    else if(vid.webkitEnterFullscreen) vid.webkitEnterFullscreen()
  }
  $('prev').onclick=()=>step(-1)
  $('next').onclick=()=>step(1)
  $('all').onclick=()=>{setMode(false);seek(0);play()}
  $('highlights').onclick=()=>{setMode(true);seek(0);play()}
  $('edit').onclick=()=>{if(fresh()){setMode(false);seek(trace.speech[1].onset-1);play()}}
  $('jump').onclick=e=>{
    const bounds=$('jump').getBoundingClientRect()
    vid.pause()
    setMode(false)
    seek(e.detail? (e.clientX-bounds.left)/bounds.width*duration : trace.speech[1].onset)
  }
  $('sync').hidden=catalog.available.length<2
  $('sync').onclick=async()=>{
    vid.pause()
    try {
      const records=await Promise.all(catalog.available.map(entry))
      await openSync(records,$,l,selected)
    } catch(e){fail(e)}
  }
  window.addEventListener('hashchange',()=>select(location.hash.slice(1),true).catch(fail))
  window.addEventListener('keydown',e=>{
    if ($('mosaic').open||e.target.matches('input,button,a,summary')||e.altKey||e.metaKey||e.ctrlKey) return
    if (e.code==='Space') {e.preventDefault();toggle()}
    if (e.key==='ArrowRight'||e.key==='ArrowLeft') { e.preventDefault(); step(e.key==='ArrowRight'?1:-1) }
  })
  new ResizeObserver(draw).observe($('timeline'))
  requestAnimationFrame(tick)
}

async function init(){
  catalog=await json('catalog.json')
  keys=Object.keys(films).filter(k=>k!=='trailer'||catalog.film)
  language()
  bind()
  await select(location.hash.slice(1),true)
  const at=Number(new URLSearchParams(location.search).get('t'))
  if(Number.isFinite(at) && at>0 && at<duration) seek(at)
}
init().catch(fail)
