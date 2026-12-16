'use strict'
;(() => {
const $=id=>document.getElementById(id)
const u=new URL(location.href)
const lang=u.searchParams.get('lang')||(navigator.language.startsWith('zh')?'zh':'en')
const tr=(zh,en)=>lang==='en'?en:zh
document.documentElement.lang=tr('zh-CN','en')
if(lang==='en')document.querySelectorAll('[data-en]').forEach(n=>n.textContent=n.dataset.en)
$('lang').textContent=tr('English','中文')
$('lang').onclick=()=>{
  const next=new URL(location.href)
  next.searchParams.set('lang',tr('en','zh'))
  location.assign(next)
}
$('choices').href='choices.html?lang='+lang+'#original/7'
const add=(node,tag,text)=>{
  const el=document.createElement(tag)
  if(text!=null)el.textContent=text
  node.append(el)
  return el
}
for(const [title,command] of [
  [tr('复现四路并行演示','Run the four-replica demo'),'./run.sh stream demo'],
  [tr('打开实时控制台','Open the live console'),'./run.sh stream live --fast'],
  [tr('只看回放','Replay without weights'),'./run.sh preview']
]){
  const row=add($('commands'),'div')
  row.className='command'
  add(row,'span',title)
  const copy=add(row,'button')
  const code=add(copy,'code',command)
  const caption=tr('复制','Copy')
  const label=add(copy,'small',caption)
  copy.onclick=async()=>{
    try{
      await navigator.clipboard.writeText(command)
      label.textContent=tr('已复制','Copied')
    }catch{
      const selection=window.getSelection()
      selection.selectAllChildren(code)
      label.textContent=tr('已选中','Selected')
    }
    setTimeout(()=>{label.textContent=caption},1500)
  }
}
function showInputs(d){
  const q=d.events.find(e=>e.event==='dispatch'&&e.version===4&&e.task==='plan')
  const all=d.events.filter(e=>e.seq===q.seq&&e.event==='reply')
  const inputOf=(kind,lines=1)=>all.find(e=>e.kind===kind).prompt.split('<|im_end|>')[0].trimEnd().split('\n').slice(-lines).join('\n')
  const parts=[
    ['resolve',tr('理解指代','Resolve the request'),q.messages.join('　/　')],
    ['vision',tr('看图选物品和终点','Choose the object and destination'),tr('彩色图和文字\n','RGB image and text\n')+inputOf('vision',2)],
    ['plan',tr('决定先放回哪一盒','Plan the transfer'),inputOf('plan')],
    ['motion',tr('逐行写出动作','Stream the moves'),inputOf('motion')]
  ]
  for(const [kind,title,input] of parts){
    const reply=all.find(e=>e.kind===kind)
    const row=add($('calls'),'article')
    add(row,'h3',title)
    add(row,'p',input)
    const result=kind==='motion'?reply.text.split('\n').slice(0,3).join('   ·   ')+'   …':reply.text
    add(row,'code','→  '+result)
    if(kind==='vision')add(row,'small',tr('G 是橙汁，A 是篮子。','G is juice and A is the basket.'))
    if(kind==='plan')add(row,'small',tr('先放回 D（牛奶），再把 G 送到 A。','Return D (milk), then deliver G to A.'))
    const raw=$('raw').querySelector('div')
    add(raw,'h4',title)
    add(raw,'pre',reply.prompt)
    add(raw,'code',reply.text)
  }
}
const v=$('film')
const clock=t=>Math.floor(t/60000)+':'+String(Math.floor(t/1000)%60).padStart(2,'0')
const report=e=>{
  $('error').hidden=false
  $('error').textContent=tr('请从本地预览服务器打开录像。','Open the film on the local preview server. ')+e.message
}
function setup([d,film]){
  showInputs(d)
  const byStep=new Map(d.steps.map((s,i)=>[s.step,d.times[i]]))
  const marks=Array.from($('points').children)
  const cue=k=>film.cues.find(c=>c.key===k)
  const full=d.steps.map((s,i)=>({at:d.times[i],step:s.step,arm:s.version,version:s.requested}))
  let edited=true,frames,chart,end,raf=0,points
  function paint(){
    const ms=v.currentTime*1000
    if(!chart)return
    chart(ms)
    $('seek').value=Math.round(ms)
    $('seek').style.setProperty('--progress',Math.min(ms/end,1)*100+'%')
    $('timer').textContent=clock(ms)+' / '+clock(end)
    const n=points.findLastIndex(t=>ms>=t)
    marks.forEach((b,i)=>{
      const active=String(n===i&&ms<points[i]+(edited?4600:450))
      if(b.getAttribute('aria-current')!==active)b.setAttribute('aria-current',active)
    })
    const key=edited?film.cues.findLast(c=>ms>=c.at)?.key:null
    const sample=frames.findLast(f=>f.at<=ms+.02)||frames[0]
    const link=edited?'handover.html?lang='+lang+'&pause=1#'+(key||'406'):
      'camera.html?lang='+lang+'#relay/peak'
    if($('inspect').getAttribute('href')!==link)$('inspect').href=link
    const status=tr('第 '+sample.step+' 步','Step '+sample.step)+'   ·   '+
      (edited?tr('决策处定格，末段 4 倍速','Decision holds, final transport at 4×'):tr('实速，无剪辑','Real time, uncut'))
    if($('clock').textContent!==status)$('clock').textContent=status
  }
  function jump(ms){
    v.pause()
    v.currentTime=Math.min(ms,end-1)/1000
    paint()
  }
  function switchFilm(slow,autoplay=false){
    v.pause()
    edited=slow
    frames=edited?film.frames:full
    end=frames.at(-1).at+50
    points=marks.map(b=>{
      const c=cue(b.dataset.key)
      return edited?c.at:byStep.get(c.step)
    })
    $('slow').setAttribute('aria-pressed',String(edited))
    $('real').setAttribute('aria-pressed',String(!edited))
    $('seek').max=String(end-1)
    chart=window.streamChart({host:$('flow'),d,edited:edited?frames:null,tr,jump:(f,i,seq,kind,at)=>jump(at??f.at+1)})
    const file='media/camera-'+(edited?'decisions':'fleet')+tr('','-en')+'.mp4'
    $('download').href=file
    v.src=file
    paint()
    if(autoplay)v.play().catch(()=>{})
  }
  const playback=()=>{
    const paused=v.paused
    $('play').setAttribute('aria-label',paused?tr('播放','Play'):tr('暂停','Pause'))
    $('play').querySelector('path').setAttribute('d',paused?'M6 4v16l14-8z':'M5 4h5v16H5z M14 4h5v16h-5z')
  }
  function sync(){
    paint()
    if(!v.paused)raf=requestAnimationFrame(sync)
  }
  v.onplay=()=>{playback();cancelAnimationFrame(raf);sync()}
  v.onpause=()=>{playback();cancelAnimationFrame(raf);paint()}
  for(const name of ['timeupdate','seeked','loadedmetadata','ended'])v.addEventListener(name,paint)
  v.onerror=()=>report(new Error(v.error?.message||'MP4'))
  $('play').onclick=$('surface').onclick=()=>v.paused?v.play().catch(report):v.pause()
  $('seek').oninput=()=>jump(Number($('seek').value))
  $('slow').onclick=()=>switchFilm(true,true)
  $('real').onclick=()=>switchFilm(false,true)
  marks.forEach((b,i)=>b.onclick=()=>{
    // The first line arrived between 1× frames. Only the edited film contains that instant.
    if(!edited&&b.dataset.key==='line')switchFilm(true)
    jump(points[i]+1)
  })
  $('expand').onclick=async()=>{
    if(document.fullscreenElement)return document.exitFullscreen()
    if($('player').requestFullscreen)return $('player').requestFullscreen()
    if(v.webkitEnterFullscreen)return v.webkitEnterFullscreen()
    window.open(v.src,'_blank','noopener')
  }
  window.addEventListener('resize',paint)
  playback()
  const start=cue(u.searchParams.get('at'))
  switchFilm(true,!start&&!matchMedia('(prefers-reduced-motion: reduce)').matches)
  if(start)jump(start.at+1)
}
Promise.all(['relay/trace','pacing'].map(async name=>{
  const r=await fetch('data/camera/'+name+'.json')
  if(!r.ok)throw new Error(name)
  return r.json()
})).then(setup).catch(report)
})()
