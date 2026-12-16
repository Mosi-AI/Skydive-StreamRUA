'use strict'
;(() => {
const $=id=>document.getElementById(id)
const url=new URL(location.href)
const chosen=url.searchParams.get('lang')
const lang=chosen==='zh'||chosen==='en'?chosen:(navigator.language.startsWith('zh')?'zh':'en')
const tr=(zh,en)=>lang==='zh'?zh:en
const v=$('film')
const show=(node,text)=>{if(node.textContent!==text)node.textContent=text}
const add=(host,tag,text)=>{
  const el=document.createElement(tag)
  if(text!=null)el.textContent=text
  host.append(el)
  return el
}
const label=(node,text)=>{
  node.setAttribute('aria-label',text)
  node.title=text
}
const clock=t=>Math.floor(t/60000)+':'+String(Math.floor(t/1000)%60).padStart(2,'0')
const step=n=>tr('第 '+n+' 步','Step '+n)
const get=async file=>{
  const r=await fetch('data/camera/'+file+'.json')
  if(!r.ok)throw new Error(file+' '+r.status)
  return r.json()
}
const report=e=>{
  if(e.name==='AbortError')return
  $('error').hidden=false
  $('error').textContent=tr('无法打开回放。请通过本地预览访问。','Open the recording via the local preview server. ')+e.message
}
document.documentElement.lang=tr('zh-CN','en')
if(lang==='en')document.querySelectorAll('[data-en]').forEach(n=>show(n,n.dataset.en))
$('lang').textContent=tr('English','中文')
document.title='Skydive StreamRUA · '+$('archiveTitle').textContent
$('currentHome').href='./?lang='+lang
$('choices').href='choices.html?lang='+lang+'#original/7'
$('textOnly').href='handover.html?lang='+lang+'&pause=1#410'
const diagram=tr('method.zh.svg','method.svg')
$('method').querySelector('a').href=diagram
$('method').ontoggle=()=>{if($('method').open)$('method').querySelector('img').src=diagram}
$('pause').checked=url.searchParams.get('pause')==='1'
label($('speed'),tr('播放速度','Playback speed'))
label($('seek'),tr('播放进度','Playback position'))
label($('volume'),tr('音量','Volume'))
label($('expand'),tr('全屏','Fullscreen'))
for(const [title,command] of [
  [tr('复现文字与语音演示','Run the text and speech demo'),'./run.sh stream demo --voice'],
  [tr('只用文字','Run the text-only demo'),'./run.sh stream demo'],
  [tr('打开实时控制台','Open the live console'),'./run.sh stream live --fast --voice'],
  [tr('只看回放','Replay without weights'),'./run.sh preview']
]){
  const row=add($('commands'),'div')
  row.className='command'
  add(row,'span',title)
  const copy=add(row,'button')
  const code=add(copy,'code',command)
  const caption=tr('复制','Copy')
  const state=add(copy,'small',caption)
  copy.onclick=async()=>{
    try{
      await navigator.clipboard.writeText(command)
      show(state,tr('已复制','Copied'))
    }catch{
      window.getSelection().selectAllChildren(code)
      show(state,tr('已选中','Selected'))
    }
    setTimeout(()=>show(state,caption),1500)
  }
}

function inputs(d){
  const names=tr(
    {resolve:'理解对话',vision:'看图选物',plan:'制定计划',motion:'生成动作',check:'看图复核'},
    {resolve:'Resolve',vision:'Vision',plan:'Plan',motion:'Moves',check:'Review'})
  const origins=tr({
    resolve:'输入截至这一轮的用户对话。模型补全指代，把结果交给看图这一步。',
    vision:'模型收到 RGB 图、夹持估计和本次指令。夹持估计来自上一次闭爪的目标与手指间距。',
    check:'复核时，模型用新图和指令重新选物品与终点。它看不到上一次选出的字母。',
    plan:'模型根据手里的物品和看图选出的两个区域，决定先放回什么、再搬什么。',
    motion:'输入包含夹持估计和上一阶段写出的计划。模型逐行返回动作，控制器逐条校验。'
  },{
    resolve:'The conversation so far goes in. The resolved order goes to the next vision call.',
    vision:'The model sees RGB, the estimated grip and the order. The last close target and finger spacing give the grip estimate.',
    check:'A fresh image and the order go in for review. The previous choice of letters is withheld.',
    plan:'The model uses the grip estimate and the two selected regions to plan the transfer.',
    motion:'The grip estimate and the preceding plan go in. The controller validates each line as it arrives.'
  })
  const desc=tr({A:'篮子',G:'橙汁',D:'牛奶'},{A:'basket',G:'juice',D:'milk'})
  const jobs=new Map(),steps=new Map(d.steps.map(r=>[r.step,r]))
  const requests=d.events.filter(e=>e.event==='request')
  const groups=d.config.replicas.map(()=>[])
  const tabs=groups.map((_,i)=>{
    const button=add($('workers'),'button')
    add(button,'b','GPU '+d.config.replicas[i].cuda_index)
    const status=add(button,'span'),reply=add(button,'small')
    button.onclick=()=>{v.pause();choose(i)}
    return {button,status,reply}
  })
  for(const e of d.events){
    if(e.event==='dispatch'){
      const job={...e,calls:[],lines:[]}
      jobs.set(e.seq,job)
      groups[e.worker].push(job)
    }else if(e.event==='reply'){
      const job=jobs.get(e.seq)
      if(e.kind==='call')job.lines.push(e)
      else if(Object.hasOwn(names,e.kind))job.calls.push(e)
    }else if(e.event==='discard')jobs.get(e.seq).discard=e.ts
  }
  // Offsets use the host log, even when the film stretches a decision.
  const histories=requests.map(request=>{
    const items=[]
    const addAt=(ns,text)=>items.push({ns,text})
    const version=request.version
    if(request.source==='asr'){
      const voice=d.events.find(e=>e.event==='voice_start'&&e.version===version-1)
      const events=d.events.filter(e=>e.utterance===voice.utterance)
      addAt(voice.ts,tr('开始接收语音','Speech begins'))
      for(const e of events){
        if(e.event==='voice_end')addAt(e.ts,tr('音频结束','End of audio'))
        if(e.event==='voice_final')addAt(e.ts,tr('最终转写  ','Final transcript  ')+e.text)
      }
    }
    addAt(request.received_ns,tr('指令送达  ','Request received  ')+'v'+version)
    const q=[...jobs.values()].find(j=>j.version===version&&j.task==='plan')
    if(q){
      const card=d.config.replicas[q.worker].cuda_index
      addAt(q.ts,tr('分派给 GPU ','Sent to GPU ')+card)
      for(const c of q.calls){
        if(c.kind==='motion')continue
        addAt(c.received_ns,names[c.kind]+'    '+c.text)
      }
      if(q.lines.length)addAt(q.lines[0].received_ns,tr('首行动作  ','First move  ')+q.lines[0].line)
      if(q.discard)addAt(q.discard,tr('丢弃过期结果','Stale result discarded'))
    }
    const next=requests[version]
    const first=d.steps.find(s=>s.version===version)
    if(first)addAt(first.begin_ns,step(first.step)+tr('，机械臂开始执行',' · Arm takes over'))
    else if(next)addAt(next.received_ns,tr('收到更新的指令  ','Superseded by  ')+'v'+next.version)
    return items.sort((a,b)=>a.ns-b.ns)
  })
  let historyKey=''
  function timeline(version,ns){
    const events=histories[version-1].filter(e=>e.ns<=ns)
    const key=version+':'+events.length
    if(historyKey===key)return
    historyKey=key
    const request=requests[version-1]
    const spoken=request.source==='asr'
    const start=spoken?histories[version-1][0].ns:request.received_ns
    show($('revision'),'v'+version)
    show($('reference'),spoken?tr('从语音开始输入时计时，包含本地转写。','Measured from the start of audio, including transcription.'):
      tr('从文字指令送达时计时。','Measured from the arrival of the text request.'))
    $('events').replaceChildren()
    for(const event of events){
      const line=add($('events'),'li')
      add(line,'time',((event.ns-start)/1e6).toFixed(3)+' ms')
      add(line,'span',event.text)
    }
  }
  const name=(job,call)=>call.kind==='vision'&&job.task==='check'?'check':call.kind
  const piece=call=>{
    const body=call.prompt.split('<|im_end|>')[0].trimEnd().split('\n')
    if(call.kind==='resolve')return body.filter(row=>row.startsWith('用户说 ')).join('\n')
    return body.slice(call.kind==='vision'?-2:-1).join('\n')
  }
  // Recorded times bound both the selected prompt and the reply. A future
  // action stays hidden even if it belongs to the currently running call.
  function output(job,call,ns){
    if(call.received_ns<=ns)return call.text
    return call.kind==='motion'?job.lines.filter(l=>l.received_ns<=ns).map(l=>l.line).join('\n'):''
  }
  function displayed(job,ns){
    const calls=job.calls.filter(c=>(c.compute_ns??c.start_ns)<=ns)
    const last=calls.at(-1)
    const answered=calls.findLast(c=>output(job,c,ns))
    return {job,calls,last,answered}
  }
  let selected=null,stage=null,frame=null,identity=''
  function choose(worker,kind=null){
    selected=worker
    stage=kind
    if(frame)paint(frame)
  }
  function paint(f){
    frame=f
    const now=f.ns
    const active=groups.map(group=>{
      const job=group.findLast(j=>j.ts<=now)
      return job?displayed(job,now):null
    })
    const focus=selected??f.focus??active.findLastIndex(a=>a?.job.version===f.version)
    const waiting=selected==null&&active[focus]?.job.version!==f.version
    for(const [i,tab] of tabs.entries()){
      const a=active[i]
      const target=a?.answered||a?.last
      tab.button.disabled=!target
      tab.button.setAttribute('aria-pressed',String(i===focus&&!waiting&&!!target))
      show(tab.status,a?'v'+a.job.version+' · '+(target?names[name(a.job,target)]:tr('准备输入','Preparing')):tr('待命','Ready'))
      const value=target?output(a.job,target,now):''
      const marked=a?.job.discard<=now?tr('已丢弃','Discarded'):null
      const latest=target?value.split('\n').at(-1)||tr('生成中','Computing'):'—'
      show(tab.reply,marked?marked+' · '+latest:latest)
    }
    const {job,calls,last,answered}=waiting?{}:active[focus]||{}
    const call=calls?.find(c=>c.kind===stage)||answered||last
    timeline(job?.version??f.version,f.ns)
    const key=call?job.seq+':'+call.kind+':'+calls.length:''
    if(identity!==key||!call){
      identity=key
      $('phases').replaceChildren()
      $('raw').hidden=!call
      $('image').hidden=call?.kind!=='vision'
      const order=requests[f.version-1]
      const source=order.source==='asr'?tr('最终转写','Final transcript'):tr('文字输入','Text request')
      $('source').textContent=call?'GPU '+d.config.replicas[focus].cuda_index+'   ·   v'+job.version+'   ·   '+tr('请求来自','Request at ')+step(job.step):source+'   ·   v'+f.version
      $('question').textContent=call?piece(call):order.text
      $('prompt').textContent=call?.prompt||''
      $('origin').textContent=call?origins[name(job,call)]:tr('已收到这句话，模型还没有开始这轮推理。','The message has arrived. Inference for this order has not started yet.')
      if(call?.kind==='vision'){
        const path='data/camera/mixed/'+job.seq+'.webp'
        $('input').href=path
        $('input').querySelector('img').src=path
      }else{
        $('input').removeAttribute('href')
        $('input').querySelector('img').removeAttribute('src')
      }
      if(call)for(const phase of calls){
        const b=add($('phases'),'button',names[name(job,phase)])
        b.dataset.kind=phase.kind
        b.setAttribute('aria-pressed',String(phase===call))
        b.onclick=()=>{v.pause();choose(focus,phase.kind)}
      }
    }
    const answer=call?output(job,call,now):''
    show($('answer'),answer||tr('尚未返回','No reply yet'))
    let meaning=''
    if(answer&&call.kind==='vision'){
      const [a,b]=answer.split(' ')
      meaning=a===b?tr('把'+desc[a]+'放回原处。','Return the '+desc[a]+' to its place.'):
        tr(a+' 是'+desc[a]+'，'+b+' 是'+desc[b]+'。',a+' is the '+desc[a]+' and '+b+' the '+desc[b]+'.')
    }
    if(answer&&call.kind==='resolve')meaning=tr('模型补全后的指令将与 RGB 图一起送入下一次调用。','The resolved order accompanies RGB in the next call.')
    if(answer&&call.kind==='plan')meaning=tr('BACK 表示归还，SEND 给出物品和目的地。','BACK returns an item. SEND names an item and its destination.')
    if(answer&&call.kind==='motion')meaning=tr('MOVE 给出区域与高度。CLOSE 闭爪，OPEN 松爪，END 结束。','MOVE gives a region and height. CLOSE and OPEN operate the gripper. END finishes the program.')
    if(answer&&job?.version===3&&job.task==='plan'&&job.calls[0].text==='把牛奶放进篮子里。'){
      meaning=tr('用户说“放回原处”，模型却理解成“放进篮子里”。','The user asked to put the carton back. The model read it as a basket delivery.')
    }
    if(job?.discard<=now)meaning+=tr('这次结果已丢弃。',' This result was discarded.')
    else if(job?.version<f.version&&job?.version!==f.arm)meaning+=tr('已有更新的指令，这一版不能接手。',' A newer request superseded this one.')
    show($('meaning'),meaning)
    const control=steps.get(f.step)?.control
    $('lowLevel').hidden=!control
    $('control').dataset.arm=f.arm
    show($('control'),step(f.step)+(control?'   ·   v'+f.arm+'   '+control.line:tr('   ·   首行动作尚未就绪','   ·   Awaiting the first move')))
    if(!control){show($('position'),'');show($('seven'),'');return}
    const [op,letter,z]=control.line.split(' ')
    const xy=d.regions.book[letter]?.center.slice(0,2).join(', ')
    const location=op==='MOVE'?
      tr('模型选择区域 '+letter+'，高度 '+z+' mm。控制器查到该区域的 XY 为 ('+xy+') mm，来自首帧深度。','The model selects '+letter+' at '+z+' mm. The controller looks up XY ('+xy+') mm using first-frame depth.'):
      op==='CLOSE'?tr('闭合夹爪。','Close the gripper.'):tr('张开夹爪。','Open the gripper.')
    show($('position'),location)
    show($('seven'),tr('平移 3 维、旋转 3 维、夹爪 1 维','3 translation, 3 rotation, 1 gripper')+'\n\nenv.step(['+control.action.join(', ')+'])')
  }
  return {
    paint,
    clear(){selected=stage=null},
    focus(i,kind){selected=i;stage=kind==='check'?'vision':kind}
  }
}


function setup([d,story,wall]){
  const inspector=inputs(d)
  const orders=d.events.filter(e=>e.event==='request')
  const speech=d.events.filter(e=>['voice_start','voice_partial','voice_end','voice_final'].includes(e.event))
  const takeover=orders.map(order=>d.steps.find(row=>row.version===order.version))
  const moves=orders.map(order=>d.events.find(e=>e.version===order.version&&e.kind==='call'))
  let film,points,chart,isReal=false,active=-1,index=-1,until=Infinity,raf=0,serial=0,poster=true
  const alias={'410':'v4','413':'peak','428':'commit'}
  const setURL=()=>{
    if(!film)return
    const next=new URL(location.href)
    if(isReal)next.searchParams.set('mode','real')
    else next.searchParams.delete('mode')
    if($('pause').checked)next.searchParams.set('pause','1')
    else next.searchParams.delete('pause')
    if(!poster&&active>=0&&v.currentTime>0)next.searchParams.set('at',film.cues[active].key)
    else next.searchParams.delete('at')
    if(next.href!==location.href)history.replaceState(null,'',next)
  }
  const armPause=()=>{
    const ahead=film.cues.find(c=>c.at>v.currentTime*1000+3)
    until=$('pause').checked&&ahead?ahead.at:Infinity
  }
  function reveal(button){
    const host=$('points')
    if(!button)return
    if(host.scrollWidth>host.clientWidth+1){
      host.scrollLeft=button.offsetLeft-host.clientWidth/2+button.offsetWidth/2
    }else if(button.offsetTop<host.scrollTop||button.offsetTop+button.offsetHeight>host.scrollTop+host.clientHeight){
      host.scrollTop=button.offsetTop-host.clientHeight/2+button.offsetHeight/2
    }
  }
  function record(f){
    const last=orders.findLast(o=>o.received_ns<=f.ns)
    const clip=speech.findLast(e=>e.ts<=f.ns)
    const recording=clip&&clip.event!=='voice_final'
    const source=last?.source==='asr'?tr('语音','Speech'):tr('文字','Text')
    const task=last?source+' v'+last.version:''
    const owner=f.arm?tr('机械臂执行 v','Arm v')+f.arm:tr('等待首行动作','Awaiting a move')
    const elapsed=last?(f.ns-last.received_ns)/1e6:0
    const commit=last&&f.arm===last.version?takeover[last.version-1]:null
    let input=task
    if(!recording&&last&&f.arm&&f.arm!==last.version){
      const ready=moves[last.version-1]?.received_ns<=f.ns
      input+=ready?tr(' 首行动作已到',' first move ready'):tr(' 待接手',' pending')
    }
    if(recording){
      const part=speech.findLast(e=>e.ts<=f.ns&&e.utterance===clip.utterance&&e.event==='voice_partial')
      input=tr('语音识别中','Listening')+(part?'   '+part.text:'')
    }
    show($('clock'),step(f.step))
    show($('delivery'),input+(task||recording?'   /   ':'')+owner)
    const latency=commit?(commit.begin_ns-last.received_ns)/1e6:elapsed
    const title=commit?tr('送达至接手 ','Request to control '):tr('送达后 ','Since request ')
    show($('delta'),last?(recording?tr('等待最终转写','Awaiting final transcript'):title+latency.toFixed(1)+' ms'):'')
    inspector.paint(f)
  }
  function render(ms){
    if(!film)return
    const played=ms
    if(poster)ms=film.cues.find(c=>c.key==='peak')?.at??ms
    const n=film.cues.findLastIndex(c=>c.at<=ms+.02)
    if(active!==n){
      active=n
      points.forEach((b,i)=>b.setAttribute('aria-current',String(n===i)))
      $('prev').disabled=n<=0
      $('next').disabled=n>=points.length-1
      reveal(points[n])
    }
    chart(ms)
    $('seek').value=Math.floor(played)
    $('seek').style.setProperty('--progress',Math.min(1,played/film.duration)*100+'%')
    show($('elapsed'),clock(played>=film.duration-1?Math.round(film.duration/1000)*1000:played))
    const i=Math.max(0,film.frames.findLastIndex(f=>f.at<=ms+.02))
    if(index!==i){index=i;record(film.frames[i])}
  }
  function go(ms,worker=null,kind=null){
    v.pause()
    until=Infinity
    poster=false
    $('start').hidden=true
    inspector.focus(worker,kind)
    const target=Math.max(0,Math.min(ms,film.duration-1))
    v.currentTime=target/1000
    index=-1
    render(target)
    setURL()
  }
  function chapter(i){
    const cue=film.cues[Math.max(0,Math.min(i,points.length-1))]
    go(cue.at+.1)
  }
  function switchFilm(real,start){
    ++serial
    const request=serial
    const shown=film?.frames[index]
    const prior=film?.cues[active]
    const wasPlaying=!v.paused
    v.pause()
    isReal=real
    film=real?wall:story
    if(start)poster=false
    const target=start??prior?.key
    const chapterIndex=film.cues.findIndex(c=>c.key===target||c.key===alias[target]||String(c.step)===target)
    const nearest=shown?film.frames.findLast(f=>f.ns<=shown.ns):null
    const keepCue=prior&&Math.abs(prior.at-shown?.at)<=5
    const at=poster?0:chapterIndex!==-1&&(start!=null||keepCue)?film.cues[chapterIndex].at:nearest?.at
    $('slow').setAttribute('aria-pressed',String(!real))
    $('real').setAttribute('aria-pressed',String(real))
    $('points').replaceChildren()
    $('points').classList.toggle('wallTime',real)
    points=film.cues.map((c,i)=>{
      const button=add($('points'),'button')
      button.dataset.key=c.key
      add(button,'time',real?(c.at/1000).toFixed(3)+'s':clock(c.at))
      add(button,'span',c[lang])
      button.onclick=()=>chapter(i)
      return button
    })
    chart=window.streamChart({host:$('flow'),d,edited:film.frames,tr,jump:(f,i,seq,kind,at)=>go(at??f.at+.1,i,kind)})
    const words=tr(['','橙汁','牛奶','放回','第一盒'],['','Juice','Milk','Return','First carton'])
    const phaseNames=tr({resolve:'理解',vision:'看图',motion:'动作',check:'复核',plan:'计划'},
      {resolve:'Read',vision:'Vision',motion:'Move',check:'Check',plan:'Plan'})
    for(const b of $('flow').querySelectorAll('button')){
      const {kind,version}=b.dataset
      const token='v'+version
      if(kind==='request')b.textContent=token+'  '+words[version]
      b.dataset.short=phaseNames[kind]||token
    }
    $('duration').textContent=clock(Math.round(film.duration/1000)*1000)
    $('seek').max=film.duration-1
    active=-2
    index=-1
    inspector.clear()
    const file='media/legacy-camera-stream'+(real?'-real':'')+tr('','-en')+'.mp4'
    $('download').href=file
    $('start').hidden=!poster
    if(poster)v.poster='media/legacy-camera-stream-cover'+tr('','-en')+'.webp'
    else v.removeAttribute('poster')
    v.onloadedmetadata=()=>{
      if(serial!==request)return
      v.playbackRate=Number($('speed').value)
      if(at!=null&&at>0)go(at+.1)
      else{render(0);setURL()}
      $('surface').disabled=$('play').disabled=false
      if(wasPlaying)toggle()
    }
    v.src=file
    render(at??0)
  }
  function update(){
    const ms=v.currentTime*1000
    if(!v.paused&&!v.seeking&&ms>=until){go(until+.1);return}
    if(v.readyState>=1)render(ms)
  }
  function tick(){
    update()
    if(!v.paused)raf=requestAnimationFrame(tick)
  }
  function toggle(){
    if(!v.paused){v.pause();return}
    if(v.ended||v.currentTime>=v.duration-.01)go(0)
    poster=false
    $('start').hidden=true
    inspector.clear()
    index=-1
    v.play().catch(report)
  }
  const playback=()=>{
    const name=v.paused?tr('播放','Play'):tr('暂停','Pause')
    label($('play'),name)
    $('surface').setAttribute('aria-label',name)
    $('play').querySelector('path').setAttribute('d',v.paused?'M6 4v16l14-8z':'M5 4h5v16H5z M14 4h5v16h-5z')
  }
  const sound=()=>{
    const muted=v.muted||v.volume===0
    label($('mute'),muted?tr('打开声音','Unmute'):tr('静音','Mute'))
    $('mute').setAttribute('aria-pressed',String(muted))
    $('volume').value=muted?0:v.volume
    $('volume').style.setProperty('--progress',$('volume').value*100+'%')
    $('soundIcon').setAttribute('d',muted?'M16 9l6 6m0-6-6 6':'M16 9a5 5 0 0 1 0 6m3-9a9 9 0 0 1 0 12')
  }
  $('mute').onclick=()=>{
    if(!v.volume){v.volume=1;v.muted=false}else v.muted=!v.muted
    sound()
  }
  $('volume').oninput=e=>{v.volume=Number(e.target.value);v.muted=false;sound()}
  v.onvolumechange=sound
  v.onplay=()=>{playback();armPause();cancelAnimationFrame(raf);tick()}
  v.onpause=()=>{playback();cancelAnimationFrame(raf);update();setURL()}
  for(const name of ['timeupdate','seeked','ended'])v.addEventListener(name,update)
  v.onerror=()=>report(new Error(v.error?.message||'MP4'))
  $('pause').onchange=()=>{armPause();setURL()}
  $('speed').onchange=e=>{v.playbackRate=Number(e.target.value)}
  $('play').onclick=$('surface').onclick=toggle
  $('seek').oninput=e=>go(Number(e.target.value))
  $('prev').onclick=()=>chapter(active-1)
  $('next').onclick=()=>chapter(active+1)
  $('slow').onclick=()=>{if(isReal)switchFilm(false)}
  $('real').onclick=()=>{if(!isReal)switchFilm(true)}
  $('lang').onclick=()=>{
    setURL()
    const next=new URL(location.href)
    next.searchParams.set('lang',tr('en','zh'))
    location.assign(next)
  }
  for(const button of $('zoom').children)button.onclick=()=>{
    $('screen').dataset.pane=button.dataset.pane
    for(const b of $('zoom').children)b.setAttribute('aria-pressed',String(button===b))
  }
  $('expand').onclick=async()=>{
    if(document.fullscreenElement){await document.exitFullscreen();return}
    const box=matchMedia('(min-width:950px) and (min-height:660px)').matches?$('demo'):$('player')
    if(box.requestFullscreen){
      try{await box.requestFullscreen();return}catch{/* use native player */}
    }
    if(v.webkitEnterFullscreen)v.webkitEnterFullscreen()
    else window.open(v.src,'_blank','noopener')
  }
  document.addEventListener('fullscreenchange',()=>{
    label($('expand'),document.fullscreenElement?tr('退出全屏','Exit fullscreen'):tr('全屏','Fullscreen'))
  })
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||/^(INPUT|BUTTON|SELECT|A|SUMMARY)$/.test(e.target.tagName))return
    if(e.key==='ArrowRight')chapter(active+1)
    else if(e.key==='ArrowLeft')chapter(active-1)
    else if(e.key===' ')toggle()
    else return
    e.preventDefault()
  })
  window.addEventListener('resize',()=>{render(v.currentTime*1000);reveal(points[active])})
  playback()
  sound()
  switchFilm(url.searchParams.get('mode')==='real',url.searchParams.get('at'))
}
Promise.all(['mixed/trace','stream','stream-real'].map(get)).then(setup).catch(report)
})()
