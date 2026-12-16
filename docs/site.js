'use strict'
// The static player reads only recorded command and step data. It never connects to the live console.
const $=id=>document.getElementById(id)
const root=document.documentElement, episodes=window.EPISODES
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
const preference=(key,fallback)=>{try{return localStorage.getItem('streamrua.'+key)||fallback}catch{return fallback}}
const remember=(key,value)=>{try{localStorage.setItem('streamrua.'+key,value)}catch{}}
const linkLanguage=new URL(location.href).searchParams.get('lang')
let zh=(linkLanguage||preference('lang',navigator.language)).startsWith('zh')
let dark=preference('theme',matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')==='dark'
const tr=(en,cn)=>zh?cn:en
const icon=(id,symbol,description)=>{
  const el=$(id)
  el.querySelector('use').setAttribute('href','#'+symbol)
  el.setAttribute('aria-label',description)
  el.title=description
}
const fmt=(t,digits=0)=>{
  const ms=Math.max(0,Math.floor(t||0))
  const seconds=String(Math.floor(ms/1000)%60).padStart(2,'0')
  const fraction=digits?'.'+String(ms%1000).padStart(3,'0').slice(0,digits):''
  return String(Math.floor(ms/60000)).padStart(2,'0')+':'+seconds+fraction
}
const english=[
  ['Change target','Reach for juice. Switch after 17 cm. The old approach stays active until milk is approved.','Milk in basket','Pick orange juice.','Wait, get the milk instead.'],
  ['Two revisions','Follow two changes of mind. The arm has to move towards each choice in order.','Juice in basket','Pick orange juice.','Switch to milk.','Actually, make it juice.'],
  ['Pause & resume','Only an explicit pause holds the arm. It settles for twenty ticks and resumes the same task.','One grasp, milk in basket','Pick milk.','Pause.','Resume that task.'],
  ['Return to origin','Change the destination after carrying the milk 8 cm. Keep both pads on the carton until supported.','Milk returned','Pick milk.','Put it back where it was.'],
  ['Swap in hand','The juice has cleared 8 cm. Set it back on the table before reaching for milk.','Juice returned, milk in basket','Pick orange juice.','Put it back and get milk.'],
  ['Ask first','The arm waits for an answer after offering both drinks. The next choice starts a new reach.','Milk selected and placed','Pick orange juice.','Which drinks can I choose?','Milk, into the basket.'],
  ['Switch to voice','Hear the synthetic Mandarin fixture, streamed at its recorded speed. Only the final transcript becomes a request.','One final transcript, milk placed','Pick orange juice.','Actually, milk in the basket.'],
  ['Late result','A test holds the real v2 response until v3 returns. v2 never controls a single step.','Juice placed, v2 discarded','Pick orange juice.','Get milk.','Go back to juice.'],
  ['Add a second','The receiver delays one real action by one second. The arm keeps approaching the first target.','Milk placed after injected delay','Pick orange juice.','Get the milk instead.'],
  ['Four schedules','Four separate runs aligned at request receipt. Step through the same 6.7-second window in trial 01.','Milk placed in all four runs','Pick orange juice.','Wait, get the milk instead.']
]
const chinese=[
  ['中途换目标','向橙汁接近 17 厘米后改口。接到有效动作前，机械臂继续沿原路径前进。','牛奶入篮'],
  ['连续改口','先拿橙汁，改成牛奶，再换回橙汁。两次都需要实际转向。','橙汁入篮'],
  ['暂停再继续','显式暂停，稳定 20 个控制步，再继续原任务。','只抓一次，牛奶入篮'],
  ['放回原位','拿着牛奶移动 8 厘米后改放原处，接触支撑面再松爪。','牛奶回到原位'],
  ['抓起后换物','橙汁已经抬高 8 厘米以上。先把橙汁放稳，再去拿牛奶。','橙汁归位，牛奶入篮'],
  ['先问再选','用户询问时停下，列出两种饮料，等用户选定之后再接近。','确认选择后牛奶入篮'],
  ['文字切语音','合成普通话样本按原时长分块输入。中途转写只作为字幕，定稿后才改指令。','只提交一次定稿，牛奶入篮'],
  ['旧结果晚到','测试让 v2 的真实结果晚于 v3 送达。没有任何一步由 v2 控制。','丢弃 v2，橙汁入篮'],
  ['人为延迟一秒','收件端让一次真实动作晚到一秒。等待期间继续接近原目标。','延迟后牛奶入篮'],
  ['四模式同屏','四个独立回合按收到改口时刻对齐，展示第一组实测中的 6.7 秒。','四个回合均为牛奶入篮']
]
const fixedStep=k=>'#'+String(k).padStart(3,'0')
function armCall(step){
  const call=step[10]
  if(call==='C')return 'C  ·  '+tr('Close gripper','闭合夹爪')
  if(call==='O')return 'O  ·  '+tr('Open gripper','松开夹爪')
  if(call)return call+'  mm'
  return phase(step)
}
function readProgram(key,revision,attempt,step){
  const hash=window.openDecision(key,revision,tr('en','zh'),attempt,step)
  if(!hash)return
  if(location.hash!==hash)history.pushState(null,'',hash)
  $('decisions').scrollIntoView({behavior:'instant',block:'start'})
}
const nameIndex=id=>Number(id.slice(1))-1
const words=id=>(zh?chinese:english)[nameIndex(id)]
const command=(id,c)=>zh?(c.text==='Pause'?'暂停。':c.text):english[nameIndex(id)][c.version+2]
const phase=(s)=>{
  const map={approach:['Reaching','接近'],grip:['Grasping','抓取'],descend:['Descending','下降'],lift:['Lifting','抬起'],carry:['Carrying','搬运'],lower:['Placing','放置'],release:['Releasing','松爪'],retreat:['Withdrawing','撤离'],paused:['Paused','暂停'],clarifying:['Waiting for a choice','等待选择'],clear:['Clearing','避让']}
  return tr(...map[s[3]])+(s[4]?' · '+(s[4]==='juice'?tr('juice','橙汁'):tr('milk','牛奶')):'')
}
const choice=(name,selected,click)=>{
  const b=document.createElement('button')
  b.type='button'
  b.textContent=name
  b.setAttribute('aria-pressed',String(selected))
  b.onclick=click
  return b
}
function at(points,stamp){
  let l=0,r=points.length
  while(l<r){
    const middle=(l+r)>>1
    if(points[middle][0]<=stamp)l=middle+1
    else r=middle
  }
  return Math.max(0,l-1)
}
const take=$('take'), hero=$('heroVideo'), demo=$('demoVideo'), reel=$('reel'), player=$('player')
const inspector=new Inspector($('still'))
function watchClock(element,paint){
  const update=()=>paint(element.currentTime*1000)
  for(const event of ['loadedmetadata','seeked','ended','pause'])element.addEventListener(event,update)
  if(element.requestVideoFrameCallback){
    const callback=(_,meta)=>{
      if(!element.seeking&&!element.paused)paint(meta.mediaTime*1000)
      element.requestVideoFrameCallback(callback)
    }
    element.requestVideoFrameCallback(callback)
  }else element.addEventListener('timeupdate',update)
}
const play=v=>v.play().catch(()=>{})
const toggle=v=>v.paused?play(v):v.pause()
let manualPause=reduced,visible=true
function heroPlayback(){
  if(!manualPause&&visible&&!document.hidden&&demo.paused&&take.paused&&$('layoutVideo').paused&&!window.branchesPlaying?.()&&!player.open)play(hero)
  else hero.pause()
}
function heroControls(){icon('heroToggle',hero.paused?'play':'pause',hero.paused?tr('Play preview','播放预览'):tr('Pause preview','暂停预览'))}
const featured=['D05','D07','D08']
let slot=0,renderAtlas=null,atlas=false,lastFrame=-1
const preview=$('stage'),poster=$('stageCover')
let showPath=true, startAt=null, modelView=false
function featureText(){
  const key=featured[slot]
  const cards=[
    [tr('Change the order<br><em>mid-motion.</em>','已经拿起橙汁，<br><em>还能换成牛奶吗？</em>'),
     tr('The arm has lifted the juice 8 cm when a new request arrives. Watch it return the first carton before it picks up the milk.','夹爪把橙汁抬高了 8 厘米。这时改口，机械臂会先把橙汁放回桌面，等放稳了再去拿牛奶。')],
    [tr('Start with text.<br><em>Switch to voice.</em>','打字下单，<br><em>开口就能改。</em>'),
     tr('A 4.14-second synthetic Mandarin recording interrupts the reach. The system waits for a final transcript while the arm keeps moving.','机械臂接近橙汁时，播放一段 4.14 秒的合成普通话。识别期间机械臂保持运动，只有定稿才会改动请求。')],
    [tr('Three requests.<br><em>Two take effect.</em>','三次指令，<br><em>只有两次接管。</em>'),
     tr('Switch back to juice while the milk request is still running. This test delays delivery of the milk result until the third answer arrives.','改拿牛奶，趁模型还在推理又改回橙汁。这里人为延迟第二条结果的送达，看看它会不会抢回控制权。')]
  ]
  $('featureID').textContent=key
  $('featureName').textContent=words(key)[0]
  $('headline').innerHTML=cards[slot][0]
  $('challenge').textContent=cards[slot][1]
  $('inspect').href='#'+key
  $('heroScrub').setAttribute('aria-label',tr('Replay frame','重放帧'))
  $('showPath').title=tr('Show the gripper path','显示夹爪轨迹')
  $('views').setAttribute('aria-label',tr('Replay camera','重放相机'))
  $('studioView').title=tr('Same controls rendered from an alternate MuJoCo camera','同一回合的动作，由另一台 MuJoCo 相机重新渲染')
  $('modelView').title=tr('Recorded agentview camera. The model also receives two close-ups.','录制的 agentview 全景。模型还会收到两张特写。')
  hero.setAttribute('aria-label',atlas?$('studioView').title:$('modelView').title)
  $('listen').hidden=key!=='D07'
  soundIcon()
  const tabs=featured.map((k,i)=>{
    const b=choice('',i===slot,()=>{feature(i);$('tabs').children[i].focus({preventScroll:true})})
    b.innerHTML='<span>'+k+'</span>'+words(k)[0]
    return b
  })
  $('tabs').replaceChildren(...tabs)
  const {requests,samples}=episodes[key]
  $('heroScrub').max=samples.length-1
  $('ticks').replaceChildren()
  const items=requests.map(r=>{
    const b=document.createElement('button')
    const text=document.createElement('b')
    text.textContent=command(key,r)
    b.innerHTML='<time>'+fmt(Math.round(r.at),2)+'</time><span>v'+r.version+'</span>'
    b.append(text)
    b.onclick=()=>{
      const t=Math.max(0,r.at)
      const i=samples.findIndex(row=>row[0]>=t)
      seekStage(Math.max(0,i))
    }
    if(r.version>1){
      const mark=document.createElement('i')
      mark.style.left=r.at/samples.at(-1)[0]*100+'%'
      $('ticks').append(mark)
    }
    return b
  })
  $('dialogue').replaceChildren(...items)
}
function seekStage(k){
  const key=featured[slot],ms=episodes[key].samples[k][0]
  manualPause=true
  hero.pause()
  if(hero.readyState<1)startAt=k
  else hero.currentTime=(ms+.25)/1000
  heroPaint(ms)
}
function pathPaint(key,k){
  const trace=window.STAGE?.[key]
  const active=atlas&&trace&&showPath&&!preview.hidden
  $('projection').toggleAttribute('hidden',!active)
  if(!active)return
  const recent=trace.samples.slice(Math.max(0,k-24),k+1)
  $('trail').setAttribute('d',recent.map((row,i)=>(i?'L':'M')+row[2]+' '+row[3]).join(''))
  $('trailEnd').setAttribute('cx',recent.at(-1)[2])
  $('trailEnd').setAttribute('cy',recent.at(-1)[3])
}
function heroPaint(ms){
  const key=featured[slot], {samples,requests}=episodes[key]
  if(startAt!==null)ms=samples[startAt][0]
  const k=at(samples,ms+.02),s=samples[k]
  const c=requests.findLast(c=>c.at<=ms)||requests[0]
  if(atlas && !hero.seeking && hero.readyState>=2 && hero.currentSrc.endsWith('/stage-'+key+'.mp4') && k!==lastFrame){
    try {
      renderAtlas??=stagePlayer(preview,hero)
      renderAtlas()
      preview.hidden=false
      poster.hidden=true
      lastFrame=k
    }catch{
      return feature(slot,true,true)
    }
  }
  pathPaint(key,k)
  for(const [i,b] of [...$('dialogue').children].entries()){
    b.setAttribute('aria-current',String(i+1===c.version))
    b.classList.toggle('superseded',i+1<c.version&&!requests[i].commit)
  }
  $('heroCommand').textContent=c.version>s[2]?'v'+c.version+tr(' pending',' 待确认'):'#'+String(s[1]).padStart(3,'0')
  $('heroCall').textContent=armCall(s)
  $('heroAction').dataset.version=s[2]
  $('heroAction').dataset.step=s[1]
  $('heroPhase').textContent=tr('Active','执行中')+'  v'+s[2]+'  ·  '+phase(s)
  $('stepSpeed').textContent=s[5].toFixed(1)+' mm/s'
  const duration=hero.duration*1000||samples.at(-1)[0]+50
  $('heroTime').textContent=fmt(ms,1)+' / '+fmt(duration)
  $('heroScrub').value=k
  $('heroScrub').style.setProperty('--progress',(k/(samples.length-1))*100+'%')
  $('heroScrub').setAttribute('aria-valuetext',fmt(ms,2)+' · '+phase(s))
}
function feature(index,fallback=false,sameStep=false){
  slot=(index+featured.length)%featured.length
  const key=featured[slot]
  // Both MP4s share the same physical steps and wall-clock frame table. Seek
  // by that table, including on a paused frame or a slow metadata load.
  startAt=sameStep?Number($('heroScrub').value):null
  const available=!!window.STAGE?.[key]&&!fallback&&location.protocol!=='file:'
  atlas=available&&!modelView
  $('views').hidden=!available
  $('studioView').setAttribute('aria-pressed',String(atlas))
  $('modelView').setAttribute('aria-pressed',String(!atlas))
  hero.closest('.camera').classList.toggle('original',!atlas)
  $('showPath').hidden=!atlas
  lastFrame=-1
  preview.hidden=true
  hero.classList.toggle('atlas',atlas)
  poster.hidden=!atlas||sameStep
  if(!poster.hidden)poster.src='media/stage-'+key+'.png'
  if(!sameStep)hero.muted=true
  hero.src='media/'+(atlas?'stage-':'')+key+'.mp4'
  featureText()
  heroPaint(0)
  heroPlayback()
}
function soundIcon(){
  icon('listen',hero.muted?'mute':'sound',hero.muted?tr('Hear recording','听原始语音'):tr('Mute','静音'))
}
watchClock(hero,heroPaint)
hero.onloadedmetadata=()=>{
  if(startAt===null)return
  const ms=episodes[featured[slot]].samples[startAt][0]
  startAt=null
  hero.currentTime=(ms+.25)/1000
  heroPlayback()
}
hero.onloadeddata=()=>heroPaint(hero.currentTime*1000)
hero.onerror=()=>{if(atlas)feature(slot,true,true)}
for(const [id,original] of [['studioView',false],['modelView',true]]){
  $(id).onclick=()=>{
    if(original===modelView)return
    modelView=original
    feature(slot,false,true)
  }
}
hero.onplay=hero.onpause=heroControls
hero.onended=()=>{if(!manualPause)feature(slot+1)}
$('heroToggle').onclick=()=>{manualPause=!hero.paused;take.pause();demo.pause();heroPlayback()}
$('heroScrub').oninput=e=>seekStage(+e.target.value)
$('showPath').onclick=()=>{
  showPath=!showPath
  $('showPath').setAttribute('aria-pressed',String(showPath))
  pathPaint(featured[slot],+$('heroScrub').value)
}
$('listen').onclick=()=>{hero.muted=!hero.muted;soundIcon()}
new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;heroPlayback()}).observe($('deck'))
document.addEventListener('visibilitychange',heroPlayback)
$('watch').onclick=()=>{
  demo.pause();take.pause();hero.pause();player.showModal()
  for(const track of reel.textTracks)track.mode=track.language===tr('en','zh')?'showing':'disabled'
  reel.currentTime=0
  play(reel)
}
$('closeFilm').onclick=()=>player.close()
player.addEventListener('click',e=>{if(e.target===player)player.close()})
player.addEventListener('close',()=>{reel.pause();heroPlayback()})
const chapters=episodes.D10.chapters
document.querySelectorAll('.reelLength').forEach(el=>{
  el.textContent=fmt(chapters.at(-1).end_ms).replace(/^0/,'')
})
document.querySelectorAll('[data-start]').forEach((b,i)=>{
  b.dataset.start=chapters[i].start_ms/1000
  b.onclick=()=>{reel.currentTime=+b.dataset.start;play(reel)}
})
const longKeys=Object.keys(window.FILMS)
let longKey=longKeys[0], waitingFor=null
const filmInfo=()=>window.FILMS[longKey]
function paintTake(ms){
  const {chapters,commands,pts_ms,first_step}=filmInfo()
  const call=commands.findLast(c=>pts_ms[c.step-first_step]<=ms+.02)||commands[0]
  const hold=call.kind==='hold'
  $('takeAction').dataset.version=call.version
  $('takeAction').dataset.step=first_step+Math.max(0,pts_ms.findLastIndex(t=>t<=ms+.02))
  $('takeAction').querySelector('b').textContent=hold?tr('Control','显式控制'):'Fast-RUA'
  $('takeCall').textContent='v'+(call.source_version||call.version)+' · '+call.text+(call.text.startsWith('G ')?' mm':'')
  const current=chapters.findLast(c=>c.start_ms<=ms+.02)||chapters[0]
  for(const [i,b] of [...$('takeChapters').children].entries()){
    b.setAttribute('aria-current',String(i+1===current.version))
  }
}
function jumpChapter(c){
  take.pause()
  if(take.readyState<1){
    waitingFor=c
    take.preload='auto'
    if(take.networkState===take.NETWORK_IDLE)take.load()
  }else{
    waitingFor=null
    take.currentTime=(c.start_ms+.25)/1000
    paintTake(c.start_ms)
  }
}
function longText(){
  const data=filmInfo(), lang=tr('en','zh')
  const descriptions={
    story:tr('An unfinished answer, a pause, a voice correction and one last reversal with milk still in hand.','连续改口、持物暂停、语音换单。最后一次反悔时，牛奶还在夹爪里。'),
    inspection:tr('Hold up both cartons for inspection. Return them upright to their original spots and leave the basket empty.','先后提起两盒饮料，持奶暂停验货。最后两盒都要直立放回原位，篮子保持空置。'),
    boomerang:tr('Juice, milk, then juice again. After the cartons cross in view, the juice changes from candidate 2 to 1.','橙汁、牛奶、再换回橙汁。两盒在画面里交换左右位置，同一盒橙汁从候选 2 变成了候选 1。')
  }
  $('takeList').replaceChildren(...longKeys.map((key,i)=>{
    const f=window.FILMS[key]
    const b=choice('',key===longKey,()=>{
      if(key!==longKey)loadTake(key)
      history.replaceState(null,'','#'+key)
      $('takeList').children[i].focus({preventScroll:true})
    })
    b.innerHTML='<span>0'+(i+1)+'</span><b>'+f.title[lang]+'</b><time>'+fmt(f.duration_ms)+'</time>'
    return b
  }))
  take.setAttribute('aria-label',data.title[lang])
  $('takeDescription').textContent=descriptions[longKey]
  $('takeSpecs').textContent=data.replicas+' × 4090   /   '+data.frames+tr(' frames',' 帧')+'   /   '+data.reviews+tr(' reviews',' 次复核')
  $('takeChapters').replaceChildren(...data.chapters.map(c=>{
    const b=document.createElement('button')
    const tag=c.source==='asr'?tr('Voice','语音'):c.source==='control'?tr('Pause','暂停'):'v'+c.version
    b.innerHTML='<time>'+fmt(c.start_ms,2)+'</time><span>'+tag+'</span>'
    const description=document.createElement('b')
    description.textContent=c[lang]
    const status=document.createElement('small')
    status.textContent=c.commit_step?'#'+c.commit_step:tr('Dropped','已过期')
    b.classList.toggle('superseded',!c.commit_step)
    b.append(description,status)
    b.onclick=()=>jumpChapter(c)
    return b
  }))
  paintTake(take.currentTime*1000)
}
function loadTake(key){
  longKey=key
  waitingFor=null
  take.pause()
  take.preload='none'
  take.poster='media/'+key+'.webp'
  take.replaceChildren(...['en','zh'].map(lang=>{
    const t=document.createElement('track')
    t.kind='captions'
    t.label=lang==='en'?'English':'简体中文'
    t.srclang=lang
    t.src='media/'+key+'.'+lang+'.vtt'
    return t
  }))
  take.src='media/'+key+'.mp4'
  $('takeFile').href=take.getAttribute('src')
  $('takeTrace').href='data/traces/'+key+'.json.gz'
  $('takeEvents').href='data/'+key+'.json'
  longText()
}
watchClock(take,paintTake)
$('takeAction').onclick=e=>{
  e.preventDefault()
  take.pause()
  readProgram(longKey,+$('takeAction').dataset.version,undefined,+$('takeAction').dataset.step)
}
take.onloadedmetadata=()=>{if(waitingFor)jumpChapter(waitingFor)}
take.onplay=()=>{demo.pause();hero.pause()}
take.onpause=heroPlayback
let id='D05',pts=[],pos=0
const current=()=>episodes[id]
const grid=()=>id==='D10'
function moment(i){
  if(!grid())return current().samples[i]
  return current().samples[current().grid.samples[i][4]-13]
}
function marker(ms){
  if(grid())return ms-current().requests[1].at-current().grid.alignment_ms[0]
  return ms
}
function controls(){
  const stopped=demo.paused
  icon('demoToggle',stopped?'play':'pause',stopped?tr('Play','播放'):tr('Pause','暂停'))
  icon('volume',demo.muted?'mute':'sound',demo.muted?tr('Unmute','打开声音'):tr('Mute','静音'))
  $('overlayPlay').hidden=!stopped
}
function paint(ms){
  if(!pts.length)return
  pos=at(pts,ms+.02)
  const s=moment(pos)
  if(!s)return
  const req=current().requests.findLast(e=>marker(e.at)<=ms+.05)||current().requests[0]
  const elapsed=pts[pos][0]
  $('scrub').value=pos
  $('scrub').style.setProperty('--progress',(pos/(pts.length-1))*100+'%')
  $('previous').disabled=pos===0
  $('nextFrame').disabled=pos===pts.length-1
  $('stepLabel').hidden=grid()
  $('stepLabel').textContent='#'+String(s[1]).padStart(3,'0')+'  ·  '+phase(s)
  $('demoTime').textContent=fmt(elapsed,2)+' / '+fmt(pts.at(-1)[0]+50)
  $('ownership').innerHTML='<span>'+tr('Request','请求')+' <i>v'+req.version+'</i></span><span>'+tr('Active','执行')+' <i>v'+s[2]+'</i></span>'
  $('demoCall').textContent=armCall(s)
  $('demoAction').dataset.version=s[2]
  $('demoAction').dataset.step=s[1]
  $('demoAction').querySelector('b').textContent=s[10]?'Fast-RUA':tr('Control','控制器')
  $('speed').textContent=s[5].toFixed(1)+' mm/s'
  $('plotCursor').setAttribute('transform','translate('+Math.min(279,elapsed/pts.at(-1)[0]*280)+' 0)')
  $('requests').querySelectorAll('button').forEach(b=>{
    b.setAttribute('aria-current',String(+b.dataset.version===req.version))
  })
}
function seek(i){
  demo.pause()
  const k=Math.max(0,Math.min(pts.length-1,i))
  const t=pts[k][0]
  // Seek strictly inside this frame even in a multi-camera union with a 1 ms interval.
  inspector.render(id,k)
  demo.currentTime=(t+.25)/1000
  paint(t)
}
function stepToRequest(r){
  if(r.version===1)return seek(0)
  const target=marker(r.at)
  const n=pts.findIndex(row=>row[0]>=target)
  seek(n<0?pts.length-1:n)
}
function details(){
  const info=words(id)
  $('chosenID').textContent=id+'   /   '+(grid()?tr('4 runs','四个回合'):'stream-4')
  $('demoName').textContent=info[0]
  $('demoDesc').textContent=info[1]
  $('outcome').textContent='✓ '+info[2]
  $('native').textContent=tr('Native milk predicate','原生牛奶入篮判据')+'  ·  '+(current().native?tr('true','真'):tr('false','假'))
  $('measureLabel').textContent=grid()?tr('stream-4 speed','四卡速度'):tr('Gripper speed','末端速度')
  $('volume').hidden=id!=='D07'
  $('runID').textContent=grid()?current().comparison+'  /  01':current().run
  $('trace').href='data/traces/'+id+'.json.gz'
  $('requests').replaceChildren()
  $('markers').replaceChildren()
  for(const r of current().requests){
    const b=document.createElement('button')
    b.dataset.version=r.version
    b.onclick=()=>stepToRequest(r)
    const code=document.createElement('small'),text=document.createElement('b')
    code.textContent='v'+r.version
    text.textContent=command(id,r)
    b.append(code,text)
    b.title=tr('Jump to request','跳到指令')+'  '+fmt(Math.max(0,marker(r.at)),3)
    $('requests').append(b)
    if(r.version>1){
      const dot=document.createElement('i')
      dot.style.left=(marker(r.at)/pts.at(-1)[0]*100)+'%'
      $('markers').append(dot)
    }
  }
  const jump=$('jumps')
  jump.replaceChildren()
  const change=current().requests.at(-1)
  const go=(label,step)=>{
    if(!step)return
    const b=document.createElement('button')
    b.textContent=label+'  #'+step
    b.onclick=()=>seek(pts.findIndex((_,i)=>moment(i)[1]===step))
    jump.appendChild(b)
  }
  go(tr('Commit','交接'),change.commit)
  go(tr('Turn','转向'),change.turn_step)
  const coords=pts.map((p,i)=>(p[0]/pts.at(-1)[0]*280).toFixed(2)+','+(54-Math.min(1,moment(i)[5]/260)*50).toFixed(1)).join(' ')
  $('plot').innerHTML='<path stroke="#35445a" d="M0 54H280M0 28H280" stroke-width=".8"/><polyline stroke="#73e2c2" points="'+coords+'"/><path id="plotCursor" stroke="#fff" d="M0 1V57"/>'
  controls();paint(demo.currentTime*1000)
}
function choices(){
  tiles()
  const items=$('choices')
  items.replaceChildren()
  for(const key of Object.keys(episodes)){
    const b=choice('',id===key,()=>{
      if(id!==key){
        history.replaceState(null,'','#'+key)
        select(key)
        play(demo)
      }else toggle(demo)
    })
    const num=document.createElement('b')
    num.textContent=key
    b.append(num,words(key)[0])
    items.append(b)
  }
  const active=items.querySelector('[aria-pressed=true]')
  if(items.scrollWidth>items.clientWidth)items.scrollLeft=active.offsetLeft-items.offsetLeft-10
}
function select(key){
  inspector.clear()
  id=key;pos=0;demo.pause()
  pts=grid()?current().grid.samples.map(row=>[row[0]-current().grid.alignment_ms[0]]):current().samples
  $('scrub').max=pts.length-1
  demo.muted=true
  demo.src='media/'+id+'.mp4'
  demo.preload='auto'
  choices();details();paint(0)
}
watchClock(demo,paint)
demo.onpause=()=>{controls();heroPlayback()}
demo.onplay=()=>{take.pause();inspector.clear();controls();heroPlayback()}
demo.onended=controls
demo.onvolumechange=controls
$('overlayPlay').onclick=$('demoToggle').onclick=demo.onclick=()=>toggle(demo)
$('nextFrame').onclick=()=>seek(pos+1)
$('previous').onclick=()=>seek(pos-1)
$('scrub').oninput=e=>seek(+e.target.value)
$('volume').onclick=()=>{demo.muted=!demo.muted}
$('fullscreen').onclick=async()=>{
  try{
    if(document.fullscreenElement)await document.exitFullscreen()
    else if(demo.requestFullscreen){demo.controls=true;await demo.requestFullscreen()}
    else demo.webkitEnterFullscreen()
  }catch{demo.controls=true}
}
document.addEventListener('fullscreenchange',()=>{demo.controls=Boolean(document.fullscreenElement)})
document.querySelector('.theater').addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(pos+(e.key==='ArrowLeft'?-1:1))}
})
function route(){
  const key=location.hash.slice(1)
  const branch=key.match(/^branch\/(juice|milk)(?:\/(\d{1,4}))?$/)
  if(branch&&window.openBranches){
    window.openBranches(branch[1],branch[2]?Number(branch[2]):undefined)
    $('branches').scrollIntoView({behavior:'instant'})
    return
  }
  const layout=key.match(/^layout\/([1-6])\/(normal|reversed)(?:\/([1-8]))?$/)
  if(layout&&window.openLayout){
    window.openLayout(+layout[1],layout[2]==='reversed',+layout[3]||0)
    $('layouts').scrollIntoView({behavior:'instant'})
    return
  }
  const evidence=key.match(/^action\/([a-zA-Z0-9-]+)\/(\d+)\/(\d+)(?:\/(\d+))?$/)
  const step=key.match(/^step\/([a-zA-Z0-9-]+)\/(\d+)$/)
  const display=key.match(/^display\/([A-Za-z0-9_-]+)$/)
  if(display&&window.PRESENTATION?.some(r=>r.run===display[1])){
    window.renderDisplay(zh,display[1])
    $('displayTiming').scrollIntoView({behavior:'instant'})
    return
  }
  const pair=key.match(/^trial\/(D08|D10)\/(\d+)$/)
  if(pair&&window.MEASUREMENTS?.timelines?.some(r=>r.case===pair[1]&&r.trial===Number(pair[2]))){
    tab=pair[1]==='D08'?1:0
    results()
    window.renderPairs(pair[1],zh,Number(pair[2]))
    $('pairs').scrollIntoView({behavior:'instant'})
  }else if(evidence){
    readProgram(evidence[1],+evidence[2],+evidence[3],Number(evidence[4]))
  }else if(step){
    showStep(step[1],+step[2])
  }else if(Object.hasOwn(episodes,key)){
    openDemo(key)
  }else if(longKeys.includes(key)){
    loadTake(key)
    $('long').scrollIntoView({behavior:'instant'})
  }
}
function showStep(key,n){
  if(longKeys.includes(key)){
    if(longKey!==key)loadTake(key)
    const start_ms=filmInfo().pts_ms[n-filmInfo().first_step]
    if(start_ms==null)return
    jumpChapter({start_ms})
    take.scrollIntoView({behavior:'instant',block:'center'})
  }else if(Object.hasOwn(episodes,key)){
    if(id!==key)select(key)
    const index=pts.findIndex((_,i)=>moment(i)[1]===n)
    if(index<0)return
    const target=location.hash
    const jump=()=>{if(id===key && location.hash===target)seek(index)}
    if(demo.readyState>=1)jump()
    else demo.addEventListener('loadedmetadata',jump,{once:true})
    document.querySelector('.theater').scrollIntoView({behavior:'instant',block:'center'})
  }
}
window.addEventListener('hashchange',route)
function openDemo(key,playNow=false){
  history.replaceState(null,'','#'+key)
  select(key)
  document.querySelector('.theater').scrollIntoView({behavior:'instant',block:'center'})
  if(playNow)play(demo)
}
$('inspect').onclick=e=>{
  e.preventDefault()
  const key=featured[slot]
  openDemo(key)
  const jump=()=>{if(id===key)stepToRequest(current().requests[1])}
  if(demo.readyState>=1)jump()
  else demo.addEventListener('loadedmetadata',jump,{once:true})
}
for(const name of ['heroAction','demoAction']){
  $(name).onclick=event=>{
    event.preventDefault()
    if(name==='heroAction'){manualPause=true;hero.pause()}else demo.pause()
    readProgram(name==='heroAction'?featured[slot]:id,+$(name).dataset.version,undefined,+$(name).dataset.step)
  }
}
document.querySelector('.credits a').onclick=e=>{
  e.preventDefault()
  manualPause=true
  hero.pause()
  readProgram(featured[slot],+$('heroAction').dataset.version,undefined,+$('heroAction').dataset.step)
}
$('watchCover').onclick=()=>$('watch').click()
let tilesInitialized=false
function tiles(){
  const box=$('tiles')
  if(!tilesInitialized){
    for(const key of Object.keys(episodes)){
      const b=choice('',key===id,()=>openDemo(key,true))
      b.dataset.key=key
      b.innerHTML='<img loading="lazy" alt="" src="media/'+key+'.webp"><span></span>'
      b.onpointerenter=e=>{
        if(reduced||e.pointerType==='touch')return
        const v=document.createElement('video')
        v.playsInline=true;v.muted=true;v.loop=true
        v.src='media/'+key+'.mp4'
        v.onloadedmetadata=()=>{v.currentTime=Math.max(0,episodes[key].requests[1].at/1000-.45)}
        v.onplaying=()=>{if(v.isConnected)b.dataset.playing='true'}
        b.append(v)
        play(v)
      }
      b.onpointerleave=()=>{
        b.dataset.playing='false'
        for(const v of b.querySelectorAll('video')){
          v.pause();v.removeAttribute('src');v.load();v.remove()
        }
      }
      box.append(b)
    }
    tilesInitialized=true
  }
  for(const b of box.children){
    const key=b.dataset.key
    b.setAttribute('aria-pressed',String(key===id))
    b.querySelector('span').innerHTML='<b>'+key+'</b>'+words(key)[0]
  }
}
const navLinks=[...$('nav').querySelectorAll('a')]
function navigation(){
  document.body.classList.toggle('moving',scrollY>14)
  let link=navLinks.findLast(a=>document.querySelector(a.hash).getBoundingClientRect().top<150)||navLinks[0]
  if(window.scrollY+innerHeight>=document.documentElement.scrollHeight-20)link=navLinks.at(-1)
  for(const a of navLinks){
    a.classList.toggle('current',a===link)
    if(a===link)a.setAttribute('aria-current','location')
    else a.removeAttribute('aria-current')
  }
}
window.addEventListener('scroll',navigation,{passive:true})
let method=0,tab=0,guide=0
const anchor=(url,label)=>'<a href="'+url+'">'+label+' ↗</a>'
function methods(){
  const {D01:one,D08:burst}=episodes
  const change=one.requests[1],revision=burst.requests[1]
  const command=window.DECISIONS.episodes.D01.commands.find(c=>c.version===change.version&&c.accepted)
  const generation=one.programs.find(g=>g.seq===command.seq)
  const late=one.samples.filter(s=>s[1]>=change.commit&&s[2]<change.version).length
  const steps=[
    [tr('Continuous visual checks','运动中持续看新画面'),
     tr(`Fast-RUA reads a full frame and two carton crops. D01 includes ${one.reviews} checks of distinct moving frames. Conflicting evidence triggers a recheck before the fingers close or release.`,
        `Fast-RUA 每次都看全景和两张特写。D01 在运动中复核了 ${one.reviews} 张不同的画面。如果复核结果出现冲突，闭爪或松爪前需要再次确认。`),
     '#decisions',tr('Inspect the D01 inputs and scores','查看 D01 输入和原始分数')],
    [tr('Dedicated inference workers','分工明确的低延迟推理'),
     tr('Two prewarmed workers review motion. Two more take user requests. In D08, v3 starts while v2 is still running. CUDA Graphs replay image processing, DeltaNet and single-token decoding on fresh inputs.',
        '两张卡错峰复核画面，另外两张卡接收用户指令。D08 中 v2 还在推理时，v3 已经启动。CUDA Graph 用新输入重放视觉编码、DeltaNet 和单步解码。'),
     'data/traces/D08.json.gz',tr('Download the D08 timing trace','下载 D08 时序记录')],
    [tr('Streaming motion commands','逐行生成动作，平滑接管'),
     tr(`The old plan advanced for ${change.previous_steps} more steps in D01. The first complete waypoint passed validation, then a ${change.join_cycles}-step quintic curve redirected the arm. The model kept writing the remaining commands.`,
        `D01 改口后，原计划又走了 ${change.previous_steps} 步。首个完整航点通过校验后，机械臂用 ${change.join_cycles} 个控制周期的五次曲线平滑转向。此时模型还在生成后续动作。`),
     '#decisions',tr('See every generated command','逐行核对生成和执行')],
    [tr('KV cache across requests','多次改口复用 KV 缓存'),
     tr('Each worker retains complete 64-token blocks from the fixed motion prompt. It saves attention keys and values, DeltaNet recurrence and convolution state. The latest image, user text, coordinates and generated tokens stay separate.',
        '动作提示词中不变的系统段以 64 个 token 为一组缓存。每个副本保留注意力的键和值、DeltaNet 递归状态和卷积状态。新画面、用户指令、坐标和每次生成的动作都独立处理。'),
     'data/episodes.json',tr('Inspect prefix hits and timings','查看缓存命中和耗时')]
  ]
  const list=$('methodList'), panel=$('methodFigure')
  list.replaceChildren()
  steps.forEach(([name,description,href,action],i)=>{
    const b=document.createElement('button')
    b.setAttribute('aria-expanded',String(method===i))
    b.innerHTML=name+'<span>'+(i===method?'−':'+')+'</span>'
    b.onclick=()=>{method=i;methods();list.querySelectorAll('button')[i].focus({preventScroll:true})}
    list.append(b)
    if(method===i){
      const p=document.createElement('p')
      p.innerHTML=description+'<br>'+anchor(href,action)
      if(href==='#decisions')p.querySelector('a').onclick=e=>{
        e.preventDefault()
        readProgram('D01',change.version)
      }
      list.append(p)
    }
  })
  const head=(name,detail)=>'<header><b>'+name+'</b><span>'+detail+'</span></header>'
  const info=(label,value)=>'<div class="diagramRow"><span>'+label+'</span><code>'+value+'</code></div>'
  if(method===0){
    const crops=command.proposals.map((p,i)=>{
      const number=String(i+1),active=command.selected===number
      const name=p.body==='milk_1'?tr('milk','牛奶'):tr('orange juice','橙汁')
      return {
        img:'<img class="'+(active?'selected':'')+'" alt="'+number+'" src="media/D01-v2-crop-'+number+'.png">',
        row:info(tr('Choice ','候选 ')+number+' · '+name,command.logits[number].toFixed(3)+(active?'  ✓':''))
      }
    })
    panel.innerHTML=head('D01  /  '+fixedStep(command.step),tr('Visual input · v2','视觉输入 · v2'))+
      '<div class="cameras"><img alt="agentview" src="media/D01-v2-scene.png">'+crops.map(e=>e.img).join('')+'</div>'+
      '<div>'+crops.map(e=>e.row).join('')+'</div>'+
      '<div class="note">'+tr('Raw scores for the two carton tokens. The model saw numbered crops.','两种饮料对应的 token 原始分数。输入特写按编号排列。')+'</div>'
  }else if(method===1){
    const from=-600,to=900
    const jobs=Array.from({length:4},()=>[])
    for(const [worker,begin,end,version,kind] of burst.forwards){
      const a=begin-revision.at,b=end-revision.at
      if(a<to&&b>from)jobs[worker].push([a,b,version,kind])
    }
    for(const arm of burst.programs){
      const a=arm.start_ms-revision.at,b=arm.ready_ms-revision.at
      if(a<to&&b>from)jobs[arm.worker].push([a,b,arm.version,'arm'])
    }
    const chart=jobs.map((items,i)=>{
      const versions=items.filter(j=>j[3]==='command').map(j=>'v'+j[2])
      const label=versions.length?tr('Request ','用户改口 ')+versions.join(' · '):tr('Visual check','视觉复核')
      return '<div class="device">GPU '+i+'<i>'+items.map(([a,b,v,kind])=>'<span class="'+kind+'" title="v'+v+' · '+kind+' · '+Math.round(a)+' … '+Math.round(b)+' ms" style="left:'+((a-from)/(to-from)*100)+'%;width:'+((b-a)/(to-from)*100)+'%"></span>').join('')+'</i><small>'+label+'</small></div>'
    })
    panel.innerHTML=head('D08  /  4 × 4090',tr('Vision + first waypoint','视觉前向与首条动作'))+chart.join('')+
      '<div class="note">'+tr('−600 to +900 ms from v2. Solid bars show vision. Stripes mark generation up to the first waypoint. The test delays delivery of v2.','相对 v2 收件前 600 到之后 900 毫秒。实色表示视觉前向，斜纹表示首个航点的生成。测试在收件端延后 v2。')+'</div>'
  }else if(method===2){
    const when=stamp=>'+'+(stamp-change.at).toFixed(1)+' ms'
    const overlap=change.during_forward.map(fixedStep).join(' · ')
    panel.innerHTML=head('D01  /  v1 → v2','20 Hz')+'<div>'+
      info(tr('New request','收到改口')+' · '+fixedStep(change.step),'0 ms')+
      info(tr('First XYZ returned','首个 XYZ 返回'),when(change.returned))+
      info(tr('First v2 step','首次提交 v2')+' · '+fixedStep(change.commit),when(change.start))+
      info(tr('Physical turn','实际转向')+' · '+fixedStep(change.turn_step),when(change.turn))+
      info(tr('Old actions after handover','交接后旧动作提交'),late)+'</div>'+
      '<div class="note">'+tr('Full physics steps within the visual forward pass','完整落在视觉前向内的物理步')+'　'+(overlap||'—')+'</div>'
  }else{
    panel.innerHTML=head('D01  /  v2  ·  GPU '+generation.worker,'Fast-RUA-4B-SFT')+'<div>'+
      info(tr('Reused system tokens','复用的系统 token'),generation.reused_tokens+' / '+generation.prompt_tokens)+
      info(tr('Fresh tokens','当次重算 token'),generation.prompt_tokens-generation.reused_tokens)+
      info(tr('First motion token','动作首 token'),generation.first_token_ms.toFixed(1)+' ms')+
      info(tr('First full waypoint','首个完整航点'),generation.first_call_ms.toFixed(1)+' ms')+
      info(tr('Complete program','整段生成'),generation.full_ms.toFixed(1)+' ms')+'</div>'+
      '<div class="note">'+tr('Times start at the motion prompt. Camera capture and visual selection come first.','从动作提示词开始计时。此前的画面采样与视觉选择单独计量。')+'</div>'
  }
}
let statistic='p95'
let metric=4,scrubStep=window.MOTION.series.D01.commit
function motionLab(){
  const {start,end,series}=window.MOTION
  const labels={straight:tr('Straight reach','同速直行'),cut:tr('Hard switch','硬切'),D01:tr('Smooth handover','平滑交接')}
  const names=[tr('Speed','速度'),tr('Acceleration','加速度'),tr('Jerk','加加速度')]
  const unit=['mm/s','m/s²','m/s³'][metric-2]
  const colors=['var(--muted)','var(--accent)','var(--secondary)']
  const modes=Object.keys(labels)
  const width=720,height=222,margin=9
  const x=step=>margin+(width-2*margin)*(step-start)/(end-start)
  const peak=mode=>Math.max(...series[mode].samples.map(s=>s[metric]))
  const high=Math.max(...modes.map(peak))
  const y=value=>height-margin-(height-2*margin)*value/high
  const value=(mode,step)=>series[mode].samples[step-start][metric]
  const places=metric===2?1:2
  $('motionText').textContent=tr(
    `Three runs share the same images, actions and states up to step ${start}. Drag through steps ${start}–${end} to compare measured gripper motion. The straight run receives no correction.`,
    `三条轨迹在第 ${start} 步及之前的画面、动作和物理状态完全一致。拖动滑块，比较第 ${start} 到 ${end} 步的末端实测运动。直行回合不发改口指令。`)
  $('motionUnit').textContent=unit
  $('motionMetric').replaceChildren(...names.map((label,i)=>choice(label,metric===i+2,()=>{
    metric=i+2;motionLab();$('motionMetric').children[i].focus({preventScroll:true})
  })))
  const chart=$('motionChart')
  const key='motion'
  const paths=modes.map((mode,i)=>{
    const points=series[mode].samples.map(s=>x(s[0])+','+y(s[metric])).join(' ')
    const dash=['5 6','',''][i]
    return '<polyline points="'+points+'" stroke="'+colors[i]+'" stroke-width="3" stroke-dasharray="'+dash+'" fill="none" stroke-linejoin="round"/>'+
      '<circle id="'+key+mode+'" r="5" stroke="var(--paper)" stroke-width="2" fill="'+colors[i]+'"/>'
  })
  const grid=[0,.25,.5,.75,1].map(t=>'<path d="M9 '+y(t*high)+' H711" stroke="var(--line)" stroke-width="1"/>')
  const ticks=modes.filter(k=>series[k].commit).map((k,i)=>{
    const n=series[k].commit
    return '<path d="M'+x(n)+' 3 V219" stroke="'+colors[i+1]+'" opacity=".6" stroke-dasharray="2 6"/>'
  })
  chart.innerHTML='<svg viewBox="0 0 720 222" aria-hidden="true">'+grid.join('')+ticks.join('')+'<path id="motionCursor" d="M0 1 V221" stroke="var(--ink)" stroke-width="1.5"/>'+paths.join('')+'</svg>'
  const slider=$('motionSlider')
  slider.min=start;slider.max=end;slider.value=scrubStep
  slider.setAttribute('aria-label',tr('Physics step','物理步'))
  $('motionFirst').textContent=fixedStep(start)
  $('motionLast').textContent=fixedStep(end)
  $('motionReadout').textContent=names[metric-2]+'  /  '+unit
  $('motionValues').innerHTML=modes.map((m,i)=>'<div><span style="--series:'+colors[i]+'">'+labels[m]+'</span><code id="motionVal'+m+'"></code><small>'+tr('Peak ','峰值 ')+peak(m).toFixed(places)+'</small></div>').join('')
  const cut=series.cut,smooth=series.D01
  $('motionNote').textContent=tr(
    `The dashed verticals mark the first new action. Hard switch at #${cut.commit}, smooth handover at #${smooth.commit}. They turned at ${cut.turn_ms.toFixed(0)} and ${smooth.turn_ms.toFixed(0)} ms respectively. Each is a single run.`,
    `竖虚线标出首次提交。硬切为第 ${cut.commit} 步，平滑交接为第 ${smooth.commit} 步。实际转向分别耗时 ${cut.turn_ms.toFixed(0)} 和 ${smooth.turn_ms.toFixed(0)} 毫秒。每条曲线对应一次实测。`)
  function paintStep(step){
    scrubStep=step
    $('motionCursor').setAttribute('transform','translate('+x(step)+' 0)')
    $('motionStep').textContent=fixedStep(step)
    slider.value=step
    slider.setAttribute('aria-valuetext',fixedStep(step)+' · '+labels.D01+' '+value('D01',step).toFixed(places)+' '+unit)
    for(const m of modes){
      $(key+m).setAttribute('cx',x(step))
      $(key+m).setAttribute('cy',y(value(m,step)))
      $('motionVal'+m).textContent=value(m,step).toFixed(places)
    }
  }
  slider.oninput=e=>paintStep(Number(e.target.value))
  const point=e=>{
    const rect=chart.getBoundingClientRect()
    const pos=((e.clientX-rect.left)/rect.width*width-margin)/(width-2*margin)
    paintStep(Math.max(start,Math.min(end,Math.round(start+(end-start)*pos))))
  }
  chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);point(e)}
  chart.onpointermove=e=>{if(e.pointerType==='mouse'||chart.hasPointerCapture(e.pointerId))point(e)}
  paintStep(scrubStep)
}
function results(){
  const raw=window.MEASUREMENTS,box=$('experiment')
  $('sources').hidden=!raw
  $('pairProgress').hidden=true
  if(!raw){
    box.textContent=tr('The paired benchmark is still running. The recordings above remain available.','四模式正式对照正在运行，实速录像和逐步重放已可查看。')
    return
  }
  const k=tab?'D08':'D10',data=raw.measurements[k]
  const coverage=raw.timelines.length
  const complete=raw.comparison_checks.all_started&&coverage===160
  $('pairProgress').hidden=complete
  if(!complete)$('pairProgress').textContent=tr(
    `In progress · ${coverage} of 160 runs recorded. The table includes every recorded run. Wait for the complete paired set before comparing modes.`,
    `中期记录 · 已采集 ${coverage} / 160 个回合。表格保留所有已测样本，完整配对后再比较各模式表现。`)
  $('pairCoverage').textContent=complete
    ?tr('20 trials per mode. D08 is a separate concurrent revision experiment.','每种模式各 20 次。D08 是独立的并发改口实验。')
    :tr('Each row shows its own sample size. D08 and D10 are separate experiments.','各行分别显示当前样本量。D08 和 D10 分开统计。')
  window.renderPairs?.(k,zh)
  const columns=tab
    ? ['returned_ms','queue_ms','forward_ms','arm_first_call_ms','v2_v3_inference_overlap_ms','control_gap_ms']
    : ['turn_ms','ready_to_commit_ms','queue_ms','forward_ms','arm_first_call_ms','control_gap_ms']
  const names={
    returned_ms:tr('v3 response','v3 返回'),queue_ms:tr('Queue','排队'),
    forward_ms:tr('Vision','视觉前向'),v2_v3_inference_overlap_ms:tr('Overlap','推理重叠'),
    arm_first_call_ms:tr('First XYZ','生成首个 XYZ'),control_gap_ms:tr('Step gap','步间隔'),
    turn_ms:tr('Physical turn','实际转向'),ready_to_commit_ms:tr('Return to commit','返回至交接')
  }
  const modes=['serial-1','event-1','stream-1','stream-4']
  const number=v=>Number.isFinite(v)?v.toFixed(1):(v==='inf'?'∞':'—')
  const max=Math.max(...modes.map(m=>data[m][columns[0]][statistic]).filter(Number.isFinite),1)
  const reference=data['stream-4']
  const text=tab?
    tr(`v3 requests the original object during v2 inference. No turn is expected. ${reference.paired} of ${reference.n} groups match at v2. The v3 frame matches across all four modes in ${reference.last_matched} groups. Overlap is measured from each visual forward start to the first complete action returned.`,
       `v2 还在推理时，v3 要求改回原目标，因此不计转向。共 ${reference.n} 组，v2 输入在四种模式间匹配 ${reference.paired} 组，v3 输入匹配 ${reference.last_matched} 组。重叠列按视觉前向开始到首个完整动作返回之间的时段求交集。`):
    tr(`${reference.paired} of ${reference.n} groups match on state, inputs and model configuration. Step gaps cover the step just before the request through five steps after the turn. Serial mode deliberately blocks the simulation. The full run includes a maximum gap of ${number(reference.full_gap_ms.max)} ms in stream-4.`,
       `${reference.n} 组中有 ${reference.paired} 组的状态、输入和模型配置匹配。步间隔从收件前一步统计到实际转向后五步。串行模式有意阻塞仿真。四卡流式全回合的最大间隔是 ${number(reference.full_gap_ms.max)} 毫秒。`)
  const intro=tr('First XYZ measures generation after vision. Queueing, camera time and display latency are separate.',
                 '首个 XYZ 从视觉判断后的动作生成开始计时。排队、画面采样和网页呈现分别计量。')
  box.innerHTML='<div class="selectrow"><div class="picks" id="benchmarkTabs"></div><div class="scoregroup"><small>RTX 4090　/　ms</small><div class="picks" id="summaryPick"></div></div></div><div class="tablebox" tabindex="0"><table><thead><tr><th>'+tr('Mode','模式')+'</th>'+columns.map(key=>'<th>'+names[key]+'</th>').join('')+'<th>'+tr('Success','成功')+'</th></tr></thead><tbody>'+
    modes.map(mode=>{
      const d=data[mode]
      return '<tr><td><code>'+mode+'</code></td>'+columns.map((key,i)=>{
        const metric=d[key],value=metric[statistic]
        const field=i===0?'<div class="bar"><i style="width:'+Math.round((Number(value)||0)/max*96)+'px"></i>'+number(value)+'</div>':number(value)
        return '<td title="p50 '+number(metric.p50)+' ms　p95 '+number(metric.p95)+' ms　max '+number(metric.max)+' ms　n='+metric.n+'">'+field+'</td>'
      }).join('')+'<td>'+d.success+' / '+d.n+'</td></tr>'
    }).join('')+'</tbody></table></div><p class="resultNote">'+text+' '+intro+'</p>'
  ;[tr('D10 · One revision','D10 · 单次改口'),tr('D08 · Concurrent','D08 · 连续改口')].forEach((name,i)=>{
    $('benchmarkTabs').append(choice(name,i===tab,()=>{tab=i;results();$('benchmarkTabs').children[i].focus({preventScroll:true})}))
  })
  ;['p50','p95','max'].forEach((name,i)=>{
    $('summaryPick').append(choice(name,name===statistic,()=>{statistic=name;results();$('summaryPick').children[i].focus({preventScroll:true})}))
  })
}
function setup(){
  const options=[
    [tr('Preview','预览'),tr('In a local checkout, open the recordings using Python 3. No installation or GPU required.','进入项目目录，用 Python 3 预览网站和录像。无需安装模型，也无需 GPU。'),'./run.sh preview\n# http://127.0.0.1:8080/'],
    [tr('CPU replay','物理重放'),tr('Ubuntu 22.04 x86-64, Python 3.10 and uv. Rebuild the scene and check every D05 action and pixel against the recording.','准备 Ubuntu 22.04 x86-64、Python 3.10 和 uv。重建场景，逐步检查 D05 的控制和每张原始画面。'),'./run.sh setup sim\n./run.sh doctor\n./run.sh replay D05 --all-frames'],
    [tr('Live','交互'),tr('Use four free RTX 4090 cards for the reference mode. Use stream-1 on one card. Text works with voice disabled.','参考模式需要四张空闲 RTX 4090，单卡可用 stream-1。默认关闭语音，文字可独立使用。'),'./run.sh setup\n./run.sh weights --download\n./run.sh doctor --model --gpus 4\n./run.sh live --mode stream-4\n# http://127.0.0.1:8765/'],
    [tr('Voice','语音'),tr('After live setup, add local Mandarin transcription. Hold the mic button and release to submit. Transcripts stay in the run log.','完成交互安装后加装本地普通话识别。按住麦克风说话，松开发送。转写文字保留在运行日志中。'),'./run.sh setup voice\n./run.sh doctor --voice\n./run.sh live --voice']
  ]
  $('setupPicker').replaceChildren(...options.map(([name],i)=>choice(name,i===guide,()=>{guide=i;setup()})))
  $('setupNote').textContent=options[guide][1]
  $('terminalTitle').textContent=options[guide][0]+'  /  bash'
  $('commands').textContent=options[guide][2]
}
$('copy').onclick=async()=>{
  const copied=()=>{icon('copy','tick',tr('Copied','已复制'));setTimeout(()=>icon('copy','copy',tr('Copy','复制')),1600)}
  try{await navigator.clipboard.writeText($('commands').textContent);copied()}
  catch{
    const range=document.createRange();range.selectNodeContents($('commands'))
    getSelection().removeAllRanges();getSelection().addRange(range)
    if(document.execCommand('copy'))copied()
  }
}
function theme(){
  root.dataset.theme=dark?'dark':'light'
  icon('theme',dark?'sun':'moon',tr('Toggle theme','切换主题'))
}
function language(){
  root.lang=zh?'zh-CN':'en'
  $('lang').textContent=tr('中文','EN')
  document.querySelectorAll('[data-zh]').forEach(el=>{
    el.dataset.en??=el.textContent
    el.textContent=zh?el.dataset.zh:el.dataset.en
  })
  document.title='Skydive StreamRUA · '+tr('Change the plan while the robot moves','移动中的机械臂，随时改口')
  $('guideLink').href=tr('guide.html?lang=en','guide.html?lang=zh')
  for(const a of document.querySelectorAll('.gpuLink'))a.href='gpu.html?lang='+tr('en','zh')+a.hash
  for(const a of document.querySelectorAll('.fourLink'))a.href='four.html?lang='+tr('en','zh')+a.hash
  $('ordersSide').href='choices.html?lang='+tr('en','zh')+'#original/7'
  $('cameraShort').href='handover.html?lang='+tr('en','zh')
  for(const a of document.querySelectorAll('.handoverLink'))a.href='handover.html?lang='+tr('en','zh')+'&pause=1'+a.hash
  const mini=tr('media/camera-decisions-en.mp4','media/camera-decisions.mp4')
  if($('cameraMini').getAttribute('src')!==mini)$('cameraMini').src=mini
  for(const a of document.querySelectorAll('.cameraLink'))a.href='camera.html?lang='+tr('en','zh')+a.hash
  for(const a of document.querySelectorAll('.insideLink'))a.href='inside.html?lang='+tr('en','zh')+a.hash
  for(const a of document.querySelectorAll('a[href^="runs.html"]')){
    a.href=tr('runs.html?lang=en','runs.html?lang=zh')
  }
  const prefix=episodes.D01.programs.find(e=>e.hit)
  $('cacheBlurb').textContent=prefix?tr('Reusing ','固定前缀 ')+prefix.reused_tokens+tr(' system tokens',' 个 token'):tr('No hit in D01','D01 未命中')
  $('architecture').href=tr('architecture.svg','architecture.zh.svg')
  $('sampleRates').textContent=tr('D05 · model calls at ','D05 · 模型调用 ')+episodes.D05.calls_hz.toFixed(2)+' Hz'
  for(const [key,en,cn] of [['previous','Previous frame','上一帧'],['nextFrame','Next frame','下一帧'],['scrub','Step','逐步查看'],['fullscreen','Full screen','全屏'],['closeFilm','Close film','关闭影片'],['overlayPlay','Play','播放'],['mobile','Menu','菜单']]){
    $(key).title=tr(en,cn)
    $(key).setAttribute('aria-label',tr(en,cn))
  }
  theme();featureText();heroControls();heroPaint(hero.currentTime*1000)
  choices();details();longText();methods();results();motionLab();setup()
  window.renderDecisions?.(tr('en','zh'))
  window.renderAttribution?.(zh)
  window.renderDisplay?.(zh)
  window.renderLayouts?.(zh,watchClock)
  window.renderBranches?.(zh)
}
$('theme').onclick=()=>{dark=!dark;theme();remember('theme',root.dataset.theme)}
$('lang').onclick=()=>{
  zh=!zh;language();remember('lang',root.lang)
  if(linkLanguage){
    const url=new URL(location.href)
    url.searchParams.set('lang',tr('en','zh'))
    history.replaceState(null,'',url)
  }
}
function menu(open){
  $('nav').classList.toggle('open',open)
  $('mobile').setAttribute('aria-expanded',String(open))
}
$('mobile').onclick=()=>menu(!$('nav').classList.contains('open'))
$('nav').onclick=()=>menu(false)
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)})
document.querySelectorAll('.capabilities button').forEach((b,i)=>b.onclick=()=>{
  method=i
  methods()
  $('evidence').scrollIntoView({block:'center'})
})
select('D01');loadTake(longKey);language();feature(0);route();navigation()
