'use strict'
;(()=>{
  const $=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s))
  const film=$('movie'),episodes=window.FOUR.episodes,params=new URLSearchParams(location.search)
  let zh=(params.get('lang')||'zh')!=='en'
  let name,caseData,turns,request,timer,download,shown,actions=false,pendingSeek=null
  const pacing=window.FOUR.pacing,cues=pacing.cues
  let frames=[],times=[],lastFrame=-1,cueIndex=0,lastCue=-1,autoCue=-1
  let preferGuide=params.get('view')!=='real',guided=false
  function atIndex(list,value){
    let low=0,high=list.length
    while(low+1<high){
      const m=(low+high)>>1
      if(list[m]<=value)low=m
      else high=m
    }
    return low
  }
  const english=[
 [
  "Start with orange juice",
  "GPU 2 gets one scene and two close-ups, numbered 1 and 2 from left to right. Its first job is to choose a carton."
 ],
 [
  "The model selects 2, the juice",
  "Code inserts 2 into a fixed sentence. “Put carton 2 in the basket.”"
 ],
 [
  "Start moving toward the juice",
  "G 150 30 237 targets a point above the juice. X and Y come from simulation. Z is a preset height in millimetres."
 ],
 [
  "Two fresh views, one question",
  "On GPUs 0 and 1 the replicas both pick 2. They check the target while the motion from GPU 2 continues."
 ],
 [
  "The user asks for milk",
  "The blue motion continues. GPU 3 picks up the revised text and images from step 30."
 ],
 [
  "What goes to GPU 3?",
  "The previous task, empty grip and “Switch to milk” are joined with three images and the choice menu. No coordinates yet."
 ],
 [
  "The model chooses 1",
  "Code changes the target to “Put carton 1 in the basket.” The same model receives that goal and measured coordinates to write motion."
 ],
 [
  "A new waypoint awaits validation",
  "G -125 -239 237 points above the milk. The controller checks the revision, grip state and waypoint."
 ],
 [
  "The handover starts at step 42",
  "The previous trajectory covered 11 more steps. The new motion starts from the current velocity and position."
 ],
 [
  "Check the milk target",
  "The replicas see the new task with images from steps 42 and 46. Both return 1, matching the milk target."
 ],
 [
  "Back to orange juice",
  "The last task was milk. Now the user wants juice again. GPU 2 looks at the new frame while the program from GPU 3 runs."
 ],
 [
  "Select carton 2 again",
  "With the goal “Put carton 2 in the basket,” the model writes a fresh program from updated measurements."
 ],
 [
  "Back to GPU 2 at step 62",
  "The validated first line takes over. The remaining lines are still being generated."
 ],
 [
  "Descend toward the carton",
  "G 150 30 100 keeps X and Y and lowers the target height to 100 mm."
 ],
 [
  "Close and lift",
  "C closes the gripper. G 150 30 286 lifts the carton."
 ],
 [
  "Check the actual grasp",
  "Which carton is between the fingers? Both visual checks return 2 for juice, matching simulated contact."
 ],
 [
  "Move over the basket, then descend",
  "The measured basket centre is (−1, 263) mm. The model uses the calibrated heights of 286 and 115 mm."
 ],
 [
  "Release the juice into the basket",
  "O opens the fingers. The arm retreats, then E ends the program."
 ]
]
  const cutTimes=cues.map(c=>c.at)
  const playback=()=>Math.round(film.currentTime*1000)
  const sourceAt=ms=>frames[atIndex(times,ms)]?.[0]||0
  const present=ms=>times[frameAt(ms)]||0
  function cueMenu(){
    $('cueList').replaceChildren(...cues.map((c,i)=>new Option(String(i+1).padStart(2,'0')+'   '+tr(c.en,c.name),i)))
    $('cueList').value=String(cueIndex)
  }
  function modeLabel(){
    $('cameraMode').href='camera.html?lang='+tr('en','zh')
    $('mode').hidden=name!=='D02'
    $('mode').textContent=guided?tr('Real time · 14s','实速 · 14 秒'):tr('Step through · 49s','决策慢放 · 49 秒')
    $('cueBar').hidden=!guided
    $('readCue').hidden=!guided
    $('stops').hidden=guided
    $('tip').textContent=guided?tr('Click a worker to see its raw request. Step through decisions using the arrows or enable auto pause.','点视频右侧任一行可看完整输入。用左右按钮切换决策点，也可以开启逐点暂停。'):tr('Click a worker row for its input. Blue or green controls the arm. Amber is generating.','点视频右侧任一行，查看该次请求。蓝色或绿色正在控制机械臂，橙色还在生成。')
  }
  function seekCue(index,auto=false){
    const c=cues[index]
    if(!guided||!c)return
    if(auto)autoCue=index
    jump(index===0?times[1]:c.at)
    if(!actions)choose(get(c.seq))
    route('D02/cue/'+(index+1))
  }
  const tr=(en,cn)=>zh?cn:en
  const stamp=n=>(n/1000).toFixed(2).padStart(5,'0')
  const tick=()=>sourceAt(playback())
  const get=(id)=>caseData.requests.find(q=>q.seq===id)
  function frameAt(ms){
    let a=0,b=frames.length
    while(a+1<b){
      const m=(a+b)>>1
      if(frames[m][0]<=ms)a=m
      else b=m
    }
    return a
  }
  function locate(q){
    const i=frames.findIndex(f=>f[4+q.worker]===q.seq&&f[0]>=(q.first?caseData.steps[q.first-13][1]:q.discarded??q.returned))
    const fallback=frames.findIndex(f=>f[4+q.worker]===q.seq)
    return frames[i>=0?i:fallback>=0?fallback:frameAt(q.returned)][0]
  }
  function jump(ms){
    film.pause()
    const i=frameAt(ms),at=frames[i][0]
    const pts=times[i]
    const offset=Math.min(5,((times[i+1]??(pts+16))-pts)/2)
    if(!film.readyState){pendingSeek=ms;return}
    pendingSeek=null
    film.currentTime=(pts+offset)/1000
    update(at,true)
  }
  function safelyPlay(){
    if(film.ended)film.currentTime=0
    film.play().catch(()=>playState())
  }
  function playState(){
    const paused=film.paused||film.ended
    $('icon').setAttribute('d',paused?'M5 3v18l15-9z':'M5 3h5v18H5zM14 3h5v18h-5z')
    for(const el of [$('play'),$('playSurface')])el.setAttribute('aria-label',paused?tr('Play','播放'):tr('Pause','暂停'))
  }
  function follow(){
    cancelAnimationFrame(timer)
    const now=tick()
    const chapter=atIndex(cutTimes,now)
    if(guided&&!film.seeking&&!film.paused&&$('autoCue').checked&&chapter>autoCue&&autoCue>=0){
      seekCue(chapter,true)
      return
    }
    if(!film.seeking)update(now,false)
    if(!film.paused&&!film.ended)timer=requestAnimationFrame(follow)
  }
  function update(ms,force){
    const i=frameAt(ms),f=frames[i]
    if(!f)return
    const position=force?times[i]:Math.min(playback(),times.at(-1))
    $('stamp').textContent=stamp(position)+' / '+stamp(times.at(-1))
    $('scrub').value=position
    if(!force&&i===lastFrame)return
    lastFrame=i;shown=f
    cueIndex=atIndex(cutTimes,ms)
    if(guided&&(force||lastCue!==cueIndex)){
      const c=cues[cueIndex]
      $('readCue').firstElementChild.textContent=tr(english[cueIndex][0],c.title)
      $('readCue').lastElementChild.textContent=tr(english[cueIndex][1],c.first+' '+c.last)
    }
    $('cueList').value=String(cueIndex)
    $('cuePrev').disabled=cueIndex===0
    $('cueNext').disabled=cueIndex===cues.length-1
    if(guided&&cueIndex!==lastCue&&!film.paused&&!actions){
      const active=get(cues[cueIndex].seq)
      if(active?.seq!==request?.seq)choose(active)
    }
    lastCue=cueIndex
    $('scrub').setAttribute('aria-valuetext',tr('Step ','第 ')+f[1]+tr('',' 步'))
    all('#stops button').forEach((el,j)=>el.setAttribute('aria-current',f[3]===turns[j].version))
    all('.worker').forEach((el,w)=>{
      const q=get(f[w+4])
      el.classList.toggle('empty',!q)
      el.setAttribute('aria-label','GPU '+w+' '+(q?tr('request ','请求 ')+q.seq:tr('idle','待命')))
      el.dataset.seq=q?.seq??''
      el.title=q?tr('Inspect input','查看输入')+' · GPU '+w:''
    })
    if(actions){
      const row=caseData.steps[Math.max(f[1]-13,0)]
      $('step').value=row[0]
      $('stepNum').textContent='#'+row[0]
      $('prev').disabled=row[0]===13
      $('next').disabled=row[0]===caseData.steps.at(-1)[0]
      showSpace($('spaceBody'),caseData,row,zh,f[0]===frames.at(-1)[0])
    }
  }
  function switchView(act){
    actions=act
    $('action').setAttribute('aria-pressed',act)
    $('raw').setAttribute('aria-pressed',!act)
    $('space').hidden=!act
    $('requests').hidden=act
    update(tick(),true)
  }
  function menu(){
    const list=$('reviews').checked?caseData.requests:turns
    $('request').replaceChildren(...list.map(q=>{
      const type=q.kind==='command'?tr('Command','动作'):tr('Review','复核')
      const option=new Option('v'+q.version+'   ·   GPU '+q.worker+'   ·   '+type+'   #'+q.step+'   ·   '+q.instruction,q.seq)
      option.selected=q.seq===request?.seq
      return option
    }))
  }
  function choose(q){
    request=q
    if(q.kind==='observe')$('reviews').checked=true
    menu()
    const refs=q.pixels.map(d=>window.FOUR.images[d].path)
    showRequest($('readout'),q,refs,zh)
    if(download)URL.revokeObjectURL(download)
    download=URL.createObjectURL(new Blob([JSON.stringify({...q,image_files:refs},null,2)],{type:'application/json'}))
    $('json').href=download
    $('json').download=name+'-request-'+q.seq+'.json'
  }
  function route(hash){
    try{history.replaceState(null,'','#'+hash)}catch{}
  }
  function inspect(q,scroll=true,find=false){
    if(!q)return
    film.pause()
    if(find)jump(locate(q))
    switchView(false);choose(q)
    route(name+'/'+q.seq)
    if(scroll)$('work').scrollIntoView({block:'start'})
  }
  function space(step,scroll=true){
    film.pause()
    switchView(true)
    const row=caseData.steps[step-13]||caseData.steps[0]
    jump(row[1])
    route(name+'/step/'+row[0])
    if(scroll)$('work').scrollIntoView({block:'start'})
  }
  function boardRequest(){
    return turns[shown[3]-1]
  }
  function marks(){
    $('stops').replaceChildren()
    $('ranges').replaceChildren()
    for(const [i,q] of turns.entries()){
      const b=document.createElement('button')
      b.textContent='v'+q.version+' · '+stamp(q.received)
      b.title=q.instruction
      b.onclick=()=>{
        const at=Math.min((turns[i+1]?.received??Infinity)-1,q.seen+75)
        jump(at)
        choose(q)
        route(name+'/t/'+at)
      }
      $('stops').append(b)
      const intervals=[[q.received,q.first?caseData.steps[q.first-13][1]:turns[i+1]?.received||q.discarded,'#d58944']]
      if(q.first)intervals.push([caseData.steps[q.first-13][1],turns[i+1]?.received||frames.at(-1)[0],q.version===1?'#284c73':'#00695e'])
      for(const [start,end,color] of intervals){
        const block=document.createElement('i')
        block.style.left=(present(start)/times.at(-1)*100)+'%'
        block.style.width=((present(end)-present(start))/times.at(-1)*100)+'%'
        block.style.background=color
        $('ranges').append(block)
      }
    }
  }
  function language(){
    document.documentElement.lang=zh?'zh-CN':'en'
    document.title=tr('Four workers','四路输入输出')+' · Skydive StreamRUA'
    $('language').textContent=tr('中文','English')
    $('home').href='reference.html?lang='+tr('en','zh')
    for(const el of all('[data-en]')){
      if(!el.dataset.zh)el.dataset.zh=el.textContent
      el.textContent=tr(el.dataset.en,el.dataset.zh)
    }
    for(const [id,en,cn] of [['board','Motion prompt','动作提示词'],['legend','Action space','动作空间'],['scrub','Playback position','视频进度'],['request','Model request','模型请求'],['full','Full screen','全屏'],['speed','Playback speed','播放速度'],['step','Controller step','控制步']]){
      $(id).setAttribute('aria-label',tr(en,cn))
    }
    playState();cueMenu();modeLabel()
  }
  function activate(code,autoplay=true){
    cancelAnimationFrame(timer)
    film.pause()
    pendingSeek=null
    name=code
    caseData=episodes[name]
    frames=caseData.frames
    guided=name==='D02'&&preferGuide
    times=guided?pacing.times:frames.map(f=>f[0])
    modeLabel();lastFrame=lastCue=autoCue=-1
    turns=caseData.requests.filter(q=>q.kind==='command')
    $('reviews').checked=false
    $('scrub').max=times.at(-1)
    $('step').max=caseData.steps.at(-1)[0]
    all('[data-case]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.case===name))
    const file=guided?'decisions':'four-'+name
    film.poster='media/'+file+'.webp'
    $('download').href=film.src='media/'+file+'.mp4'
    film.load()
    film.defaultPlaybackRate=film.playbackRate=Number($('speed').value)
    marks()
    switchView(false)
    choose(turns[0])
    update(0,true)
    if(autoplay)safelyPlay()
  }
  function openLocation(){
    const [,code,slot,arg]=location.hash.match(/^#(D02|D05|D08)(?:\/(\d+|cue|step|t)(?:\/(\d+))?)?$/)||[]
    if(!code&&location.hash==='#monitor'&&name)return
    if(name!==(code||'D02'))activate(code||'D02',!slot)
    if(slot==='cue'&&code==='D02'){
      if(!guided){preferGuide=true;activate(code,false)}
      seekCue(Math.max(0,Math.min(cues.length-1,(+arg||1)-1)))
      $('monitor').scrollIntoView({block:'center'})
    }
    else if(slot==='step')space(Number(arg))
    else if(slot==='t'){
      jump(Number(arg))
      choose(turns[frames[frameAt(Number(arg))][3]-1])
    }else if(slot)inspect(get(Number(slot))||turns[0],true,true)
  }
  $('language').onclick=()=>{
    zh=!zh
    language()
    try{const u=new URL(location.href);u.searchParams.set('lang',tr('en','zh'));history.replaceState(null,'',u)}catch{}
    choose(request);update(tick(),true)
  }
  $('play').onclick=$('playSurface').onclick=()=>film.paused?safelyPlay():film.pause()
  $('speed').onchange=()=>film.defaultPlaybackRate=film.playbackRate=+$('speed').value
  $('scrub').oninput=()=>{
    const at=sourceAt(+$('scrub').value)
    jump(at)
    if(!actions)choose(guided?get(cues[atIndex(cutTimes,at)].seq):turns[shown[3]-1])
  }
  $('cuePrev').onclick=()=>seekCue(cueIndex-1)
  $('cueNext').onclick=()=>seekCue(cueIndex+1)
  $('cueList').onchange=()=>seekCue(+$('cueList').value)
  $('autoCue').onchange=()=>{autoCue=cueIndex}
  $('mode').onclick=()=>{
    const at=tick(),paused=film.paused
    preferGuide=!guided
    try{const u=new URL(location.href);u.searchParams.set('view',preferGuide?'steps':'real');history.replaceState(null,'',u)}catch{}
    activate('D02',false)
    if(paused&&at>0&&at<frames.at(-1)[0]){
      jump(at)
      const idx=atIndex(cutTimes,at)
      choose(guided?get(cues[idx].seq):turns[frames[frameAt(at)][3]-1])
      route(name+'/t/'+at)
    }else{route(name);safelyPlay()}
  }
  $('full').onclick=()=>{
    if(film.requestFullscreen)film.requestFullscreen().catch(()=>{})
    else film.webkitEnterFullscreen?.()
  }
  document.addEventListener('fullscreenchange',()=>{film.controls=!!document.fullscreenElement})
  film.controls=false
  film.onplay=()=>{autoCue=cueIndex;playState();follow()}
  film.onpause=film.onended=()=>{playState();update(tick(),true)}
  film.onloadeddata=()=>{if(pendingSeek!==null)jump(pendingSeek);else update(tick(),true)}
  film.onseeked=()=>update(tick(),true)
  all('[data-case]').forEach(b=>b.onclick=()=>{activate(b.dataset.case);route(name)})
  all('.worker').forEach((el,w)=>el.onclick=()=>{
    const q=get(shown[4+w])
    if(q)inspect(q)
  })
  $('openRequest').onclick=()=>inspect(guided?get(cues[cueIndex].seq):turns[shown[3]-1])
  $('board').onclick=()=>inspect(boardRequest())
  $('openAction').onclick=$('legend').onclick=()=>space(shown[1])
  $('raw').onclick=()=>inspect(guided?get(cues[cueIndex].seq):turns[shown[3]-1],false)
  $('action').onclick=()=>space(shown[1],false)
  $('step').oninput=()=>space(+$('step').value,false)
  $('prev').onclick=()=>space(+$('step').value-1,false)
  $('next').onclick=()=>space(+$('step').value+1,false)
  $('reviews').onchange=()=>{
    if(!$('reviews').checked&&request.kind==='observe')inspect(turns[request.version-1],false)
    else menu()
  }
  $('request').onchange=()=>inspect(get(Number($('request').value)),false,true)
  $('pin').onclick=()=>{
    jump(locate(request))
    $('monitor').scrollIntoView({block:'center'})
  }
  window.addEventListener('keydown',e=>{
    if(e.target.closest('input,select,button,a,pre,summary')||e.ctrlKey||e.metaKey||e.altKey)return
    if(e.code==='Space'){$('play').click();e.preventDefault()}
    if(['ArrowLeft','ArrowRight'].includes(e.key)){
      const delta=e.key==='ArrowRight'?1:-1
      const i=Math.min(caseData.steps.length-1,Math.max(0,shown[1]-13+delta))
      jump(caseData.steps[i][1]);e.preventDefault()
    }
  })
  window.addEventListener('hashchange',openLocation)
  $('autoCue').checked=params.get('pause')==='1'
  language()
  openLocation()
})()
