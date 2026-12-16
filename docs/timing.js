// Recorded millisecond clocks. This viewer never interpolates control values or video frames.
window.createLaneViewer=function(plan,details,t,showInput){
  'use strict'
  const $=id=>document.getElementById(id)
  const film=$('movie'),cam=$('clockView'),range=$('clockRange')
  const set=(id,text)=>{if($(id).textContent!==text)$(id).textContent=text}
  const node=(tag,cls,text='')=>{
    const n=document.createElement(tag)
    n.className=cls
    n.textContent=text
    return n
  }
  const tabs={D05:'lanes',D08:'burst',D07:'voice'}
  const relative=v=>(v>0?'+':'')+v.toFixed(3)+' ms'
  const latest=(rows,time)=>rows.findLast(r=>r.at<=time)
  const bound=(n,a,b)=>Math.min(Math.max(n,a),b)
  const pct=value=>100*(value-lane.first)/(lane.last-lane.first)
  const position=value=>pct(value)+'%'
  let name,lane,log,commands,job,program,point,playing=0,picture=null
  const labels=[
    [t('Request','用户指令'),t('Version','请求版本')],
    [t('Camera','相机画面'),t('Ready','渲染完成')],
    [t('Review','持续观察'),'GPU 0 / 1'],
    [t('Inference','改口推理'),'GPU 2 / 3'],
    [t('Checks','动作检查'),t('Latest only','只接最新版')],
    [t('Arm','机械臂'),'20 Hz']
  ]
  const heads=$('laneHeads'), chart=$('laneChart')
  const rows=labels.map(([label,sub],i)=>{
    const head=node('div','rowName')
    head.append(node('b','',label),node('small','',sub))
    heads.append(head)
    const row=node('div','stripe row'+i)
    chart.append(row)
    return row
  })
  const line=(cls,tag)=>{
    const marker=node('div','marker '+cls)
    marker.append(node('span','',tag))
    chart.append(marker)
    return marker
  }
  const edit=line('edit',t('Edit','改口'))
  const pivot=line('commit',t('Handover','接手'))
  const cursor=line('now','')
  const pips=[]
  let blocks=[]
  function block(row,begin,end,text,cls,side=0,tip=''){
    const a=Math.max(begin,lane.first),b=Math.min(end,lane.last)
    if(b<=a)return
    const box=node('div','segment '+cls+(side?' slot'+side:''))
    box.style.left=position(a)
    box.style.width=(pct(b)-pct(a))+'%'
    box.title=(tip||text)+'  '+relative(begin)+' → '+relative(end)
    box.append(node('span','',text))
    rows[row].append(box)
    blocks.push({box,a,b})
    return box
  }
  function draw(){
    blocks=[]
    pips.length=0
    rows.forEach(e=>e.replaceChildren())
    edit.style.left=position(0)
    pivot.style.left=position(lane.pivot)
    for(const [i,r] of lane.requests.entries()){
      block(0,r.t,lane.requests[i+1]?.t??lane.last,'v'+r.v,i?'revised':'active',0,r.text)
    }
    for(const [i,r] of log.cameras.entries()){
      const stop=log.cameras[i+1]?.at??lane.last
      const box=block(1,r.at,stop,''+r.step,'shot')
      if(box)box.dataset.frame=r.step
    }
    for(const r of lane.jobs){
      const review=r.role==='observe', side=1+r.worker%2
      const cls=(review?'observing':'working')+(r.discard!=null?' rejected':'')
      const label='W'+r.worker+' · v'+r.version
      const box=block(review?2:3,r.at,r.receipt,label,cls,side,label+' · #'+r.number)
      if(!box)continue
      // Mark only the measured visual forward pass, including for a later discard.
      const a=Math.max(lane.first,r.at),b=Math.min(lane.last,r.receipt)
      const start=Math.max(a,r.forward),end=Math.min(b,r.selected)
      if(end>start){
        const busy=node('i','busy')
        busy.style.left=100*(start-a)/(b-a)+'%'
        busy.style.width=100*(end-start)/(b-a)+'%'
        box.append(busy)
      }
    }
    block(4,lane.first,0,'v1','calm')
    block(4,0,job.receipt,t('Waiting for a line','等待有效动作行'),'revised')
    block(4,job.receipt,lane.pivot,'','checking',0,t('Validate','校验'))
    block(4,lane.pivot,lane.last,'v'+job.version+' ✓','working')
    block(5,lane.first,0,'v1','active')
    block(5,0,lane.pivot,t('v1 continues','v1 继续执行'),'running')
    block(5,lane.pivot,lane.last,'v'+job.version,'switched')
    for(const r of log.controls.slice(1)){
      const tick=node('i','tick')
      tick.style.left=position(r.at)
      tick.title='#'+r.step+' · '+relative(r.at)
      rows[5].append(tick)
    }
    const events=[
      [0,t('Edit','收到改口')],
      [job.available,t('Image ready','画面就绪')],
      [job.selected,t('Choice','视觉选择')],
      [program.first,t('First line','首行动作')],
      [job.receipt,t('Received','收到动作')],
      [lane.check,t('Validated','检查通过')],
      [lane.pivot,t('Handover','首次接手')]
    ]
    if(name==='D08'){
      const stale=lane.jobs.find(r=>r.role==='command'&&r.version===2)
      events.push([lane.requests[2].t,t('Edit again','再次改口')],[stale.discard,t('Drop v2','丢弃 v2')])
    }
    $('timepoints').replaceChildren()
    for(const [ms,text] of events.sort((a,b)=>a[0]-b[0])){
      const b=node('button','',text)
      b.type='button'
      b.dataset.ms=String(ms)
      b.title=relative(ms)
      b.onclick=()=>seek(ms)
      $('timepoints').append(b)
      pips.push({b,ms})
    }
  }
  function stage(now,task,model){
    if(!task)return t('v1 is executing','正在执行第一版')
    if(now<task.at)return t('Routing request','正在分派请求')
    if(now<task.available)return t('Waiting for the RGB frame','正在渲染改口帧')
    if(now<task.forward)return t('Preparing model input','准备模型输入')
    if(now<task.selected)return t('Scoring the visual choices','模型正在查看画面')
    if(now<model.start)return t('Preparing the motion prompt','编排动作提示词')
    if(now<model.first)return t('Writing the first line','正在生成首行')
    if(now<task.receipt)return t('First line decoded','首行已经生成')
    if(now<lane.check)return t('Checking the handover','正在校验动作')
    if(now<lane.pivot)return t('Validated, still on v1','检查通过，仍由 v1 控制')
    return t('New line in control','新动作已接手')
  }
  function frame(){
    if(cam.readyState>=1&&picture&&(Math.abs(cam.currentTime-picture.seek)>.0004||cam.dataset.step!==String(picture.step))){
      cam.dataset.step=String(picture.step)
      cam.currentTime=picture.seek
    }
  }
  cam.addEventListener('loadedmetadata',frame)
  function paint(ms){
    point=Math.round(1000*bound(ms,lane.first,lane.last))/1000
    range.value=String(point)
    const active=latest(log.controls,point)
    const image=latest(log.cameras,point)
    const request=lane.requests.findLast(r=>r.t<=point)
    const task=lane.jobs.find(r=>r.role==='command'&&r.version===request.v)
    const model=log.program.find(p=>p.v===request.v)
    const command=commands.find(c=>c.version===active.owner)
    const text=command.program.lines[active.index].text
    set('clockValue',relative(point))
    range.setAttribute('aria-valuetext',relative(point))
    cursor.style.left=position(point)
    $('clockPrev').disabled=active===log.controls[0]
    $('clockNext').disabled=active===log.controls.at(-1)
    for(const {box,a,b} of blocks)box.classList.toggle('current',a<=point&&(point<b||b===lane.last))
    const mark=pips.findLast(p=>p.ms<=point)
    for(const p of pips)p.b.setAttribute('aria-pressed',String(p===mark))
    if(image.step!==picture?.step){
      picture={step:image.step,seek:(image.pts+1)/1000}
      frame()
      set('shotTime',t('Camera #','相机 #')+image.step)
      set('shotLag',relative(image.at))
    }
    const status=stage(point,task,model)
    const prefix=task&&point>=task.at?'W'+task.worker+' · ':''
    set('clockPrompt',prefix+'v'+request.v+' · '+t('View input','查看模型输入')+' ↑')
    $('clockPrompt').dataset.request=name+'-'+request.v
    set('clockState',status)
    let output='—',count=''
    if(model){
      const cut=model.at.findLastIndex(v=>v<=point)+1
      const partial=model.pieces.slice(0,cut).join('')
      if(cut)output=partial.trimEnd().split('\n').at(-1)+(partial.endsWith('\n')?' ↵':'')
      count=cut+' / '+model.at.length+' tokens'
    }
    set('partial',output)
    set('tokenCount',count)
    set('clockOwner',t('Arm ','机械臂 ')+'v'+active.owner+' · #'+active.step+' · L'+(active.index+1))
    set('clockLine',text+'   ·   '+active.speed.toFixed(1)+' mm/s')
    const inspect=$('clockInspect')
    inspect.href='reference.html?lang='+t('en','zh')+'#action/'+name+'/'+active.owner+'/'+command.attempt+'/'+active.step
    if($('kinematics').open){
      const xyz=values=>values.map(v=>(1000*v).toFixed(3)).join('   ')
      set('pointXYZ',xyz(active.pose))
      set('speedXYZ',xyz(active.velocity))
      set('accelXYZ',xyz(active.acceleration))
      set('pointAction',active.action.map(v=>v.toFixed(4)).join('  '))
      set('seam',log.cycles?
        t('Step '+lane.step+' starts a '+log.cycles+'-cycle curve from the measured position, velocity and acceleration of step '+(lane.step-1)+'.',
          '第 '+lane.step+' 步从第 '+(lane.step-1)+' 步实测的位置、速度和加速度出发，用 '+log.cycles+' 个控制周期完成平滑接续。'):
        t('The original goal and next waypoint match v3. At step '+lane.step+' the controller changes owners and keeps the current velocity profile.',
          'v3 与原来的目标和下一个路点相同。第 '+lane.step+' 步更新控制权，沿用当前速度曲线。'))
    }
    set('clockInspect',t('Check 7 control values ↗','核对七维控制量 ↗'))
    set('clockText','v'+request.v+'   “'+request.text+'”')
    const previous=lane.jobs.find(j=>j.role==='command'&&j.version===2)
    const overlapped=name==='D08'&&request.v===3
    $('oldPrompt').hidden=!overlapped
    let context=''
    if(overlapped){
      if(point<previous.ready)context=t('W3 is still processing v2. W2 receives v3 separately.','W3 还在处理 v2，W2 单独接收 v3。')
      else if(point<previous.discard)context=t('W3 produced a milk waypoint. Delivery of v2 is deliberately delayed.','W3 已生成去拿牛奶的路点。测试暂缓交付 v2。')
      else context=t('The v2 milk waypoint was discarded at +664.311 ms. It controlled zero steps.','v2 的牛奶路点在 +664.311 毫秒被丢弃，控制步数为零。')
    }else if(name==='D05'&&point>=program.first&&active.step<=147){
      context=t('Line 4 of v1 and line 1 of v2 share a waypoint. The version changes at step 140.','v1 的第 4 行与 v2 的第 1 行路点相同。第 140 步起，控制权交给 v2。')
    }
    set('conflict',context)
    $('clockContext').hidden=!context
    $('clockLink').href='#time/'+name+'/'+Math.round(point*1000)
    $('clockLab').dataset.owner=String(active.owner)
    $('clockLab').dataset.request=String(request.v)
    $('clockLab').dataset.control=String(active.step)
  }
  function stop(){
    if(playing)cancelAnimationFrame(playing)
    playing=0
    set('clockPlay',t('▶  1/10×','▶  慢放 1/10×'))
  }
  function seek(value){
    film.pause()
    stop()
    paint(value)
  }
  function move(delta){
    const i=log.controls.indexOf(latest(log.controls,point))
    seek(log.controls[bound(i+delta,0,log.controls.length-1)].at)
  }
  $('clockPlay').onclick=()=>{
    if(playing)return stop()
    film.pause()
    const origin=performance.now(),start=point===lane.last?lane.first:point
    set('clockPlay',t('Ⅱ Pause','Ⅱ 暂停'))
    const tick=now=>{
      paint(start+(now-origin)/10)
      if(point>=lane.last)stop()
      else playing=requestAnimationFrame(tick)
    }
    playing=requestAnimationFrame(tick)
  }
  $('clockPrev').onclick=()=>move(-1)
  $('kinematics').ontoggle=()=>{if(lane&&$('kinematics').open)paint(point)}
  $('clockNext').onclick=()=>move(1)
  $('clockPrompt').onclick=()=>{seek(point);showInput($('clockPrompt').dataset.request)}
  $('oldPrompt').onclick=()=>{seek(point);showInput('D08-2')}
  $('clockPrev').ariaLabel=t('Previous control step','上一个控制步')
  $('clockNext').ariaLabel=t('Next control step','下一个控制步')
  range.ariaLabel=t('Time after the edit in milliseconds','距离改口的时间，单位为毫秒')
  range.oninput=()=>seek(Number(range.value))
  range.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault()
      const dir=e.key==='ArrowLeft'?-1:1
      if(e.shiftKey)seek(point+dir)
      else move(dir)
    }
  }
  chart.onclick=e=>{
    const rect=chart.getBoundingClientRect()
    seek(lane.first+(e.clientX-rect.left)/rect.width*(lane.last-lane.first))
  }
  film.addEventListener('play',stop)
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
  function select(key,ms){
    if(key!==name){
      stop()
      name=key
      lane=plan.lanes[name]
      log=details[name]
      commands=window.DECISIONS.episodes[name].commands
      job=lane.task
      program=log.program.find(p=>p.seq===job.number)
      range.min=String(lane.first)
      range.max=String(lane.last)
      picture=null
      cam.removeAttribute('data-step')
      cam.src='media/'+name+'.mp4'
      const explain={
        D05:t('Time zero is the request to return the juice and pick up milk.','零点是收到“放回橙汁，改拿牛奶”的时刻。'),
        D08:t('Zero is v2. At +158.035 ms v3 arrives. The test deliberately delays delivery of the v2 answer.','零点是第二版指令，158.035 毫秒后第三版到达。测试故意延后交付第二版答案。'),
        D07:t('Zero is the final transcript. The preceding speech is in chapter 10.','零点是收到语音转写定稿的时刻。第十章可听改口原声。')
      }
      set('clockExplain',explain[name]+t(' The colored stripes under each worker show its visual forward pass.',' 每个副本下方的细色条标出视觉前向计算。'))
      draw()
      $('clockLab').hidden=false
      $('clockLab').dataset.case=name
      paint(program.first)
    }
    if(Number.isFinite(ms))seek(ms)
  }
  return {select,tabs}
}
