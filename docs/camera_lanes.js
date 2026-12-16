'use strict'
// All clocks below come from the worker processes or the control loop.
// Queued, rendering, decoding, received and applied are different events.
window.cameraLanes=function({d,report,requests,tr,inspect,focus}){
  const $=id=>document.getElementById(id)
  const add=(el,tag,cls,value)=>{
    const node=document.createElement(tag)
    if(cls)node.className=cls
    if(value!=null)node.textContent=value
    el.append(node)
    return node
  }
  const events=d.events
  const turns=events.filter(e=>e.event==='request')
  const origin=turns[0].received_ns
  const callName={
    vision:tr('读图','Vision'),motion:tr('写动作','Motion'),
    plan:tr('搬运计划','Plan'),resolve:tr('补全指令','Resolve')
  }
  const level=e=>e.model.includes('-4B-')?'4B':'9B'
  const models=d.config.replicas
  const roles={check:tr('复核','Review'),full:tr('决策与动作','Decision + action'),decide:tr('决策','Decision'),act:tr('写动作','Action')}
  const action=job=>job.task==='check'?roles.check:job.task==='act'?roles.act:tr('指令','Request')
  const name=(call,j)=>call.kind==='vision'&&j.task==='check'?roles.check:callName[call.kind]
  const jobs=events.filter(e=>['dispatch','actor'].includes(e.event)).map(e=>{
    const q=requests.find(r=>r.seq===e.seq)
    const replies=events.filter(r=>r.event==='reply'&&r.seq===e.seq&&r.worker===e.worker)
    const calls=replies.filter(r=>callName[r.kind])
    const end=replies.find(r=>r.kind==='complete'||r.kind==='decided')
    const discard=events.find(r=>r.event==='discard'&&r.seq===e.seq)
    const check=events.find(r=>r.event==='check'&&r.seq===e.seq)
    return {...e,q,calls,replies,end,discard,check}
  })
  const label=i=>'GPU '+report.cards[i]+'  ·  '+level(models[i])
  const panel=$('laneCards')
  panel.replaceChildren()
  const lanes=models.map((model,i)=>{
    const row=add(panel,'button','lane')
    const title=add(row,'span','lane-top')
    add(title,'b',null,label(i))
    const flag=add(title,'span')
    const input=add(row,'span','lane-in')
    const answer=add(row,'span','lane-out')
    return {row,flag,input,answer,queue:jobs.filter(j=>j.worker===i),model}
  })
  function drawLane(lane,now,version){
    const job=lane.queue.findLast(j=>j.ts<=now)
    const {row,flag,input,answer}=lane
    row.disabled=!job
    row.dataset.seq=job?.seq||''
    row.onclick=job?()=>inspect(job.seq):null
    if(!job){
      row.dataset.state='idle'
      flag.textContent=roles[lane.model.role]
      input.textContent=tr('已预热','Warmed up')
      answer.textContent=tr('等待请求','Ready')
      return false
    }
    const q=job.q
    const current=job.calls.find(r=>r[report.metric]<=now&&r.end_ns>now)
    const received=job.replies.filter(e=>e.ts<=now)
    const line=received.findLast(r=>r.kind==='call')?.line
    const reply=received.findLast(r=>r.text)
    const discarded=job.discard?.ts<=now
    const finished=job.end?.ts<=now
    const stale=job.version<version
    const isReview=job.task==='check'
    const checking=job.check?.ts<=now
    const status=current?'run':finished?'done':'wait'
    row.dataset.state=discarded?'discard':checking&&!job.check.agree?'conflict':current&&stale?'obsolete':status
    const phase=current?name(current,job):action(job)
    flag.textContent='v'+job.version+' · '+phase
    let context=q.messages.at(-1)
    if(job.task==='act'){
      context=job.transfer||job.goal
    }else if(current?.kind==='motion'){
      context=job.q.plan?.text||job.q.vision?.text
    }else if(current?.kind==='plan'){
      context=job.q.vision?.text
    }else if((current?.kind==='vision'||isReview)&&q.resolve?.ts<=now){
      context=q.resolve.text
    }
    input.textContent=(job.task==='act'?'':'#'+q.step+'  ·  ')+context
    const latest=line||reply?.text?.trim()||''
    if(discarded){
      answer.textContent=(latest?latest+'  ·  ':'')+tr('已丢弃','Discarded')
    }else if(current){
      answer.textContent=(current.kind==='motion'&&line?line+'  ·  ':'')+
        tr('推理中','Running')+(stale?tr('，旧版',' · old'):'')
    }else if(checking){
      answer.textContent=latest+'  ·  '+(job.check.ignored?tr('旧画面','Older frame'):
        job.check.agree?tr('复核一致','Match'):tr('复核不一致','Mismatch'))
    }else if(finished){
      answer.textContent=latest+(stale?tr('  ·  已结束','  ·  Done'):'')
    }else{
      answer.textContent=latest||tr('准备输入','Preparing input')
    }
    return !!current
  }
  const peak=report.peak
  const count=peak.workers.length
  const t=turns.findLast(r=>r.received_ns<=peak.start)
  const duration=report.peak_ns/1e6
  $('laneTitle').textContent=tr('四个模型副本','Four model replicas')
  $('peakLabel').textContent=tr(count+' 路同时推理  '+duration.toFixed(2)+' ms',count+' calls overlap for '+duration.toFixed(2)+' ms')
  $('peakButton').onclick=()=>focus()
  $('peakCopy').textContent=d.code==='relay'?
    tr('第 413 步，GPU 4、5 复核第 404、405 步的画面。GPU 6 在读“先放回去”的图，GPU 7 同时用对话补全“最开始要的那盒”。机械臂还在执行 v2。','At step 413, GPUs 4 and 5 review frames 404 and 405. GPU 6 reads the image for “put it back”, while GPU 7 resolves “the first one”. Version 2 still moves the arm.'):
    d.code==='parallel'?tr('9B 提供目标和搬运计划，4B 写动作。第 176 步，4B 在写后续动作，一张 9B 正在核对新画面。另一张 9B 在后续改口时接手。','9B chooses the goal and plans. At step 176, 4B writes the next moves while 9B checks a new view. Another 9B takes the later correction.'):
    tr('第 152 步，两张卡复核旧画面，另一张在读牛奶指令。第四张卡收到了新指令，还在准备图片。','At step 152 two workers review earlier views while a third reads the milk request. The fourth has the new request and is preparing its image.')
  const start=Math.min(t.received_ns-350e6,peak.start-440e6)
  const end=Math.max(t.received_ns+1180e6,peak.end+440e6)
  const pos=stamp=>100*(stamp-start)/(end-start)
  const limit=n=>Math.min(100,Math.max(0,n))
  const parent=$('laneChart')
  parent.replaceChildren()
  const stamp=ns=>(ns>=t.received_ns?'+':'')+Math.round((ns-t.received_ns)/1e6)+' ms'
  const sliders=[]
  for(const [i,lane] of lanes.entries()){
    const row=add(parent,'div','lane-plot')
    add(row,'span','worker-index',label(i))
    const area=add(row,'div','lane-strip')
    for(const j of lane.queue){
      for(const call of j.calls){
        const a=call[report.metric],b=call.end_ns
        if(b<=start||a>=end)continue
        const x=limit(pos(a)),width=limit(pos(b))-x
        const cell=add(area,'button',j.task==='check'?'review':j.version===t.version?'latest':'earlier')
        cell.dataset.seq=j.seq
        const caption='v'+j.version+' '+name(call,j)
        cell.textContent=caption
        cell.title=caption+'  '+stamp(a)+' → '+stamp(b)
        cell.setAttribute('aria-label',label(i)+' · '+cell.title)
        cell.style.left=x+'%'
        cell.style.width=width+'%'
        cell.onclick=()=>inspect(j.seq)
      }
    }
    const band=add(area,'i','peak-band')
    band.style.left=pos(peak.start)+'%'
    band.style.width=(pos(peak.end)-pos(peak.start))+'%'
    const zero=add(area,'i','chart-zero')
    zero.style.left=pos(t.received_ns)+'%'
    sliders.push(add(area,'i','chart-needle'))
  }
  const time=add(parent,'div','lane-plot')
  add(time,'small',null,tr('相对 v'+t.version+' 改口','From v'+t.version+' edit'))
  const scale=add(time,'span','lane-scale')
  add(scale,'span',null,stamp(start))
  add(scale,'span',null,stamp(end))
  $('laneFoot').textContent=tr('竖线为改口时刻，浅黄色区间是多路调用重叠时间。','The vertical line marks the edit. The shaded span is the overlap. ')+
    (report.metric==='compute_ns'?tr('记录从输入张量就绪到生成调用返回的主机时间。','Host time runs from tensors ready to return from generation. '):
      tr('本次调用计时包含模型输入预处理。','This recording includes input preprocessing. '))+
    tr('曲线只展示这段窗口，不能从中推算 GPU 利用率。点击色块查看该次完整输入输出。','This window does not measure device utilization. Select a block to inspect its full request and reply.')
  return (row)=>{
    const now=row.control?row.begin_ns:origin
    const version=turns.filter(r=>r.received_ns<=now).length
    let active=0
    for(const lane of lanes)if(drawLane(lane,now,version))active++
    $('laneCount').textContent=tr('正在推理  '+active+' / 4','Running  '+active+' / 4')
    for(const s of sliders){
      s.hidden=now<start||now>end
      s.style.left=limit(pos(now))+'%'
    }
  }
}
