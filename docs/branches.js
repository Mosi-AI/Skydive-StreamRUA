// Three independent MuJoCo clips per pickup. All clocks below are simulation steps.
;(()=>{
  'use strict'
  const id=name=>document.getElementById(name)
  const data=window.BRANCHES
  if(!data||!id('branches'))return
  id('branches').hidden=false
  const el=(tag,cls,text)=>{
    const node=document.createElement(tag)
    if(cls)node.className=cls
    if(text!==undefined)node.textContent=text
    return node
  }
  const rail=id('branchRange'),toggle=id('branchPlay')
  let held,zh,step,first,end,active=[],master,playing=false,generation=0
  const t=(en,cn)=>zh?cn:en
  const word=k=>k==='juice'?t('juice','橙汁'):t('milk','牛奶')
  const button=(text,fn)=>{
    const b=el('button','',text)
    b.type='button';b.onclick=fn
    return b
  }
  const pause=()=>{
    playing=false
    for(const x of active)x.video.pause()
    playLabel()
  }
  const playLabel=()=>{
    const label=playing?t('Pause all','全部暂停'):step===end?t('Replay all','从头播放'):t('Play all','同步播放')
    toggle.querySelector('span').textContent=label
    toggle.querySelector('use').setAttribute('href',playing?'#pause':'#play')
    toggle.setAttribute('aria-label',label)
  }
  const mark=()=>{
    const hash='#branch/'+held+'/'+step
    if(location.hash!==hash)history.replaceState(null,'',hash)
  }
  // While playing, label each clip with its own presented frame. A slow
  // decoder must not inherit a later robot command from the longest clip.
  const describe=(x,n)=>{
    const row=x.trial,at=Math.min(n,row.steps),finished=n>=row.steps
    const s=row.starts.filter(r=>r.step<=at).at(-1)
    const line=row.requests[s.seq-1].prediction.text.trim().split('\n')[s.index]
    x.code.textContent=finished?t('Complete','执行完毕'):'v'+s.seq+'  '+line
    x.position.textContent='#'+at
    x.card.dataset.ended=String(finished)
    for(const [i,b] of x.buttons.entries())b.setAttribute('aria-current',String(!finished&&s.seq===2&&s.index===i))
  }
  const paint=n=>{
    step=Math.max(first,Math.min(end,n))
    rail.value=step
    id('branchCount').textContent='#'+step+' / '+end
    const before=step<=first+data.lag_steps
    id('branchVersion').textContent=before?t('v1 · still carrying','v1 · 继续原动作'):t('v2 · revised programs','v2 · 各自执行新程序')
    if(!playing)for(const x of active)describe(x,step)
    playLabel()
  }
  const seek=(n,remember=true)=>{
    pause()
    paint(n)
    for(const x of active){
      const time=(Math.min(step,x.trial.steps)-first)/20
      if(x.video.readyState)x.video.currentTime=time
      else x.video.onloadedmetadata=()=>{x.video.onloadedmetadata=null;x.video.currentTime=(Math.min(step,x.trial.steps)-first)/20}
    }
    if(remember)mark()
  }
  const start=async()=>{
    if(step===end)seek(first)
    for(const v of document.querySelectorAll('video'))if(!v.closest('#branches'))v.pause()
    generation++
    const token=generation
    playing=true
    playLabel()
    try{
      await Promise.all(active.filter(x=>x.trial.steps>step).map(x=>x.video.play()))
    }catch(e){
      if(token!==generation||!playing)return
      pause()
      id('branchVersion').textContent=t('Video unavailable. Open the MP4 links below.','无法播放，请打开下方 MP4。')
    }
  }
  function tick(current,stamp){
    const video=current.video
    if(!playing||video.seeking||!active.includes(current))return
    const now=Math.floor(stamp*20+.0001)+first
    describe(current,now)
    if(video!==master)return
    if(now!==step)paint(now)
    for(const x of active){
      if(x.video===video||x.video.seeking||x.video.readyState<2)continue
      const offset=(x.trial.steps-first)/20
      if(stamp>=offset){
        if(!x.video.paused)x.video.pause()
        describe(x,x.trial.steps)
        if(Math.abs(x.video.currentTime-offset)>.012)x.video.currentTime=offset
      }else if(Math.abs(x.video.currentTime-video.currentTime)>.075)x.video.currentTime=video.currentTime
    }
  }
  const listen=item=>{
    const video=item.video
    if(video.requestVideoFrameCallback){
      const onFrame=(_,meta)=>{
        if(!active.includes(item))return
        tick(item,meta.mediaTime)
        video.requestVideoFrameCallback(onFrame)
      }
      video.requestVideoFrameCallback(onFrame)
    }else video.ontimeupdate=()=>tick(item,video.currentTime)
    video.onended=()=>{if(video===master){seek(end,false);mark()}}
  }
  function make(trial){
    const op=trial.edit, q=trial.requests[1], name=trial.held
    const other=name==='milk'?'juice':'milk'
    const clip=data.media[name+'-'+op]
    const card=el('article','branchCard'),header=el('header'),shot=el('div','branchShot')
    const video=el('video'), code=el('code'),position=el('span','branchPosition')
    const labels={keep:t('Deliver','照常入篮'),return:t('Return','放回原处'),swap:t('Swap','换另一盒')}
    const en={keep:'Put the '+word(name)+' in the basket after all.',return:'Put this carton back. Leave the basket empty.',swap:'Put the '+word(name)+' back and bring me the '+word(other)+'.'}
    const phrase=t(en[op],q.query.instruction)
    const caption=el('p','branchPhrase',phrase)
    caption.title=q.query.instruction
    const link=el('a','blueLink','MP4 ↗')
    link.href='media/'+clip.file
    link.setAttribute('aria-label',labels[op]+' MP4')
    header.append(el('b','',labels[op]),link)
    video.muted=true;video.playsInline=true;video.preload='metadata'
    video.setAttribute('aria-label',phrase)
    video.src=link.getAttribute('href')
    shot.append(video,position)
    const info=el('div','branchInfo')
    info.append(header,caption,code)
    card.append(shot,info)
    const commands=el('div','branchProgram')
    const buttons=[]
    const lines=q.prediction.text.trim().split('\n')
    commands.append(el('b','',labels[op]+' · '+t('choice ','选择 ')+q.prediction.selected))
    for(const line of trial.starts.filter(s=>s.seq===2)){
      const b=button('',()=>seek(line.step))
      b.append(el('span','',lines[line.index]),el('small','','#'+line.step))
      commands.append(b); buttons.push(b)
    }
    commands.append(el('samp','','E'))
    const clocks=clip.cpu_times[1]
    const timing=el('p','branchClocks',t('Vision ','视觉 ')+(clocks.visual_ns/1e9).toFixed(2)+' s · '+t('Program ','动作 ')+(clocks.generation_ns/1e9).toFixed(2)+' s')
    commands.append(timing)
    return {trial,card,video,position,code,commands,buttons}
  }
  const load=(name,at)=>{
    pause()
    generation++
    for(const {video} of active){
      video.onended=video.onloadedmetadata=null
      video.removeAttribute('src');video.load()
    }
    held=name
    active=data.trials.filter(r=>r.held===held).map(make)
    first=active[0].trial.requests[1].step
    end=Math.max(...active.map(x=>x.trial.steps))
    rail.min=first;rail.max=end
    rail.setAttribute('aria-label',t('Simulation step','仿真步'))
    const x=active.find(x=>x.trial.steps===end)
    master=x.video
    id('branchCards').replaceChildren(...active.map(x=>x.card))
    id('branchPrograms').replaceChildren(...active.map(x=>x.commands))
    const ref=held==='juice'?'D05':'D04'
    const control=first+data.lag_steps+1
    id('branchRef').textContent=t('Shared view · ','相同画面 · ')+ref+' #'+first+' ↗'
    id('branchRef').href='#action/'+ref+'/2/1'
    id('branchTransfer').textContent=t('Handover · ','接管 · ')+'#'+control
    id('branchTransfer').onclick=()=>seek(control)
    id('branchOrigin').textContent=t('Request · ','改口 · ')+'#'+first
    id('branchOrigin').onclick=()=>seek(first)
    for(const btn of id('branchSelect').querySelectorAll('button')){
      btn.setAttribute('aria-pressed',String(btn.dataset.held===held))
      btn.onclick=()=>{load(btn.dataset.held);mark()}
    }
    const back=active.find(x=>x.trial.edit==='return').trial
    const request=back.requests[1], home=request.query.measurements.cartons[request.query.held-1].home
    const firstMove=back.starts.find(s=>s.seq===2).call.xyz_mm
    const error=(1000*back.objects[request.held].origin_xy_m).toFixed(2)
    id('branchNote').textContent=t(
      'The return instruction produced X = '+firstMove[0]+' mm. The original position was X = '+home[0]+' mm. The carton settled '+error+' mm from its starting point in the horizontal plane.',
      '放回原处时，模型生成的第一行指定 X = '+firstMove[0]+' mm，原点是 X = '+home[0]+' mm。纸盒静止后的水平误差为 '+error+' mm。')
    active.forEach(listen)
    seek(at??first,false)
  }
  toggle.onclick=()=>{if(playing)seek(step);else start()}
  rail.oninput=()=>seek(Number(rail.value))
  id('branchPrev').onclick=()=>seek(step-1)
  id('branchNext').onclick=()=>seek(step+1)
  document.addEventListener('play',e=>{
    if(playing&&e.target.tagName==='VIDEO'&&!id('branches').contains(e.target))seek(step,false)
  },true)
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)seek(step,false)})
  window.branchesPlaying=()=>playing
  window.openBranches=load
  window.renderBranches=language=>{
    zh=language
    id('branchPrev').setAttribute('aria-label',t('Previous step','上一步'))
    id('branchNext').setAttribute('aria-label',t('Next step','下一步'))
    load(held||'juice',step)
  }
})()
