'use strict'
// The cursor is driven by media time, including seeks, not a separate timer.
// Use the call visible at each sample. A reading hold stretches only that
// sample. For sub-frame measurements see the host intervals in camera_lanes.
window.streamChart=({host,d,edited,tr,jump})=>{
  const add=(parent,tag,name,text)=>{
    const el=document.createElement(tag)
    el.className=name
    if(text!=null)el.textContent=text
    parent.append(el)
    return el
  }
  const calls=d.events.filter(e=>e.event==='reply'&&['resolve','vision','plan','motion'].includes(e.kind))
  const jobs=new Map(d.events.filter(e=>e.event==='dispatch').map(e=>[e.seq,e]))
  const models=d.config.replicas
  const frames=edited||d.steps.map((r,i)=>({
    at:d.times[i],step:r.step,ns:r.begin_ns||0,arm:r.version,version:r.requested
  }))
  const end=frames.at(-1).at+50
  const phases={
    resolve:tr('理解','Resolve'),vision:tr('看图','Vision'),plan:tr('计划','Plan'),
    motion:tr('动作','Moves'),check:tr('复核','Check')
  }
  host.replaceChildren()
  host.classList.add('stream-chart')
  const left=add(host,'div','track-keys')
  const right=add(host,'div','track-data')
  function track(title,items,worker){
    add(left,'span','track-key',title)
    const holder=add(right,'div','stream-track')
    for(let i=0;i<items.length;){
      let j=i+1
      const item=items[i]
      while(j<items.length&&items[j]?.key===item?.key)j++
      if(item){
        const x=frames[i].at/end
        const width=(j===frames.length?end:frames[j].at)/end-x
        const cell=add(holder,'button','track-segment',item.title)
        cell.style.left=x*100+'%'
        cell.style.width=width*100+'%'
        cell.dataset.version=item.version
        cell.dataset.kind=item.kind
        cell.dataset.at=frames[i].at
        cell.dataset.until=j===frames.length?end:frames[j].at
        if(item.seq)cell.dataset.seq=item.seq
        cell.title=title+' · '+item.title+' · '+tr('第 ','Step ')+frames[i].step+tr(' 步','')
        cell.setAttribute('aria-label',cell.title)
        if(width<.047)cell.classList.add('tick-only')
        const start=i
        cell.onclick=()=>jump(frames[start],worker,item.seq,item.kind)
      }
      i=j
    }
  }
  function currentCall(f,i){
    // Edited recordings include the last I/O pair as well as the active
    // inference. The chart represents the latter, matching the call log.
    const active=f.lanes?.[i]
    const call=edited?active?.running&&{kind:active.running,seq:active.seq}:
      calls.find(c=>c.worker===i&&(c.compute_ns??c.start_ns)<=f.ns&&f.ns<c.end_ns)
    if(!call)return null
    const q=jobs.get(call.seq), version=q.version
    const kind=q.task==='check'&&call.kind==='vision'?'check':call.kind
    return {title:'v'+version+' '+phases[kind],key:call.seq+kind,kind,version,seq:call.seq}
  }
  function versionLane(v,kind){
    if(!v)return null
    const title=kind==='arm'?'v'+v+' '+tr('执行','active'):'v'+v
    return {title,key:v,version:v,kind}
  }
  track(tr('指令','Request'),frames.map(f=>versionLane(f.version,'request')))
  models.forEach((model,i)=>track('GPU '+model.cuda_index,frames.map(f=>currentCall(f,i)),i))
  track(tr('机械臂','Arm'),frames.map(f=>versionLane(f.arm,'arm')))
  const cursor=add(right,'i','flow-cursor')
  cursor.setAttribute('aria-hidden','true')
  // Dragging follows the background time scale. A plain click on a
  // coloured block still jumps to that call's first sample.
  let pointer=null,ignoreClick=false,pending=0
  function scrub(x){
    const box=right.getBoundingClientRect()
    const at=Math.max(0,Math.min(end-1,Math.round(end*(x-box.left)/box.width)))
    const frame=frames.findLast(f=>f.at<=at)||frames[0]
    jump(frame,null,null,null,at)
  }
  right.addEventListener('pointerdown',e=>{
    if(!e.isPrimary||e.button!==0)return
    ignoreClick=false
    pointer={id:e.pointerId,x:e.clientX,drag:false}
  })
  right.addEventListener('pointermove',e=>{
    if(pointer?.id!==e.pointerId||!e.buttons)return
    if(!pointer.drag&&Math.abs(e.clientX-pointer.x)<4)return
    if(!pointer.drag)right.setPointerCapture(e.pointerId)
    pointer.drag=true
    cancelAnimationFrame(pending)
    pending=requestAnimationFrame(()=>scrub(e.clientX))
  })
  right.addEventListener('pointerup',e=>{
    if(e.pointerId!==pointer?.id)return
    cancelAnimationFrame(pending)
    if(pointer.drag||!e.target.closest('button')){
      ignoreClick=true
      scrub(e.clientX)
    }
    pointer=null
  })
  right.addEventListener('click',e=>{
    if(ignoreClick&&e.detail){
      e.preventDefault()
      e.stopPropagation()
      ignoreClick=false
    }
  },true)
  right.addEventListener('pointercancel',()=>{pointer=null;cancelAnimationFrame(pending)})
  let prev=-1,previousWidth=0
  const bars=Array.from(right.querySelectorAll('button'))
  return ms=>{
    const x=Math.min(1,Math.max(0,ms/end))
    cursor.style.left=x*100+'%'
    const width=right.clientWidth
    if(ms===prev&&width===previousWidth)return
    prev=ms
    for(const bar of bars){
      const from=Number(bar.dataset.at),to=Number(bar.dataset.until)
      const active=from<=ms+.02&&ms+.02<to
      if(bar.classList.contains('now')!==active)bar.classList.toggle('now',active)
      if(width!==previousWidth){
        const pixels=width*(to-from)/end
        const small=pixels<bar.scrollWidth-1||pixels<bar.textContent.length*7+9
        bar.classList.toggle('tick-only',small)
      }
    }
    previousWidth=width
  }
}
