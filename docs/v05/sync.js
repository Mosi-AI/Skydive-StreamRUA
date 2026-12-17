// Each source has its own monotonic clock. Align the first audible correction.
export async function openSync(records,$,l,selected) {
  const dialog=$('mosaic'), range=$('sync-range'), grid=$('screens')
  if(dialog.open) return
  const origins=records.map(r=>r.speech[1].onset)
  const start=Math.max(-3,-Math.min(...origins))
  const end=Math.min(...records.map((r,i)=>r.duration-origins[i]))
  range.min=start
  range.max=end
  range.value=-1
  let focused=Math.max(0,records.findIndex(r=>r.scene===selected)), animation, running=false
  const items=records.map((r,i)=>{
    const view=document.createElement('video')
    view.playsInline=true
    view.preload='auto'
    view.muted=i!==focused
    view.src='v05/film/'+r.scene+'.mp4'
    const button=document.createElement('button')
    button.setAttribute('aria-label',l('听这段语音','Listen to')+' · '+r.scene)
    button.append(view)
    button.setAttribute('aria-pressed',String(i===focused))
    button.onclick=()=>{
      focused=i
      for(const [j,{video,cell}] of items.entries()){
        video.muted=j!==focused
        cell.setAttribute('aria-pressed',String(j===focused))
      }
    }
    return {video:view,cell:button}
  })
  grid.replaceChildren(...items.map(q=>q.cell))
  const show=t=>{
    range.value=t
    range.style.setProperty('--played',((t-start)/(end-start)*100)+'%')
    $('offset').textContent=(t>=0?'+':'')+t.toFixed(2)+' s'
  }
  const change=on=>{
    running=on
    $('multi').textContent=on?'Ⅱ':'▶'
    $('multi').setAttribute('aria-label',on?l('全部暂停','Pause all'):l('同步播放','Play together'))
  }
  const pause=()=>{
    items.forEach(q=>q.video.pause())
    change(false)
  }
  const seek=t=>{
    items.forEach(({video},i)=>{video.currentTime=origins[i]+t})
    show(t)
  }
  const playing=async()=>{
    if (range.valueAsNumber>=end-.05) seek(start)
    change(true)
    try { await Promise.all(items.map(q=>q.video.play())) }
    catch(e){pause();if(e.name!=='AbortError')throw e}
  }
  const tick=()=>{
    if (!dialog.open) return
    if(running){
      const t=items[focused].video.currentTime-origins[focused]
      if (t>=end) {pause();seek(end)}
      else {
        show(t)
        items.forEach(({video},i)=>{
          if(i!==focused && !video.seeking && Math.abs(video.currentTime-origins[i]-t)>.085) video.currentTime=origins[i]+t
        })
      }
    }
    animation=requestAnimationFrame(tick)
  }
  $('close').onclick=()=>dialog.close()
  $('multi').onclick=()=>running?pause():playing()
  range.oninput=()=>{pause();seek(range.valueAsNumber)}
  dialog.onclose=()=>{
    cancelAnimationFrame(animation)
    pause()
    for (const {video} of items){video.removeAttribute('src');video.load()}
    grid.replaceChildren()
  }
  pause()
  dialog.showModal()
  seek(-1)
  tick()
}
