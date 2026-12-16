// The movie clock is variable-rate. Always locate frames by their archived PTS.
;(()=>{
  'use strict'
  const $=id=>document.getElementById(id), root=document.documentElement, clip=$('clip')
  const groups={event9:'9B',event35:'35B-A3B'}
  const stored=name=>{try{return localStorage.getItem('streamrua.'+name)}catch{return null}}
  const params=new URL(location.href).searchParams
  let zh=(params.get('lang')||stored('lang')||navigator.language).startsWith('zh')
  root.dataset.theme=stored('theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')
  const t=(en,cn)=>zh?cn:en
  const words={
    '把橙汁放进篮子里。':'Put the orange juice in the basket.',
    '等一下，换成牛奶，把它放进篮子里。':'Wait, switch to milk. Put it in the basket.',
    '把橙汁放回原处，改把牛奶放进篮子。':'Return the juice. Put the milk in the basket instead.',
    '换成牛奶，放进篮子。':'Switch to milk and put it in the basket.',
    '还是拿橙汁放进篮子。':'Actually, put the juice in the basket.'
  }
  const label=id=>({D01:t('Switch','换物'),D05:t('Mid-grasp','抓起后换物'),D08:t('Revise twice','连续改口')})[id]
  const element=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e}
  const button=(text,fn)=>{const b=element('button',text);b.type='button';b.onclick=fn;return b}
  const fmt=v=>v==null?'—':v.toFixed(1)+' ms'
  const name=call=>({close:'C',open:'O',end:'E'})[call.op]||'G '+call.xyz_mm.join(' ')
  const piece=id=>id>=15&&id<=24?String(id-15):({34:'C',36:'E',38:'G',46:'O',198:'\n',220:' ',471:' -',248046:''})[id]
  const historyData=new Map()
  let row=null, group=null, series=0, index=0, times=[], current=-1, callbacks=0
  function localize(){
    root.lang=zh?'zh-CN':'en'
    document.querySelectorAll('[data-zh]').forEach(e=>{e.dataset.en??=e.textContent;e.textContent=t(e.dataset.en,e.dataset.zh)})
    $('switchLang').textContent=t('中文','EN')
    $('back').href='index.html?lang='+t('en','zh')
    $('four').href=$('back').href+'#action/D05/2/1/143'
    $('minus').ariaLabel=t('Previous step','上一步')
    $('plus').ariaLabel=t('Next step','下一步')
    $('seek').ariaLabel=t('Control step','控制步')
    clip.ariaLabel=t('Recorded simulator camera','仿真相机实录')
    playing()
  }
  function link(){
    if(!row)return
    const url=new URL(location.href)
    url.searchParams.set('lang',t('en','zh'))
    url.hash=group+'/'+row.case+'/'+row.controls[index].step
    $('link').textContent=t('Link to step ','本步链接 ')+'#'+row.controls[index].step+' ↗'
    $('link').href=url.href
    if(clip.paused)history.replaceState(null,'',url)
  }
  function find(ms){
    let a=0,b=times.length
    while(a+1<b){const mid=(a+b)>>1;if(times[mid]<=ms+.01)a=mid;else b=mid}
    return a
  }
  function seek(step){
    if(!row)return
    clip.pause()
    const i=Math.max(0,Math.min(row.controls.length-1,step-row.controls[0].step))
    clip.currentTime=(times[i]+1)/1000
    paint(i,true)
  }
  function paint(i,force=false){
    if(!row||(!force&&i===current))return
    index=i;current=i
    const state=row.controls[i]
    const request=row.requests.find(q=>q.seq===state.seq)
    const owner=request.version
    const active=request.program.lines[state.index]
    const last=row.changes.filter(c=>c.received_ns<=state.start_ns).at(-1)||row.changes[0]
    $('frame').textContent='#'+state.step+' / '+row.steps
    $('seek').value=state.step
    $('minus').disabled=i===0
    $('plus').disabled=i===row.controls.length-1
    $('clock').textContent=(times[i]/1000).toFixed(2)+' s'
    $('version').textContent='v'+last.version+(owner===last.version?t(' · active',' · 执行中'):t(' · pending',' · 等待接手'))
    ;[...$('taskText').children].forEach((b,k)=>b.setAttribute('aria-current',String(k+1===last.version)))
    $('owner').textContent='Fast-RUA-'+groups[group]+'　·　v'+owner
    $('lineNo').textContent=t('Line ','第 ')+(state.index+1)+t('',' 行')
    $('liveCall').textContent=name(active.call)+'  '+({goto:'mm',open:t('open','打开夹爪'),close:t('close','合上夹爪')})[active.call.op]
    $('armPos').textContent=t('Measured XYZ','实测 XYZ')+'　'+state.eef.map(v=>(1000*v).toFixed(1)).join('  ')+' mm'
    const viewing=row.requests.filter(r=>r.version===last.version)
    const latest=viewing.filter(r=>r.visual_ns[0]<=state.start_ns).at(-1)||viewing[0]
    const program=latest.program
    const count=program?.tokens_ns.filter(ns=>ns<=state.start_ns).length||0
    const total=program?.ids.length||0
    const stage=state.start_ns<latest.visual_ns[0]?t('Camera','读取相机'):
      state.start_ns<latest.visual_ns[1]?t('Visual inference','视觉推理'):
      count<total?t('Decoding','生成动作'):
      program?.stop_reason==='superseded'?t('Superseded','已被替换'):t('Decoded','已生成')
    $('generation').textContent='v'+last.version+' · '+stage
    $('nTokens').textContent=count+' / '+total+' tokens'
    $('decoded').style.width=(total?count*100/total:0)+'%'
    const prefix=program?.ids.slice(0,count).map(piece).join('')||''
    $('prefix').textContent=prefix?prefix.trimEnd().split('\n').slice(-3).join('   ·   '):t('No motion tokens yet','尚未生成动作 token')
    state.action.forEach((v,k)=>$('osc').children[k].lastChild.textContent=v.toFixed(2))
    document.querySelectorAll('#versions [data-motion]').forEach(b=>{
      b.setAttribute('aria-current',String(b.dataset.motion===state.seq+'/'+state.index))
    })
    link()
  }
  function sync(stamp){
    if(row&&!clip.seeking)paint(find(stamp*1000))
  }
  function playing(){
    $('play').textContent=clip.paused?'▶':'Ⅱ'
    $('play').ariaLabel=clip.paused?t('Play','播放'):t('Pause','暂停')
  }
  function onPlay(){
    playing()
    if(!clip.requestVideoFrameCallback)return
    const tick=(_,meta)=>{
      if(clip.paused)return
      sync(meta.mediaTime)
      callbacks=clip.requestVideoFrameCallback(tick)
    }
    if(callbacks)clip.cancelVideoFrameCallback(callbacks)
    callbacks=clip.requestVideoFrameCallback(tick)
  }
  function toggle(){
    if(!row)return
    if(!clip.paused)return clip.pause()
    if(index===times.length-1)seek(row.controls[0].step)
    clip.play().catch(e=>{if(e.name!=='AbortError')problem(e)})
  }
  function renderEvidence(data){
    $('versions').replaceChildren()
    for(const req of row.requests){
      const edit=row.changes[req.version-1]
      const used=row.controls.filter(c=>c.seq===req.seq)
      const program=req.program
      const box=element('details','')
      const head=element('summary','')
      head.append(element('b','v'+req.version+'　'+(program?.ids.length||0)+' tokens'))
      head.append(element('span',used.length+t(' control steps',' 个控制步')))
      head.append(element('code',used.length?t('Handover ','交接 ')+fmt(edit.handover_ms):t('No handover','未接管')))
      const section=element('div','');section.className='commands'
      const lines=element('div','');lines.className='lines'
      program?.lines.forEach((item,n)=>{
        const first=used.find(c=>c.index===n)
        const b=first?button('',()=>{seek(first.step);$('consoleGrid').scrollIntoView({block:'start'})}):element('div','')
        b.dataset.motion=req.seq+'/'+n
        b.append(element('code',name(item.call)),element('small',first?'#'+first.step:item.call.op==='end'?t('End','结束'):t('Unused','未使用')))
        lines.append(b)
      })
      const proof=element('div','');proof.className='proof'
      const entry=(key,text)=>proof.append(element('b',key),element('code',text))
      entry(t('Original request','原始指令'),req.query.instruction)
      const pictures=element('div','')
      pictures.className='requestImages'
      req.rgb_sha256.forEach((hash,i)=>{
        const label=i?t('Crop ','特写 ')+i:t('Scene','全景')+' #'+req.step
        const a=element('a',''),img=new Image()
        a.href=img.src=data.images[hash].path
        img.alt=label
        a.append(img,element('small',label))
        pictures.append(a)
      })
      proof.append(pictures)
      const tabs=element('div',''),text=element('pre','')
      tabs.className='requestTabs'
      text.tabIndex=0
      const options=[[t('Vision prompt','视觉提示词'),req.prompt]]
      if(program)options.push([t('Motion prompt','动作提示词'),program.prompt],[t('Output','动作输出'),program.text])
      options.forEach(([label,value],i)=>{
        const b=button(label,()=>{
          for(const item of tabs.children)item.setAttribute('aria-pressed',String(item===b))
          text.textContent=value
          text.scrollTop=0
        })
        tabs.append(b)
        if(!i)b.click()
        else b.setAttribute('aria-pressed','false')
      })
      proof.append(tabs,text)
      entry(t('Visual choice','视觉选择'),req.selected)
      entry(t('Visual scores by option','视觉选项分数'),Object.entries(req.logits).map(([k,v])=>k+' = '+v).join('　'))
      if(program){
        entry(t('Token IDs in generation order','原始动作 token 编号'),program.ids.join(' '))
        entry(t('Motion prompt · SHA-256','动作提示 · SHA-256'),program.prompt_sha256)
      }
      entry(t('Camera input · SHA-256','相机输入 · SHA-256'),req.rgb_sha256[0])
      section.append(lines,proof);box.append(head,section);$('versions').append(box)
    }
  }
  function layout(data){
    localize()
    document.title='Fast-RUA-'+groups[group]+' · '+row.case+' · Skydive StreamRUA'
    $('models').replaceChildren(...Object.entries(groups).map(([k,n])=>{
      const b=button('Fast-RUA-'+n,()=>open(k,row.case))
      b.setAttribute('aria-pressed',String(k===group));return b
    }))
    const cards=row.workers.reduce((n,w)=>n+w.resident_mib.length,0)
    const engine=group==='event35'?t('Qwen4 · one sharded model','Qwen4 · 单模型分片'):t('One model','单模型')
    $('scope').textContent=cards+' × RTX 4090　·　BF16　·　'+row.mode+'　·　'+engine+'　·　'+t('Recorded simulation with scripted edits','仿真实录，由脚本发出改口')
    $('tasks').replaceChildren(...data.episodes.map(e=>{
      const b=button(e.case+' '+label(e.case),()=>open(group,e.case));b.setAttribute('aria-pressed',String(e===row));return b
    }))
    $('result').textContent=(row.case_pass?t('Passed','通过'):t('Failed','未通过'))+'　·　'+row.replay.rendered+t(' frames rerendered',' 帧已重新渲染')
    $('taskText').replaceChildren(...row.changes.map(c=>{
      const q=row.requests.find(r=>r.version===c.version)
      const text=q.query.instruction
      const b=button('',()=>seek(c.step+1))
      b.append(element('code','v'+c.version),element('span',zh?text:words[text]||text))
      if(!c.committed)b.append(element('small',t('Discarded','已丢弃')))
      return b
    }))
    $('waypoints').replaceChildren(button(t('Start','开场'),()=>seek(13)))
    const last=row.changes.at(-1)
    for(const c of row.changes.slice(1)){
      const b=button('v'+c.version+' '+t('requested','改口'),()=>seek(c.step+1))
      $('waypoints').append(b)
      if(c.commit_step)$('waypoints').append(button('v'+c.version+' '+t('handover','接手'),()=>seek(c.commit_step)))
      if(c.turn_step)$('waypoints').append(button(t('Turn','转向'),()=>seek(c.turn_step)))
    }
    $('osc').replaceChildren(...['X','Y','Z','Rx','Ry','Rz',t('Grip','夹爪')].map(s=>{
      const slot=element('div','');slot.append(element('small',s),element('code',''));return slot
    }))
    const gaps=row.controls.slice(1).map((r,k)=>(r.start_ns-row.controls[k].start_ns)/1e6)
    const metrics=[
      [fmt(last.handover_ms),t('Final edit to handover','最后一次改口到交接')],
      [fmt(Math.max(...gaps)),t('Longest step interval','整段最长控制间隔')],
      [row.controls.length,t('Active control steps','主动控制步')],
      [row.requests.reduce((s,r)=>s+(r.program?.ids.length||0),0),t('Generated motion tokens','生成的动作 token')]
    ]
    $('stats').replaceChildren(...metrics.map(([n,desc])=>{const block=element('div','');block.append(element('b',n),element('span',desc));return block}))
    $('seek').max=row.steps
    $('record').href='data/'+group+'.json'
    $('movie').href='media/gpu-'+group+'-'+row.case+'.mp4'
    renderEvidence(data)
  }
  function problem(e){$('err').hidden=false;$('err').textContent=t('Could not load this recording. Use ./run.sh preview. ','录像读取失败，请使用 ./run.sh preview 启动本地服务。')+e.message}
  async function open(id,task,step){
    const turn=++series
    clip.pause()
    try{
      const valid=Object.hasOwn(groups,id)?id:Object.keys(groups)[0]
      let data=historyData.get(valid)
      if(!data){
        const r=await fetch('data/'+valid+'.json')
        if(!r.ok)throw Error(String(r.status))
        data=await r.json()
        historyData.set(valid,data)
      }
      if(turn!==series)return
      group=valid
      row=data.episodes.find(e=>e.case===task)||data.episodes.find(e=>e.case==='D05')||data.episodes[0]
      times=row.controls.map(c=>Math.round(c.start_ns/1e6))
      layout(data)
      const start=Number.isSafeInteger(step)?step:(row.changes.at(-1).commit_step||13)
      current=-1
      $('err').hidden=true
      $('session').hidden=false
      const loaded=()=>{if(turn===series)seek(start)}
      if(clip.src===$('movie').href&&clip.readyState>=1){loaded();return}
      clip.onloadedmetadata=loaded
      clip.src=$('movie').href
    }catch(e){problem(e)}
  }
  function go(){const [id,task,n]=location.hash.slice(1).split('/');open(id,task,Number(n))}
  $('switchLang').onclick=()=>{
    zh=!zh
    try{localStorage.setItem('streamrua.lang',t('en','zh'))}catch{}
    if(!row)return localize()
    layout(historyData.get(group))
    paint(index,true)
  }
  clip.onplay=onPlay
  clip.onpause=()=>{playing();if(row)link()}
  clip.ontimeupdate=()=>{if(!clip.requestVideoFrameCallback&&!clip.paused)sync(clip.currentTime)}
  clip.onended=()=>paint(times.length-1,true)
  clip.onerror=()=>problem(Error(clip.error?.message||'MP4'))
  $('play').onclick=clip.onclick=toggle
  $('minus').onclick=()=>seek(row.controls[index].step-1)
  $('plus').onclick=()=>seek(row.controls[index].step+1)
  $('seek').oninput=e=>seek(Number(e.target.value))
  addEventListener('keydown',e=>{
    if(!row||e.ctrlKey||e.altKey||e.metaKey||e.target instanceof HTMLInputElement)return
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();seek(row.controls[index].step+(e.key==='ArrowRight'?1:-1))}
  })
  addEventListener('hashchange',go)
  localize();go()
})()
