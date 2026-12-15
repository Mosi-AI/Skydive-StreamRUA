// Every point belongs to the same physical step on its own clock.
;(()=>{
  'use strict'
  let active,selected
  const make=(tag,text,cls)=>{
    const el=document.createElement(tag)
    if(cls)el.className=cls
    if(text!=null)el.textContent=text
    return el
  }
  const ms=value=>Number.isFinite(value)?value.toFixed(1)+' ms':'—'
  window.renderDisplay=(zh,preselect)=>{
    const host=document.getElementById('displayTiming')
    const data=window.PRESENTATION
    if(!host||!data?.length)return
    host.hidden=false
    const t=(en,cn)=>zh?cn:en
    const names={
      text:t('Keyboard','键盘改口'),voice:t('Virtual microphone','虚拟麦克风'),
      pause:t('Pause and resume','暂停后继续'),burst:t('Three quick edits','三次连续改口')
    }
    const byName=name=>data.find(r=>r.run===name)
    const current=byName(preselect)||byName(active)||data.find(r=>r.passed&&r.test==='text')||data[0]
    if(active!==current.run)selected=current.turn
    active=current.run
    const voice=current.test==='voice'
    const pick=make('select')
    pick.id='displayPick'
    pick.setAttribute('aria-label',t('Local browser run','本机网页回合'))
    const counts={}
    for(const r of data){
      const n=counts[r.test]=(counts[r.test]||0)+1
      const extra=data.filter(x=>x.test===r.test).length>1?' · '+n:''
      pick.add(new Option(names[r.test]+extra+(r.passed?'':t(' · failed',' · 未通过')),r.run,false,r===current))
    }
    pick.onchange=()=>{
      history.replaceState(null,'','#display/'+pick.value)
      window.renderDisplay(zh,pick.value)
      document.getElementById('displayPick').focus({preventScroll:true})
    }
    const head=make('div',null,'pairHeading')
    head.append(make('h3',t('When did the turn appear on screen?','什么时候能在屏幕上看见转向？')),pick)
    const origin=voice?t('button release','松开录音键'):t('the final Enter key','最后一次回车')
    const caption=make('p',t(
      'Separate local Chromium run. The server clock starts on receipt. The browser clock starts at '+origin+'. Drag to compare the same step on both clocks.',
      '本地 Chromium 实测。服务端从收件计时，浏览器从'+origin+'计时。拖动滑块对照同一控制步。'))
    const grid=make('div',null,'displayGrid')
    const chart=make('div',null,'displayChart')
    const steps=current.steps
    const turn=steps.find(s=>s.step===current.turn)
    const values=steps.flatMap(s=>[s.physical_ms,s.visible_ms]).filter(Number.isFinite)
    const low=Math.min(...values,0),high=Math.max(...values,1)
    const offset=v=>(2+96*(v-low)/(high-low))+'%'
    const ranges=make('input')
    ranges.id='displayStep'
    ranges.type='range'
    ranges.min=steps[0].step
    ranges.max=steps.at(-1).step
    ranges.step=1
    ranges.setAttribute('aria-label',t('Shown control step','显示控制步'))
    const tracks=[]
    for(const [field,label] of [['physical_ms',t('Physics','物理步结束')],['visible_ms',t('Browser','网页呈现')]]){
      const row=make('div',null,'displayRow')
      const bar=make('div',null,'displayBar')
      bar.setAttribute('aria-hidden','true')
      const zero=make('i')
      zero.style.left=offset(0)
      bar.append(zero)
      const points=[]
      for(const s of steps){
        const v=s[field]
        if(!Number.isFinite(v))continue
        const mark=make('span',null,s.step>=current.commit?'revised':'original')
        mark.style.left=offset(v)
        mark.title='#'+s.step+' · '+ms(v)
        mark.dataset.step=s.step
        points.push(mark)
        bar.append(mark)
      }
      bar.onclick=e=>{
        const box=bar.getBoundingClientRect()
        const time=low+((e.clientX-box.left)/box.width-.02)/.96*(high-low)
        const options=steps.filter(s=>Number.isFinite(s[field]))
        if(options.length)show(options.sort((a,b)=>Math.abs(a[field]-time)-Math.abs(b[field]-time))[0].step)
      }
      const stamp=make('output')
      stamp.setAttribute('for','displayStep')
      row.append(make('span',label),bar,stamp)
      tracks.push({field,points,stamp})
      chart.append(row)
    }
    const slider=make('div',null,'motionRange')
    slider.append(make('span','#'+ranges.min),ranges,make('span','#'+ranges.max))
    const focus=make('div',null,'displaySelection')
    const readout=make('code')
    const first=make('button',t('Handover','交接'))
    const change=make('button',t('Physical turn','转向'))
    first.onclick=()=>show(current.commit)
    change.onclick=()=>show(current.turn)
    focus.append(readout,first,change)
    chart.append(slider,focus)
    function show(n){
      const frame=steps.find(f=>f.step===n)||turn
      selected=frame.step
      ranges.value=selected
      readout.textContent='#'+selected+' · v'+frame.version+' · '+(frame.call||'—')
      ranges.setAttribute('aria-valuetext',readout.textContent)
      for(const {points,field,stamp} of tracks){
        stamp.textContent=ms(frame[field])
        for(const p of points)p.classList.toggle('chosen',+p.dataset.step===selected)
      }
      first.setAttribute('aria-pressed',String(selected===current.commit))
      change.setAttribute('aria-pressed',String(selected===current.turn))
    }
    ranges.oninput=()=>show(+ranges.value)
    const stats=make('dl',null,'displaySummary')
    const add=(name,value)=>stats.append(make('dt',name),make('dd',value))
    add(t('First XYZ to control','首条 XYZ 返回至接管'),ms(current.commit_ms-current.first_action_ms))
    add(t('Receipt to physical turn','收件至实际转向'),ms(turn.physical_ms))
    add(voice?t('Release to turn on screen','松键至画面转向'):t('Enter to turn on screen','回车至画面转向'),ms(turn.visible_ms))
    add(t('Frames in the switch window','切换窗口呈现帧数'),current.observed+' / '+steps.length)
    add(t('Longest presentation gap','窗口内最长呈现间隔'),ms(current.presented_max))
    add(t('Median frame age, estimated','画面年龄中位数，估计'),ms(current.age_ms))
    grid.append(chart,stats)
    const notes=[t('Orange marks the new program. Presentation uses the animation-frame callback after drawing.','橙色表示新程序。用绘制后的下一次动画帧回调估计呈现时间。')]
    if(current.display_ms)notes.push(t('Display buffer ','显示缓冲 ')+ms(current.display_ms)+t('.','。'))
    if(voice && current.speech.audio_ms){
      notes.push(t('The virtual microphone played synthetic speech.','虚拟麦克风播放合成语音。'))
      if('fixture_transcript_exact' in current.speech)notes.push(current.speech.fixture_transcript_exact
        ?t('The transcript matched the fixture.','识别定稿逐字匹配。')
        :t('The transcript differed from the fixture.','识别定稿与原句有出入。'))
    }
    if(current.burst){
      notes.push(t('Only the last of three edits took control.','三次改口中只有最后一次接管。'))
      for(const v of current.burst.cancelled_before_motion||[])
        notes.push(t('v'+v+' stopped after the visual choice.','v'+v+' 在视觉选择后退出。'))
      for(const [v,n] of current.burst.cancelled_during_motion_decode||[])
        notes.push(t('v'+v+' stopped at token '+n+' before its first waypoint.',
          'v'+v+' 在第 '+n+' 个 token 退出，没发出路点。'))
    }
    notes.push(t('Full run','全回合')+' · '+(current.full_complete?t('all frames recorded','帧记录完整'):t('incomplete capture','帧记录不完整'))+' · '+t('max gap ','最长间隔 ')+ms(current.full_max))
    const footer=make('div',null,'displayFoot')
    const raw=make('a',t('Per-frame clocks ↗','逐帧时间 ↗'),'blueLink')
    raw.href='data/browser/'+current.run+'.json'
    raw.title='Chromium '+current.browser+' · '+current.run
    footer.append(make('p',notes.join(' ')),raw)
    host.replaceChildren(head,caption,grid,footer)
    show(selected)
  }
})()
