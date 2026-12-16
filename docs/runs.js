// Every row refers to a recorded start. Counters use the same disjoint categories as attempts.csv.
;(()=>{
  'use strict'
  const $=id=>document.getElementById(id)
  const log=window.RUN_LOG
  const starts=log.runs.map((a,i)=>({...a,id:i+1})).reverse()
  const root=document.documentElement
  const url=new URL(location.href)
  let lang=url.searchParams.get('lang')
  try{
    lang ||= localStorage.getItem('streamrua.lang')
    root.dataset.theme=localStorage.getItem('streamrua.theme') || (matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')
  }catch{}
  let zh=(lang||navigator.language).startsWith('zh')
  let filter='all',task='',mode=''
  let chosen=starts.find(r=>r.run===location.hash.slice(1))||starts.find(r=>r.selected_trace==='D05')
  const t=(en,cn)=>zh?cn:en
  const el=(tag,content,cls)=>{
    const e=document.createElement(tag)
    if(content!=null)e.textContent=content
    if(cls)e.className=cls
    return e
  }
  const label=outcome=>({
    all:t('All','全部'),pass:t('Passed','通过'),fail:t('Failed','失败'),
    startup:t('No reset','未初始化'),untriggered:t('Missed trigger','未触发'),
    selected:t('In gallery','网页选片')
  })[outcome]
  const human=x=>x?x.replaceAll('|',' → '):'—'
  const ms=x=>x?x.split('|').map(v=>Number(v).toFixed(1)).join(' / ')+' ms':'—'
  function inspect(row){
    const host=$('focus')
    host.replaceChildren()
    if(!row){host.hidden=true;return}
    host.hidden=false
    host.append(el('h2',row.case+' · '+label(row.outcome)),el('code',row.run))
    const dl=el('dl')
    function pair(key,value){dl.append(el('dt',key),el('dd',value))}
    pair(t('Controller protocol','动作协议'),'v'+row.protocol+' / '+row.speed)
    pair(t('Schedule','调度方式'),row.mode)
    if(row.outcome!=='startup'){
      pair(t('Instruction steps','指令步'),human(row.command_steps))
      pair(t('Active versions','执行版本'),human(row.owner_order))
      pair(t('First steps of each version','各版本首步'),human(row.commit_steps))
      if(row.revision_handover_ms)pair(t('Time to handover','改口至交接'),ms(row.revision_handover_ms))
      if(row.turn_ms)pair(t('Physical turn','实际转向'),ms(row.turn_ms))
      if(row.revision_window_max_ms)pair(t('Max gap during revisions','改口窗口最大间隔'),ms(row.revision_window_max_ms))
      pair(t('Max gap, full run','全程最大间隔'),ms(row.full_control_max_ms))
      pair(t('Motion stalls','运动停顿'),row.stalls)
      pair(t('Version errors','版本错误'),row.version_errors)
      pair(t('Native milk predicate','原生牛奶入篮谓词'),row.native_milk==='True'?t('true','真'):t('false','假'))
      pair(t('Recomputed controls','重算控制步'),row.replayed_controls)
      pair(t('Rerendered frames','逐帧比对'),row.rerendered_frames+' / '+row.raw_frames)
    }
    host.append(dl)
    if(row.outcome==='startup')host.append(el('p',t('LIBERO was missing from the import path. This start ended before reset. The launcher now retains the simulator path.','当时没有载入 LIBERO 路径，重置前即退出。启动脚本已经修正。'),'note'))
    if(row.outcome==='fail')host.append(el('p',row.boundary_steps
      ? t('At step '+row.boundary_steps+' the arm ran out of braking distance and stopped before gripping. The replacement was still pending.','第 '+row.boundary_steps+' 步制动余量已耗尽。新动作仍在等待，控制器在闭爪前停下。')
      : t('A movement stall was detected at step 89. The receipt check also failed. Both failures remain in the experiment log.','第 89 步检出运动停顿。收件检查也没有通过，两项失败均保留。'),'note'))
    if(row.case==='D09')host.append(el('p',t('Includes one second of deliberately delayed delivery.','包含人为延迟交付的一秒。')))
    if(row.selected_trace){
      const a=el('a',t('Open this model output ↗','打开本回合的模型输出 ↗'))
      const version=row.command_steps.includes('|')&&row.case!=='D03'?2:1
      a.href='reference.html#action/'+row.selected_trace+'/'+version+'/1'
      host.append(a)
    }
  }
  function rows(restore){
    const shown=starts.filter(r=>(!task||r.case===task)&&(!mode||r.mode===mode)
       &&(filter==='all'||(filter==='selected'?r.selected_trace:r.outcome===filter)))
    if(!shown.includes(chosen))chosen=shown[0]
    const body=$('all')
    $('total').textContent=shown.length+' / '+starts.length+' '+t('starts','次启动')
    body.replaceChildren()
    if(!shown.length)body.append(el('p',t('No matches. Reset filters to see all starts.','没有匹配的启动记录，可重置筛选。'),'none'))
    for(const row of shown){
      const b=el('button',null,'logrow')
      b.type='button'
      b.setAttribute('aria-pressed',String(row===chosen))
      b.append(el('code',String(row.id).padStart(2,'0')),el('strong',row.case),el('code',row.mode),
        el('span',label(row.outcome),row.outcome==='pass'?'ok':'bad'),el('code',row.steps||'—'))
      b.onclick=()=>{
        body.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false')
        b.setAttribute('aria-pressed','true')
        chosen=row;inspect(row)
        history.replaceState(null,'','#'+row.run)
        if(innerWidth<896&&$('focus').getBoundingClientRect().top>innerHeight*0.72)$('focus').scrollIntoView({block:'start'})
      }
      body.append(b)
    }
    inspect(chosen)
    const focus=body.querySelector('[aria-pressed=true]')
    if(restore&&focus)body.scrollTop=Math.max(0,focus.offsetTop-body.firstElementChild.offsetTop-80)
    else body.scrollTop=0
    if(location.hash&&chosen?.run!==location.hash.slice(1))history.replaceState(null,'',location.pathname+location.search)
  }
  function render(){
    root.lang=zh?'zh-CN':'en'
    document.title=t('Run log','实验记录')+' · Skydive StreamRUA'
    $('switchLang').textContent=t('中文','EN')
    $('switchLang').setAttribute('aria-label',t('切换到中文','Read in English'))
    $('count').replaceChildren()
    const totals=log.totals
    for(const [name,value] of [
      [t('Passed / all starts','通过 / 全部启动'),totals.pass+' / '+totals.started],
      [t('Failures in motion','运动中失败'),totals.fail],
      [t('Startup failures','启动失败'),totals.startup],
      [t('Frames checked','已复核画面'),log.rerendered.toLocaleString('en-US')]]){
        const box=el('span',name);box.prepend(el('strong',value));$('count').append(box)
      }
    $('outcomes').replaceChildren()
    $('outcomes').setAttribute('aria-label',t('Filter outcomes','按结果筛选'))
    for(const key of ['all','selected','pass','fail','startup']){
      const b=el('button',label(key))
      b.setAttribute('aria-pressed',String(key===filter))
      b.onclick=()=>{filter=key;render();$('outcomes').querySelector('[aria-pressed=true]').focus({preventScroll:true})}
      $('outcomes').append(b)
    }
    function select(id,placeholder,items,value,change){
      const box=$(id)
      box.replaceChildren(new Option(placeholder,''))
      box.setAttribute('aria-label',placeholder)
      for(const k of items)box.add(new Option(k,k))
      box.value=value;box.onchange=()=>{change(box.value);rows(false)}
    }
    select('caseFilter',t('All cases','所有任务'),Object.keys(log.by_case),task,v=>{task=v})
    select('modeFilter',t('All modes','所有调度'),new Set(starts.map(r=>r.mode)),mode,v=>{mode=v})
    $('column').replaceChildren(...['#',t('Case','任务'),t('Schedule','调度'),t('Outcome','结果'),t('Steps','步数')].map(v=>el('span',v)))
    rows(true)
  }
  $('clear').onclick=()=>{task=mode='';filter='all';chosen=starts.find(r=>r.selected_trace==='D05');render()}
  $('switchLang').onclick=()=>{
    zh=!zh
    try{localStorage.setItem('streamrua.lang',zh?'zh':'en')}catch{}
    url.hash=location.hash;url.searchParams.set('lang',zh?'zh':'en')
    history.replaceState(null,'',url)
    render()
  }
  render()
})()
