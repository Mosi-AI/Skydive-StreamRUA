// Each dot comes from a timestamped env.step. No interpolated control ticks.
;(()=>{
  'use strict'
  const $=id=>document.getElementById(id)
  const modes=['serial-1','event-1','stream-1','stream-4']
  let chosen=1
  window.renderPairs=(task,zh,preselect)=>{
    const records=window.MEASUREMENTS?.timelines
    const host=$('pairs')
    if(!records || !host)return
    const t=(en,cn)=>zh?cn:en
    const burst=task==='D08'
    const groups=new Map()
    for(const row of records){
      if(row.case!==task)continue
      if(!groups.has(row.trial))groups.set(row.trial,new Map())
      groups.get(row.trial).set(row.mode,row)
    }
    const rounds=Array.from(groups.keys()).sort((a,b)=>a-b)
    host.hidden=!rounds.length
    if(host.hidden)return
    if(groups.has(preselect))chosen=preselect
    if(!groups.has(chosen))chosen=rounds[0]
    const stageNames=[
      t('Before vision','视觉前准备'), t('Vision','视觉前向'),
      t('Until first XYZ arrives','至收到首个 XYZ'),t('Until commit','至交接')
    ]
    if(!burst) stageNames.push(t('Until physical turn','至实际转向'))
    const field=burst?'handover_ms':'turn_ms'
    const right=burst?t('Commit','交接'):t('Turn','转向')
    const label=t('Trial','组别')
    const el=(tag,text,cls)=>{
      const a=document.createElement(tag)
      if(text!=null)a.textContent=text
      if(cls)a.className=cls
      return a
    }
    const round=n=>String(n).padStart(2,'0')
    const ms=x=>Number.isFinite(x)?x.toFixed(1)+' ms':'—'
    const chooser=el('select')
    chooser.id='pairTrial'
    chooser.setAttribute('aria-label',label)
    for(const n of rounds){
      const failed=[...groups.get(n).values()].some(r=>!r.success)
      const pending=groups.get(n).size<modes.length
      const state=(failed?t(' · failure',' · 有失败'):'')+(pending?t(' · partial',' · 待补齐'):'')
      chooser.add(new Option(label+' '+round(n)+state,n,false,n===chosen))
    }
    const title=el('div',null,'pairHeading')
    title.append(el('h3',task+' · '+t('Follow one correction','跟踪一次改口')),chooser)
    const intro=el('p',burst?t(
      'Time starts at v3. The request returns to the original target, so the bars end at the first v3 control. Gaps cover the entire burst from v2.',
      '以收到 v3 为零点。请求改回原目标，各条时间线在 v3 第一次提交时结束。最长间隔按从 v2 起的完整窗口计算。'):t(
      'Time starts at v2. Every dot marks one real control step. The dots before the handover show how far the old plan kept running.',
      '以收到 v2 为零点。每个圆点代表一次实际控制提交，交接前的圆点显示旧计划还执行了多少步。'))
    const legend=el('div',null,'pairLegend')
    for(const [i,s] of stageNames.entries()){
      const item=el('span',s)
      item.prepend(el('i',null,'part'+i))
      legend.append(item)
    }
    const plot=el('div',null,'pairPlot')
    plot.setAttribute('aria-live','polite')
    const summary=el('p',null,'pairSummary')
    host.replaceChildren(title,intro,legend,plot,summary)
    const render=()=>{
      const group=groups.get(chosen)
      const rows=modes.map(m=>group.get(m))
      const limit=100*Math.ceil(Math.max(100,...rows.map(r=>r?.[field]||r?.handover_ms||0))/100)
      const percent=n=>(100*n/limit)+'%'
      const header=el('div',null,'pairRow pairScale')
      const ticks=el('div')
      for(let i=0;i<=4;i++)ticks.append(el('span',String(limit*i/4)))
      header.append(el('span',t('Mode','模式')),ticks,el('span',right),
        el('span',t('Max gap','最长间隔')))
      plot.replaceChildren(header)
      const failed=[]
      for(const [i,r] of rows.entries()){
        const item=el('div',null,'pairRow')
        const key=el('code',modes[i])
        if(r&&!r.success){
          key.className='pairFail'
          key.title=r?.errors||t('No completed run','未完成')
          const reason=r?.errors==='concurrent_request'
            ? t('v3 arrived outside the v2 visual forward','v3 没有落在 v2 的视觉前向期间')
            : r?.errors||t('incomplete run','未完成回合')
          failed.push(modes[i]+' ('+reason+')')
        }
        item.append(key)
        if(!r || !Number.isFinite(r.handover_ms)){
          item.append(el('span',r?t('Incomplete','未完成'):t('Pending','待测')),el('span','—'),el('span','—'))
          plot.append(item)
          continue
        }
        const span=el('div',null,'pairSpan')
        const points=[0,r.forward_start_ms,r.forward_end_ms,r.returned_ms,r.handover_ms]
        if(!burst&&r.turn_ms!=null)points.push(r.turn_ms)
        const desc=[]
        for(let j=1;j<points.length;j++){
          const delta=points[j]-points[j-1]
          const part=el('span',null,'part'+(j-1))
          part.style.left=percent(points[j-1])
          part.style.width=percent(delta)
          part.title=stageNames[j-1]+' · '+ms(delta)
          desc.push(part.title)
          span.append(part)
        }
        const old=r.controls.filter(a=>a[1]<r.commit_step).length
        key.append(el('small',t('Old steps ','旧动作 ')+old+t('',' 步')))
        for(const [at,n,v] of r.controls){
          const dot=el('i',null,n<r.commit_step?'before':'after')
          dot.style.left=percent(at)
          dot.title='#'+n+'  ·  v'+v+'  ·  '+ms(at)
          span.append(dot)
        }
        span.tabIndex=0
        span.setAttribute('role','img')
        span.setAttribute('aria-label',desc.join(', '))
        span.onfocus=span.onpointerenter=()=>detail.textContent=modes[i]+'　'+desc.join('　')
        item.append(span,el('strong',ms(r[field])),el('span',ms(r.window_gap_max_ms)))
        plot.append(item)
      }
      const detail=el('output',null,'pairDetail')
      const pair=rows.every(r=>r?.matched)
      const last=rows.every(r=>r?.last_matched)
      const valid=rows.findLast(r=>r?.handover_ms!=null)
      if(valid)plot.querySelectorAll('.pairSpan')[Array.from(rows).filter(r=>r?.handover_ms!=null).length-1].onfocus()
      plot.append(detail)
      const partial=group.size<modes.length
      const match=partial?t('Waiting for all four modes.','等待本组四种模式完成。'):pair?t('The four inputs match at v2.','四种模式在 v2 时的输入匹配。')
        :t('The four v2 inputs could not be matched.','四种模式在 v2 时的输入未全部匹配。')
      const v3=burst&&!partial?(last?t('v3 also matches.','v3 也匹配。')
        :t('v3 uses different snapshots because the arm has moved.','到 v3 时，机械臂的进度不同，画面已经有差异。')):''
      summary.textContent=[match,v3,failed.length?t('Failed checks in ','有未通过检查的模式 ')+failed.join(', '):''].filter(Boolean).join(zh?'':' ')
    }
    chooser.onchange=()=>{
      chosen=Number(chooser.value)
      history.replaceState(null,'','#trial/'+task+'/'+chosen)
      render()
    }
    render()
  }
})()
