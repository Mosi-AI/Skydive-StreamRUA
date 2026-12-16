'use strict'
// Distinguish the dispatch time from the first model computation and control.
// Each selectable bar is one run. Never add quantiles from different runs.
window.cameraScaling = async function({$,tr,root,get,add}) {
  const [single,four,pilot,route]=await Promise.all(['1','4','probe','route'].map(name=>get(root+'scaling-'+name+'.json')))
  const runs=[single,four]
  const labels={image:tr('先备图','Image first'),overlap:tr('同步读指令','Overlap text')}
  const cards=data=>data.workers.length+tr(' 卡',' GPU'+(data.workers.length===1?'':'s'))
  const ms=n=>n==null?'—':Math.round(n/1e6)+' ms'
  const rounded=n=>n==null?'—':n<1?'<1 ms':Math.round(n)+' ms'
  const fin=row=>row.edits.find(e=>e.version===4)
  const fixed=runs.flatMap(d=>d.rows)
  const max=Math.max(...fixed.map(r=>fin(r)?.start||0))/1e6
  const table=$('scaleTable')
  const fields=[tr('模式','Method'),tr('分发','Dispatch'),tr('接手中位数','Median switch'),tr('最慢','Slowest'),tr('通过','Passed')]
  for(const title of fields)add(table,'small',title)
  for(const key of ['image','overlap']){
    for(const d of runs){
      const r=d.summary[key]
      const title=add(table,'span')
      add(title,'b',cards(d))
      add(title,'small',labels[key])
      add(table,'span',rounded(r.last_dispatch_ms.p50))
      const meter=add(table,'div','','meter')
      const bar=add(meter,'i')
      bar.style.width=(100*r.last_ms.p50/max)+'%'
      if(d===single)bar.classList.add('one')
      add(meter,'b',rounded(r.last_ms.p50))
      add(table,'span',rounded(r.last_ms.maximum))
      add(table,'b',r.passed+' / '+r.attempts)
    }
  }
  const p=pilot.rows
  const missed=p.filter(r=>r.missing.includes(405)).length
  const placed=p.filter(r=>r.last_ten).length
  const counts=runs.map(d=>d.rows.filter(r=>r.edits.find(e=>e.version===3)?.seq!=null).length)
  const lag=runs.map(d=>d.summary.overlap.last_dispatch_ms.p50.toFixed(2)+' ms')
  const diff=Math.round(single.summary.overlap.last_ms.p50-four.summary.overlap.last_ms.p50)
  $('scaleConclusion').textContent=tr(
    '单卡的 12 轮里，第三条消息都在排队时被第四条覆盖。四卡的 '+counts[1]+' 轮都把两条消息分给了不同副本。两边都没有执行第三条。边备图边读指令时，第四条的分发中位数分别为 '+lag[0]+' 和 '+lag[1]+'，四卡接手中位数快了 '+diff+' 毫秒。',
    'The third request reached a worker in '+counts[0]+' of 12 single-GPU runs and '+counts[1]+' of 12 four-GPU runs. It never controlled the arm. When text processing overlapped rendering, median dispatch for the final edit took '+lag[0]+' and '+lag[1]+'. Median handover was '+diff+' ms faster with four cards.')
  $('pilotSummary').textContent=tr(
    '预试另计。单卡每隔 42 步定期复核，还要求在第 405 步复核。共 '+p.length+' 轮，'+placed+' 轮最终放对，'+missed+' 轮错过指定复核，协议判为失败。正式对照统一使用 8 个固定的复核时刻。',
    'Separate pilot. A single worker checked every 42 steps plus a required check at 405. Across '+p.length+' attempts, '+placed+' reached the placement and '+missed+' missed the required check. Those count as failures. Both matched groups use the same eight fixed checks.')
  const picker=$('trialPair')
  const toggles=$('trialPhase')
  for(let i=1;i<=6;i++)add(picker,'option',tr('第 '+i+' 组','Block '+i)).value=String(i)
  for(const k of ['overlap','image'])add(toggles,'option',labels[k]).value=k
  const rows=$('scaleSteps')
  const phases=[tr('等待分发','To dispatch'),tr('准备输入','Input'),tr('生成首行','To first line'),tr('校验与控制','To control')]
  for(let j=0;j<phases.length;j++)add($('scaleKey'),'span',phases[j],'sg'+j)
  const render=()=>{
    rows.replaceChildren()
    for(const d of runs){
      const item=d.rows.find(r=>r.block===Number(picker.value)&&r.variant===toggles.value)
      const e=fin(item)
      const group=add(rows,'div','','striprow')
      add(group,'b',cards(d))
      const paint=add(group,'div','','stripTrack')
      add(group,'b',ms(e?.start))
      if(!e?.start){
        add(paint,'span',tr('未交接','No switch'))
        continue
      }
      const stamps=[0,e.dispatch,e.text_start,e.line,e.start]
      const values=phases.map((name,j)=>{
        const val=stamps[j+1]-stamps[j]
        const block=add(paint,'i','','sg'+j)
        block.style.width=(100*val/(max*1e6))+'%'
        return name+' '+(val/1e6).toFixed(1)+' ms'
      })
      add(group,'small',values.join('   ·   '))
    }
  }
  picker.onchange=toggles.onchange=render
  render()
  const detail=[]
  for(const d of runs){
    for(const key of ['image','overlap']){
      const s=d.summary[key]
      const body=d.rows.filter(r=>r.variant===key).map(r=>{
        const b=fin(r)
        return '#'+r.block+'    '+[r.edits[0]?.start,b?.dispatch,b?.line,b?.start].map(n=>n==null?'—':(n/1e6).toFixed(1)).join('  /  ')+(r.score.passed?'':' ×')
      })
      detail.push(cards(d)+'   '+labels[key]+'\n'+body.join('\n')+'\n'+tr('控制步间隔 p95 / 最大','Control interval p95 / max')+'  '+s.intervals_ms.p95+' / '+s.intervals_ms.maximum+' ms     >100 ms   '+s.over_100ms+'\n')
    }
  }
  $('scaleRows').textContent=detail.join('\n')
  const routeLabels={planned:tr('先写计划','Plan first'),resolved:tr('直接写动作','Direct motion')}
  const tableRoute=$('routeRows')
  const raw=[]
  const cap=Math.max(...route.rows.map(r=>fin(r).start/1e6))
  for(const variant of ['planned','resolved']){
    const m=route.summary[variant],times=m.last_ms
    const line=add(tableRoute,'div','','routeLine')
    add(line,'b',routeLabels[variant])
    const track=add(line,'div','','routeTrack')
    const fill=add(track,'span',rounded(times.p50))
    fill.style.width=(times.p50/cap*100)+'%'
    add(line,'small',m.passed+' / 6   ·   '+tr('最慢 ','Max ')+rounded(times.maximum))
    raw.push(routeLabels[variant]+'   ·   '+tr('末次接手','Final switch')+' (ms)\n'+
      route.rows.filter(r=>r.variant===variant).map(r=>(fin(r).start/1e6).toFixed(3)).join('   ')+
      '\n'+tr('控制步间隔 p95 / 最大','Step interval p95 / max')+'  '+m.intervals_ms.p95+' / '+m.intervals_ms.maximum+' ms     >100 ms   '+m.over_100ms)
  }
  $('routeRaw').textContent=raw.join('\n\n')
  const reuse=await get(root+'history.json')
  const {summary:h}=reuse
  $('prefillCount').textContent=tr(
    '四轮对话中，'+(h.fresh+h.hits)+' 次文字补全有 '+h.hits+' 次复用相同输入，共 '+h.dialogue_tokens+' 个词元。'+h.new_images_read+' 次随后读了新图，另外 '+(h.hits-h.new_images_read)+' 次在改口后截断。',
    'In four runs, '+h.hits+' of '+(h.hits+h.fresh)+' calls reused the full dialogue prefill ('+h.dialogue_tokens+' input tokens). '+h.new_images_read+' continued with fresh images. Newer edits cut the other '+(h.hits-h.new_images_read)+'.')
  for(const [k,name] of [['first_ms',tr('文字首词元','First text token')],['total_ms',tr('完整文字输出','Complete text')]]){
    const cell=add($('historyTimes'),'div')
    add(cell,'b',name)
    add(cell,'small',tr('固定前缀  /  相同对话','Fixed prefix  /  Exact dialogue'))
    add(cell,'strong',h.stream[k].toFixed(1)+'  →  '+h.history[k].toFixed(1)+' ms')
  }
  const details=reuse.rows.map(row=>{
    const entries=row.calls.map(c=>['#'+c.step,'v'+c.version,'GPU '+row.workers[c.worker].cuda_index,c.repeat+' / '+c.tokens,
      (c.first_ns/1e6).toFixed(2)+' ms',c.vision||'–'].join('    '))
    return row.case+'\n'+entries.join('\n')
  })
  $('historyRaw').textContent=tr('步数    版本    副本    完整对话复用 / 输入词元    首词元    读图结果','Step    Version    Replica    Dialogue reuse / input tokens    First token    Visual answer')+'\n\n'+details.join('\n\n')
  const delta=Math.round(route.summary.planned.last_ms.p50-route.summary.resolved.last_ms.p50)
  $('routeNote').textContent=tr('两条路径各通过 6 轮。固定这四句话时，直接写动作让最后一次接手的中位数缩短了 '+delta+' 毫秒。影片保留单独的规划步骤，方便逐步检查。','Both paths passed six runs. For this dialogue, skipping the planning call reduced median time to the final handover by '+delta+' ms. The replay shows the separate plan so you can inspect it.')
}
