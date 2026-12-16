// Separate from the wall-clock demonstrations. One MuJoCo state per video frame.
;(()=>{
  'use strict'
  const byId=id=>document.getElementById(id)
  let seed=1,reverse=false,connected=false,active,video,paint,whenReady
  const button=(text,onClick,selected)=>{
    const el=document.createElement('button')
    el.type='button'
    el.textContent=text
    el.onclick=onClick
    if(selected!==undefined)el.setAttribute('aria-pressed',String(selected))
    return el
  }
  window.renderLayouts=(zh,watchClock)=>{
    const data=window.LAYOUTS
    if(!data||!byId('layouts'))return
    const t=(en,cn)=>zh?cn:en
    const seeds=byId('layoutSeeds'),lines=byId('layoutLines')
    const pair=byId('layoutPair')
    const models=[['4B',data],['9B',window.LAYOUTS9],['35B',window.LAYOUTS35]]
    byId('layoutTotal').textContent=t('Successful placements','抓放成功')+'   '+models.map(([model,study])=>
      model+'  '+study.trials.filter(r=>r.passed).length+' / '+study.trials.length).join('   ·   ')
    video=byId('layoutVideo')
    if(!connected){
      connected=true
      video.onplay=()=>{
        for(const other of document.querySelectorAll('video'))if(other!==video)other.pause()
      }
      document.addEventListener('play',e=>{
        if(e.target!==video&&e.target.tagName==='VIDEO')video.pause()
      },true)
      paint=ms=>{
        if(!active)return
        const step=Math.max(0,Math.min(active.frames-1, Math.floor(ms*active.hz/1000+.0001)))
        byId('layoutStep').textContent='#'+step+' / '+(active.frames-1)
        const current=active.starts.filter(start=>start<=step).length-1
        for(const [index,btn] of [...lines.querySelectorAll('button')].entries())
          btn.setAttribute('aria-current',String(index===current))
      }
      watchClock(video,paint)
    }
    const remember=(line=0)=>{
      const target='#layout/'+seed+'/'+(reverse?'reversed':'normal')+(line?'/'+line:'')
      if(location.hash!==target)history.replaceState(null,'',target)
    }
    const seek=(clip,index)=>{
      video.pause()
      const go=()=>{if(clip===active)video.currentTime=(clip.starts[index]+.4)/clip.hz}
      if(whenReady)video.removeEventListener('loadedmetadata',whenReady)
      if(video.readyState>=1)go()
      else video.addEventListener('loadedmetadata',whenReady=go,{once:true})
    }
    const change=(key,rev)=>{show(key,rev);remember()}
    const show=(key,rev,line=0)=>{
      if(whenReady)video.removeEventListener('loadedmetadata',whenReady)
      seed=key;reverse=rev
      const rows=data.trials.filter(r=>r.seed===key)
      const row=rows.find(r=>r.reverse===rev)
      const prediction=row.prediction
      const inputs=byId('layoutInputs')
      const {cartons,basket}=row.query.measurements
      const xy=values=>values.slice(0,2).join(', ')
      inputs.replaceChildren(...row.rgb_sha256.map((digest,i)=>{
        const label=i?t('Crop ','特写 ')+i:t('Full frame','全图')
        const a=document.createElement('a'),img=document.createElement('img')
        a.href='data/layout-inputs/'+digest+'.png'
        a.target='_blank';a.rel='noopener'
        img.src=a.href;img.loading='lazy';img.alt=''
        img.width=i?128:640;img.height=i?192:480
        const coord=document.createElement('code')
        coord.textContent=xy(i?cartons[i-1].center:basket)
        const subject=i?label:t('Basket','篮子')
        img.alt=label
        a.append(img,subject,coord)
        if(String(i)===prediction.selected){
          a.className='layoutChosen'
          a.setAttribute('aria-label',t('Chosen ','已选')+subject+' · '+coord.textContent+' mm')
        }
        return a
      }))
      const choice=id=>({
        '0':t('Clarify','请确认'),
        '1':t('Crop 1','特写 1'),
        '2':t('Crop 2','特写 2'),
        '4':t('Pause','暂停'),
        '6':t('List drinks','列出饮料')
      })[id]
      byId('layoutScores').replaceChildren(...models.map(([model,study])=>{
        const trial=study.trials.find(r=>r.seed===key&&r.reverse===rev)
        const {selected,logits,margin}=trial.prediction
        const second=Object.keys(logits).sort((a,b)=>logits[b]-logits[a])[1]
        const tr=document.createElement('tr')
        for(const value of [model,choice(selected),choice(second),margin.toFixed(2)]){
          const cell=document.createElement(tr.cells.length?'td':'th')
          if(!tr.cells.length)cell.scope='row'
          cell.textContent=value
          tr.append(cell)
        }
        return tr
      }))
      byId('layoutTimes').replaceChildren(...models.map(([model,study])=>{
        const index=study.trials.findIndex(r=>r.seed===key&&r.reverse===rev)
        const elapsed=study.cpu_times.rows[index]
        const seconds=ns=>(ns/1e9).toFixed(2)+t(' s',' 秒')
        const tr=document.createElement('tr')
        const type=study.dtype==='torch.float32'?'FP32':'BF16'
        const count=study.trials[index].prediction.generated_ids.length
        for(const value of [model,type,seconds(elapsed.visual_ns),seconds(elapsed.generation_ns),count]){
          const cell=document.createElement(tr.cells.length?'td':'th')
          if(!tr.cells.length)cell.scope='row'
          cell.textContent=value
          tr.append(cell)
        }
        return tr
      }))
      const clip=data.media[row.trajectory_sha256]
      const same=rows[0].trajectory_sha256===rows[1].trajectory_sha256
      video.setAttribute('aria-label',t('Simulation, seed ','仿真录像，种子 ')+key)
      if(active!==clip){
        video.pause()
        active=clip
        video.src='media/'+clip.file
      }
      for(const b of seeds.children)b.setAttribute('aria-pressed',String(Number(b.value)===key))
      pair.replaceChildren(...rows.map(r=>{
        const order=r.reverse?t('Reversed','交换顺序'):t('Original','原始顺序')
        return button(order+' → '+r.prediction.selected,()=>change(key,r.reverse),r.reverse===rev)
      }))
      const labels={
        approach:t('Approach','接近'),descend:t('Descend','下降'),grip:t('Close','闭爪'),
        lift:t('Lift','提起'),carry:t('Carry','搬运'),lower:t('Lower','放下'),
        release:t('Open','松爪'),retreat:t('Retreat','撤回'),end:t('End','结束')
      }
      lines.replaceChildren()
      for(const [i,line] of (prediction.text||'').trim().split('\n').entries()){
        const start=clip.starts[i]
        const el=start==null?document.createElement('div'):button('',()=>{
          seek(clip,i)
          remember(i+1)
        })
        if(start==null)el.className='layoutEnd'
        const idx=document.createElement('span'),code=document.createElement('code')
        idx.textContent=String(i+1).padStart(2,'0')
        code.textContent=line
        const caption=labels[clip.phases[i]||(line==='E'?'end':'')]||'—'
        el.append(idx,code,caption)
        if(start!=null)el.title=t('Step ','第 ')+start+t('',' 步')
        lines.append(el)
      }
      const facts=[t('Lift ','抬升 ')+row.lift_mm.toFixed(1)+' mm',
        row.stable?t('stable in basket','稳定入篮'):t('placement unconfirmed','未确认入篮'),
        row.other_untouched?t('juice untouched','未碰橙汁'):t('juice disturbed','橙汁受到干扰')]
      const result=same?t('Both runs have identical controls and states.','两次的控制量和物理状态逐步一致。')
        :t('The two trajectories differ.','两次的运动轨迹不同。')
      byId('layoutResult').textContent=facts.join(' · ')+t('. ','。')+result
      paint(video.currentTime*1000)
      if(line&&line<=clip.starts.length)seek(clip,line-1)
    }
    seeds.replaceChildren()
    for(const k of new Set(data.trials.map(r=>r.seed))){
      const b=button(t('Seed ','种子 ')+k,()=>change(k,reverse),k===seed)
      b.value=k
      seeds.append(b)
    }
    window.openLayout=show
    show(seed,reverse)
  }
})()
