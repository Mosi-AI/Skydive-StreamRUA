// Offline 4B reruns. The selector switches between measured rows only.
;(()=>{
  'use strict'
  let scene='D01',change='home'
  const node=(tag,text,cls)=>{
    const el=document.createElement(tag)
    if(text!=null)el.textContent=text
    if(cls)el.className=cls
    return el
  }
  window.renderAttribution=zh=>{
    const host=document.getElementById('probe')
    const test=window.INPUT_TEST
    const source=window.DECISIONS
    if(!host||!test||!source)return
    const t=(en,cn)=>zh?cn:en
    function choices(items,first,onpick,name){
      const panel=node('div',null,'picks')
      panel.setAttribute('role','group')
      panel.setAttribute('aria-label',name)
      const pick=key=>{
        for(const b of panel.children)b.setAttribute('aria-pressed',String(b.value===key))
        onpick(key)
      }
      for(const [key,label] of items){
        const b=node('button',label)
        b.type='button'
        b.value=key
        b.setAttribute('aria-pressed',String(first===key))
        b.onclick=()=>pick(key)
        panel.append(b)
      }
      return panel
    }
    const title=node('div',null,'titleline')
    const heading=node('h3',t('What happens when the inputs change?','换掉输入，模型会怎么改？'))
    heading.id='probeTitle'
    const data=node('a',t('Raw outputs ↗','原始输出 ↗'),'blueLink')
    data.href='data/probes/attribution.json'
    title.append(heading,data)
    const intro=node('p',t(
      'These are fresh CPU runs of Fast-RUA-4B in FP32. Switch between the recorded tests below. No motion was sent to the simulator.',
      '这里展示原版 Fast-RUA-4B 在 CPU 上用 FP32 重新推理的记录。点击可对比各组结果，这些测试没有向仿真器发送动作。'))
    const grid=node('div',null,'probeGrid')
    const vision=node('div'),motion=node('div')
    const crops=node('div',null,'probeCrops')
    const prompt=node('p',null,'probeInput')
    const programs=node('div',null,'probePrograms')
    const report=node('p',null,'probeChange')
    for(const x of [crops,report])x.setAttribute('aria-live','polite')
    const names=[['D01',t('Juice','橙汁')],['D03',t('Milk','牛奶')],['D05',t('Swap in hand','持物换单')]]
    const orders=[
      ['home',t('Juice home','橙汁原位')],['other',t('Milk','牛奶')],['basket',t('Basket','篮子')],['all',t('All three','全部')]
    ]
    const translate={D01:'Put the orange juice in the basket.',D03:'Put the milk in the basket.',
      D05:'Put the juice back and put the milk in the basket.'}
    const renderCrops=k=>{
      scene=k
      const rows=test.rows.filter(r=>r.stage==='vision'&&r.case===scene)
      const c=source.episodes[scene].commands[rows[0].version-1]
      const original=c.proposals.map(x=>x.body==='milk_1'?t('Milk','牛奶'):t('Juice','橙汁'))
      prompt.textContent='“'+(zh?c.instruction:translate[scene])+'”'
      crops.replaceChildren()
      for(const row of rows){
        const col=node('figure')
        const heading=row.reverse?t('Reversed','交换顺序'):t('Original order','原始顺序')
        const pair=node('div',null,'probePair')
        for(const [n,hash] of row.rgb_sha256.slice(1).entries()){
          const label=original[row.reverse?1-n:n]
          const cell=node('div')
          cell.dataset.chosen=String(+row.selected===n+1)
          const img=node('img')
          img.src=source.images[hash].path
          img.width=128
          img.height=192
          img.alt=label
          cell.append(img,node('span',(n+1)+' · '+label))
          pair.append(cell)
        }
        const token=node('figcaption')
        token.append(node('span',heading),node('b',t('Token ','输出 ')+row.raw))
        col.append(token,pair)
        crops.append(col)
      }
    }
    const renderMotion=k=>{
      change=k
      const find=v=>test.rows.find(r=>r.stage==='motion'&&r.variant===v)
      const before=find('recorded').text.trim().split('\n')
      const after=find(k).text.trim().split('\n')
      let edits=0
      programs.replaceChildren(node('b',t('Recorded inputs','原测量值')),node('b',t('Changed inputs','改动后')))
      for(let i=0;i<Math.max(before.length,after.length);i++){
        const diff=before[i]!==after[i]
        if(diff)edits++
        for(const line of [before[i],after[i]]){
          const code=node('code',line||'—')
          if(diff)code.className='probeDiff'
          programs.append(code)
        }
      }
      report.textContent=zh?'共 '+edits+' 行变化。开合指令和高度保持一致。'
        :edits+' changed lines. Gripper calls and heights stayed the same.'
    }
    const vTitle=t('Swap the image order','交换特写的顺序')
    const mTitle=t('Change the coordinates','改变提示里的坐标')
    vision.id='probeVision'
    motion.id='probeMotion'
    vision.append(node('h4',vTitle),choices(names,scene,renderCrops,vTitle),prompt,crops,
      node('p',t('The top digit follows the carton in all three pairs. The scene stays fixed. D05 also renumbers the held carton to keep the grip description consistent.',
        '三组的首选编号都随饮料盒变化。场景全图保持不变。D05 同步更新手中饮料盒的编号，以准确描述抓持状态。')))
    motion.append(node('h4',mTitle),choices(orders,change,renderMotion,mTitle),
      node('p',t('D05 · Same goal, different XY in millimetres.','D05 · 任务相同，改动 XY 坐标，单位为毫米。')),programs,report)
    renderCrops(scene)
    renderMotion(change)
    grid.append(vision,motion)
    host.replaceChildren(title,intro,grid)
  }
})()
