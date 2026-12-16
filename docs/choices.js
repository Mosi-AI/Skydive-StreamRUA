'use strict'
;(() => {
const $=id=>document.getElementById(id)
const url=new URL(location.href)
const zh=url.searchParams.get('lang')!=='en'
const tr=(cn,en)=>zh?cn:en
const query='?lang='+tr('zh','en')
const local=el=>{
  if(!zh)el.querySelectorAll('[data-en]').forEach(n=>n.textContent=n.dataset.en)
}
document.documentElement.lang=tr('zh-CN','en')
local(document)
$('home').href='./'+query
$('other').href='camera.html'+query+'#relay/peak'
$('timing').href='camera.html'+query+'#performance'
$('guide').href='guide.html'+query
$('lang').textContent=tr('English','中文')
$('lang').onclick=()=>{
  const next=new URL(location.href)
  next.searchParams.set('lang',tr('en','zh'))
  location.assign(next)
}
const add=(parent,tag,text,style)=>{
  const item=document.createElement(tag)
  if(text!=null)item.textContent=text
  if(style)item.className=style
  parent.append(item)
  return item
}
const marks=[tr('第一次点单','First order'),tr('改拿另一盒','Switch cartons'),tr('要求放回','Put it back'),tr('又改主意','Change again'),tr('指令补全','Resolve'),tr('看图选择','Vision'),tr('动作接手','Handover'),tr('最终结果','Result')]
const pairs=[['juicefirst','milkfirst'],['juiceagain','milkagain']]
const elements=marks.map((label,n)=>{
  const b=add($('moments'),'button',label)
  b.onclick=()=>choose(set,n)
  return b
})
$('original').onclick=()=>choose(0,current)
$('shuffled').onclick=()=>choose(1,current)
const cache=new Map()
let set=-1,current=6,panels=[],generation=0
const file=key=>'data/camera/'+key+'/'
const readTrace=async id=>{
  const res=await fetch(file(id)+'trace.json')
  if(!res.ok)throw new Error(res.status+' '+id)
  const d=await res.json()
  if(d.code!==id||d.config.strategy!=='resolved'||d.config.replicas.length!==4)throw new Error('Trace '+id)
  return d
}
// A second click while the first two traces load updates the chosen moment.
// Reuse the pending requests and let only the newest selection draw the pair.
const load=id=>{
  if(!cache.has(id))cache.set(id,readTrace(id).catch(e=>{
    cache.delete(id)
    throw e
  }))
  return cache.get(id)
}
function panel(d){
  const id=d.code,juice=d.summary.expected==='juice'
  const el=$('side').content.firstElementChild.cloneNode(true)
  el.dataset.case=id
  local(el)
  const get=sel=>el.querySelector(sel)
  const film=get('video')
  const turns=d.events.filter(e=>e.event==='request')
  const plans=d.events.filter(e=>e.event==='dispatch'&&e.task==='plan').map(e=>{
    const all=d.events.filter(r=>r.event==='reply'&&r.seq===e.seq)
    const at=k=>all.find(r=>r.kind===k)
    return {...e,resolve:at('resolve'),vision:at('vision'),motion:at('motion'),calls:all.filter(r=>r.kind==='call')}
  })
  const final=plans[3]
  const first=d.summary.first_steps
  const indices=[first[0],first[1],turns[2].step+1,turns[3].step+1,
    final.resolve.step+1,final.vision.step+1,first[2],d.steps.at(-1).step].map(n=>d.steps.findIndex(r=>r.step===n))
  const drink=juice?tr('橙汁','orange juice'):tr('牛奶','milk')
  const other=juice?tr('牛奶','milk'):tr('橙汁','orange juice')
  get('.opening').textContent=juice?tr('先点橙汁','Orange juice first'):tr('先点牛奶','Milk first')
  get('.raw').href=file(id)+'trace.json'
  get('.movie').href='media/'+d.video
  const lines=turns.map((r,n)=>{
    const line=add(get('.transcript'),'div')
    add(line,'small','v'+r.version)
    add(line,'span',r.text)
    return line
  })
  let last=-1,inspected=0,pending
  const showProof=q=>{
    if(q.seq===inspected)return
    inspected=q.seq
    const holder=get('.prompts')
    holder.replaceChildren()
    const picture=get('.proof>img')
    picture.hidden=!q.vision
    if(q.vision)picture.src=file(id)+q.seq+'.webp'
    else picture.removeAttribute('src')
    get('.proofnote').textContent='GPU '+d.config.replicas[q.worker].cuda_index+'   /   v'+q.version+'   ·   '+
      (q.vision?tr('第 '+q.step+' 步相机图。以下显示该次请求全部返回。','Camera at step '+q.step+'. All replies to this request appear below.'):
       tr('旧请求在文字补全后截断，未送图。','The obsolete request stopped after text resolution, before vision.'))
    const labels={resolve:tr('补全对话','Resolve the dialogue'),vision:tr('看图选区域','Select image regions'),motion:tr('生成机械臂动作','Write motions')}
    for(const kind of Object.keys(labels)){
      const r=q[kind]
      if(!r)continue
      add(holder,'b',labels[kind])
      add(holder,'pre',r.prompt)
      add(holder,'code',r.text)
      const more=add(holder,'details')
      add(more,'summary',tr('输入与输出词元','Input and output tokens'))
      add(more,'pre',JSON.stringify(r.input_ids)+'\n\n'+JSON.stringify(r.ids))
    }
  }
  const draw=i=>{
    if(i===last||i<0)return
    last=i
    const row=d.steps[i]
    const now=i?row.begin_ns:turns[0].received_ns
    const version=turns.filter(t=>t.received_ns<=now).length
    const q=plans[version-1]
    get('.step').textContent=tr('第 '+row.step+' 步','Step '+row.step)
    get('.owner').textContent=row.control?tr('机械臂正在执行 v','Arm following v')+row.version:tr('等待首个动作','Awaiting first move')
    get('.move').textContent=row.control?.line||'—'
    lines.forEach((line,k)=>{
      line.hidden=k>=version
      line.classList.toggle('on',k===version-1)
    })
    const text=get('.resolved'),choice=get('.choice')
    text.replaceChildren()
    choice.replaceChildren()
    const received=r=>r&&r.ts<=now
    const resolved=q.resolve?(received(q.resolve)?q.resolve.text:tr('正在读取对话…','Reading dialogue…')):q.messages.at(-1)
    add(text,'small',version===1?tr('首条指令','Request'):tr('模型补全','Resolved'))
    add(text,'b',resolved)
    add(choice,'small',tr('看图结果','Vision'))
    if(received(q.vision)){
      const [item,dest]=q.vision.text.trim().split(/ +/)
      const name=version===2?other:drink
      add(choice,'code',q.vision.text)
      add(choice,'b',tr(item+' '+name+' → '+dest+' 篮子',item+' '+name+' → '+dest+' basket'))
    }else{
      add(choice,'span',tr('尚未返回','Awaiting reply'))
    }
    const end=i===d.steps.length-1
    let detail=''
    if(end){
      const back=d.summary.objects[juice?'milk_1':'orange_juice_1'].displacement_mm
      detail=tr(drink+'已松爪并落在篮内。'+other+'距原位 '+back+' mm。','The '+drink+' is in the basket and released. The '+other+' is '+back+' mm from its original position.')
    }else if(version===4&&row.version===4){
      const dt=Math.round((d.steps[indices[6]].begin_ns-turns[3].received_ns)/1e6)
      detail=tr('改口 '+dt+' ms 后接手，先放回'+other+'，再送'+drink+'。','Control switched after '+dt+' ms. Return the '+other+', then deliver the '+drink+'.')
    }else if(version===4){
      detail=tr('v3 已过期，v4 还没接手。夹爪里是'+other+'。','v3 is obsolete. The gripper still holds the '+other+' while v4 is pending.')
    }else if(version===3){
      detail=tr('正在理解“手里的”。新动作未就绪，继续执行 v2。','Resolving “the one in your hand”. The arm continues with v2.')
    }else{
      detail=tr('两边的前两条消息不同，后两条完全相同。','Only the first two messages differ between the two runs.')
    }
    get('.note').textContent=detail
    showProof(q)
  }
  const seek=n=>{
    const i=indices[n]
    film.pause()
    pending=i
    draw(i)
    if(film.readyState>=1)film.currentTime=d.times[i]/1000
  }
  film.onloadedmetadata=()=>{if(pending!=null)film.currentTime=d.times[pending]/1000}
  const sync=()=>{
    if(film.seeking||pending!=null)return
    const idx=d.times.findLastIndex(t=>t<=film.currentTime*1000+.01)
    draw(idx)
  }
  film.onseeked=()=>{pending=null;sync()}
  film.ontimeupdate=sync
  film.onended=()=>draw(d.steps.length-1)
  film.onplay=()=>{pending=null;for(const b of elements)b.setAttribute('aria-pressed','false')}
  film.onerror=()=>{if(el.isConnected)failure(new Error(d.video))}
  film.src='media/'+d.video
  return {el,seek,close:()=>film.pause()}
}
function failure(e){
  $('notice').hidden=false
  $('notice').textContent=tr('无法读取录像，请从本机预览页打开。','Use the local preview server to open these recordings.')+' '+e.message
}
async function choose(group,mark){
  const serial=++generation
  current=mark
  const replace=panels[0]?.el.dataset.case!==pairs[group][0]
  set=group
  $('notice').hidden=true
  elements.forEach((b,n)=>b.setAttribute('aria-pressed',String(n===mark)))
  ;['original','shuffled'].forEach((id,i)=>$(id).setAttribute('aria-pressed',String(i===set)))
  history.replaceState(null,'','#'+(set?'shuffled':'original')+'/'+(mark+1))
  try{
    if(replace){
      panels.forEach(p=>p.close())
      $('pair').hidden=true
      $('pair').setAttribute('aria-busy','true')
      $('loading').hidden=false
      const both=await Promise.all(pairs[group].map(load))
      if(serial!==generation)return
      panels=both.map(panel)
      $('pair').replaceChildren(...panels.map(p=>p.el))
    }
    panels.forEach(p=>p.seek(mark))
    $('pair').hidden=false
  }catch(e){
    if(serial===generation)failure(e)
  }finally{
    if(serial===generation){
      $('pair').setAttribute('aria-busy','false')
      $('loading').hidden=true
    }
  }
}
$('findings').textContent=tr(
  '四轮都把最开始点的那盒送进篮子。打乱字母后，橙汁和篮子从 G、A 变为 C、G，牛奶仍为 D。模型的最终读图回答随之从 G A、D A 变为 C G、D G。',
  'All four runs delivered the first order. After reshuffling, juice changed from G to C, the basket from A to G, and milk stayed at D. The final visual answers changed from G A and D A to C G and D G.')
const open=()=>{
  const [key,n]=location.hash.slice(1).split('/')
  choose(key==='shuffled'?1:0,/^[1-8]$/.test(n)?Number(n)-1:6)
}
open()
addEventListener('hashchange',open)
})()
