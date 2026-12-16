'use strict'
;(() => {
const $=id=>document.getElementById(id)
const url=new URL(location.href)
const zh=url.searchParams.get('lang')!=='en'
const tr=(cn,en)=>zh?cn:en
const lang=tr('zh','en')
document.documentElement.lang=tr('zh-CN','en')
if(!zh)document.querySelectorAll('[data-en]').forEach(el=>el.textContent=el.dataset.en)
$('home').href='./?lang='+lang
$('compareOrders').href='choices.html?lang='+lang+'#original/7'
$('other').href='four.html?lang='+lang
$('stepThrough').href='handover.html?lang='+lang
$('decisionView').href='handover.html?lang='+lang+'&pause=1#410'
$('multiShort').href=tr('media/camera-focus.mp4','media/camera-focus-en.mp4')
$('multiLong').href=tr('media/camera-fleet.mp4','media/camera-fleet-en.mp4')
$('shortFilm').href=tr('media/camera-live.mp4','media/camera-live-en.mp4')
$('orderFilm').href=tr('media/camera-dialogue.mp4','media/camera-dialogue-en.mp4')
$('manual').href='guide.html?lang='+lang
$('lang').textContent=tr('English','中文')
$('lang').onclick=()=>{const u=new URL(location.href);u.searchParams.set('lang',tr('en','zh'));location.assign(u)}
const add=(el,tag,text,style)=>{
  const c=document.createElement(tag)
  if(text!==undefined)c.textContent=text
  if(style)c.className=style
  el.append(c)
  return c
}
const get=async path=>{
  const response=await fetch(path)
  if(!response.ok)throw new Error(path+' '+response.status)
  return response.json()
}
const showError=e=>{
  $('notice').hidden=false
  $('notice').textContent=tr('无法读取实测记录，请从本地预览服务打开页面。','Open the page with the local preview server to load the recording.')+' '+e.message
}
const film=$('film')
const root='data/camera/'
let record,steps,times,requests,commits,cues,dir,models
let laneDraw,flowDraw,overlap
let active=-1,lastCue=-1,selected=null
let sequence=0,stopped=-1,drawn='',loading=false
const multiCases=['relay','parallel','burst']
const cases={
  relay:tr('四轮并行 · 4 × 9B','Four turns · 4 × 9B'),
  parallel:tr('分工协作 · 9B + 4B','Split roles · 9B + 4B'),
  burst:tr('连续改口 · 4 × 9B','Rapid edits · 4 × 9B'),
  online:tr('分步规划 · 9B','Planned · 9B'),fast:tr('直接决策 · 9B','Direct · 9B'),
  rapid:tr('生成中改口 · 9B','Interrupt decode · 9B'),rush:tr('排队中改口 · 9B','Edit in queue · 9B'),
  order:tr('四轮对话 · 9B','Four turns · 9B'),single:tr('接近中改口 · 4B','Approach · 4B'),
  swap:tr('持物换盒 · 9B + 4B','Swap · 9B + 4B'),return:tr('放回原位 · 9B + 4B','Return · 9B + 4B'),
  repeat:tr('两次改口 · 9B + 4B','Two edits · 9B + 4B'),change:tr('途中改口 · 4B','Change · 4B')
}
const failures=['ambiguous','conflict','bound','lost']
const splitGoal=q=>(q?.vision?.text||'').trim().split(/\s+/)
const stage=q=>q.task==='check'?tr('视觉复核','Visual check'):q.version===1?tr('初始指令','Initial order'):tr('改口','Correction')+' '+(q.version-1)
const voice=w=>models[w]?.model?.replace('Fast-RUA-','').replace('-SFT','')||''
// Human annotations for this viewer only. Each run uses its own letter permutation.
function caption(key){
  const names=record.config.shuffle===34?['G','D','A']:record.config.shuffle===36?['C','F','G']:[]
  const word=[tr('橙汁','juice'),tr('牛奶','milk'),tr('篮子','basket')][names.indexOf(key)]
  return word?key+' · '+word:key
}
function transfers(text){
  return text.trim().split(', ').map(command=>{
    const [op,a,b]=command.split(' ')
    if(op==='BACK')return tr('将 '+caption(a)+' 放回原处','Return '+caption(a))
    return tr('把 '+caption(a)+' 放入 '+caption(b),'Put '+caption(a)+' into '+caption(b))
  }).join(tr('，再',' then '))
}
const label=k=>tr('第 '+k+' 步','Step '+k)
const requestFor=q=>q.task==='check'?requests.find(x=>x.task==='plan'&&x.version===q.version):q
const nearest=(values,n)=>{let j=0;for(let i=1;i<values.length&&values[i]<=n;i++)j=i;return j}
const at=s=>Math.max(0,Math.min(steps.length-1,s-steps[0].step))
function showImageDetail(host,img,n){
  const pic=add(host,'img')
  pic.src=img
  pic.style.objectFit='none'
  pic.alt=tr('模型看到的局部图','Model patch')
  const show=()=>{
    if(pic.dataset.ready)return
    const canvas=document.createElement('canvas')
    canvas.width=canvas.height=118
    canvas.getContext('2d').drawImage(pic,40+160*(n%4),485+128*Math.floor(n/4),118,118,0,0,118,118)
    pic.dataset.ready='1'
    pic.style.objectFit='cover'
    pic.src=canvas.toDataURL()
  }
  pic.onload=show
  if(pic.complete&&pic.naturalWidth)show()
}
function messageBlock(root,title,data,category){
  const row=add(root,'div')
  add(row,'b',title)
  add(row,'p',category)
  add(row,'code',data.text)
  const open=add(row,'details')
  add(open,'summary',tr('查看完整提示词与输出词元','Full prompt and output tokens'))
  add(open,'pre',data.prompt)
  add(open,'p',data.tokens_in+tr(' 个输入词元，输出词元编号如下',' input tokens. Output IDs follow.'))
  add(open,'pre',JSON.stringify(data.ids))
}
function raw(seq){
  const q=requests.find(t=>t.seq===seq)
  $('actual').hidden=!q
  $('photoNote').hidden=!q
  if(!q){
    selected=null
    $('calls').selectedIndex=-1
    $('excerpts').textContent=tr('这条指令尚在队列里就被下一条覆盖，因此没有单独的模型请求。对话文字保留在第 3 版请求里。','This queued edit was superseded before dispatch. Its text is preserved in the third request.')
    return
  }
  selected=q
  $('calls').value=String(q.seq)
  $('actual').src=dir+seq+'.webp'
  const host=$('excerpts')
  host.replaceChildren()
  const req=add(host,'div')
  add(req,'b',label(q.step)+' · '+stage(q))
  add(req,'p',tr('下方是这次请求的完整记录，包含此后才返回的结果。','Complete request history, including replies that arrived later.'))
  for(const [i,s] of q.messages.entries())add(req,'p',(i+1)+'　'+s)
  if(q.worker_step>q.step)add(req,'p',tr('第 '+q.step+' 步取图。模型在第 '+q.worker_step+' 步处理完上一请求，随后读取这张图。','Image from step '+q.step+'. The worker became available at step '+q.worker_step+'.'))
  add(req,'p',(q.hand?tr('夹爪上次在 '+q.hand+' 闭合，开度表明有负载。','Last close at '+q.hand+'. The measured gap suggests a load.'):tr('夹爪当前为空。','The gripper is empty.')))
  for(const k of ['resolve','vision','plan','motion']){
    const data=q[k]
    if(!data)continue
    const names={
      resolve:[tr('还原完整指令','Resolve the request'),tr('模型结合对话历史补全用户的新要求。','The model rewrites the correction using the dialogue.')],
      vision:[tr('读图选择','Read the image'),tr('两个字母依次代表物品和目的地。全景和所有特写合成一张图。','Two letters identify the item and destination. The full scene and all patches form one image.')],
      plan:[tr('决定搬运顺序','Plan the transfers'),tr('BACK 表示放回原处，SEND 表示把前一个字母对应的物品送到后一个位置。','BACK means return to the pickup spot. SEND means deliver the first item to the second location.')],
      motion:[tr('生成动作','Write actions'),tr('模型看文字计划和夹持记录，依据工具说明与固定示例写出每一步。没有输入 XY。','The model uses a text plan, gripper memory, tool instructions and examples. No XY list is supplied.')]}
    messageBlock(host,(overlap?'GPU '+overlap.cards[data.worker]+'  ·  ':'')+voice(data.worker)+'  ·  '+names[k][0],data,names[k][1])
  }
  if(q.vision?.late&&q.task==='plan')add(host,'p',tr('读图回答返回时有更新的指令。这个回答被丢弃，没有生成动作。','This visual reply was superseded and discarded before it could generate a move.'))
  if(q.motion?.cut)add(host,'p',tr('这段输出在完整的第一行后截断。它已过时，没有控制机械臂。','The obsolete output was cut after one complete line and never controlled the arm.'))
  if(!q.vision)add(host,'p',tr('本回合在读图结果返回前结束，没有收到新的动作。','Execution terminated before the visual reply arrived. No new action was available.'))
  if(q.task==='check'){
    const prev=requestFor(q)
    if(q.vision?.late||q.resolve?.late){
      add(host,'p',tr('这次复核在改口后才返回，版本已过时，结果被丢弃。','The check arrived after a newer instruction and was discarded.'))
      return
    }
    const same=splitGoal(q).join(' ')===splitGoal(prev).join(' ')
    add(host,'p',tr('复核结果与动作请求','Result compared with the active request')+'  '+splitGoal(prev).join(' ')+'  '+(same?tr('一致。','matches.'):tr('不同。','differs.'))+tr('本次复核没有生成动作。',' No motion was generated by this check.'))
  }
}
function decision(q,point){
  const plan=requestFor(q)
  const wall=record.config.clock==='wall'
  const when=point?.stamp??Infinity
  const seen=answer=>answer&&answer.ts<=when
  const present=seen(q.vision)
  const late=point?.retired||present&&q.vision.late
  const current=late?(requests.find(x=>x.task==='plan'&&x.version===point?.latest?.version)??q):q
  $('stage').textContent=stage(q)+'  ·  '+label(q.step)
  if(wall&&point?.stamp!=null){
    const many=record.events.filter(e=>e.event==='request').length>2
    $('stage').textContent=point.name+(point.delta?'  ·  '+(many?tr('距首次改口 ','From first edit '):'')+point.delta:'')
  }
  $('history').textContent=current.messages.length>1?tr('之前  ','Previously  ')+current.messages.at(-2):''
  $('user').textContent=current.messages.at(-1)
  $('resolved').textContent=seen(q.resolve)?voice(q.resolve.worker)+tr(' 补全的指令　',' resolved the order  ')+q.resolve.text:''
  $('who').textContent='Fast-RUA '+voice(q.worker)+'  ·  '+(late?tr('旧版复核','Previous check'):q.task==='check'?tr('新画面复核','Visual check'):tr('看图回答','Visual answer'))
  if(q.queued)$('who').textContent=tr('待处理队列','Queued request')
  if(late&&q.task==='plan')$('who').textContent=tr('已过时的第 '+q.version+' 版','Superseded version '+q.version)
  const pair=present?splitGoal(q):[]
  const parts=$('choices')
  parts.replaceChildren()
  pair.forEach((key,i)=>{
    if(i)add(parts,'span','→','arrow')
    const area=add(parts,'div','','patch')
    const n=Object.keys(record.regions.book).indexOf(key)
    if(n>=0)showImageDetail(area,dir+q.seq+'.webp',n)
    const name=add(area,'div')
    add(name,'small',i?(pair[0]===pair[1]?tr('放回原位','Return to'):tr('放到','Deliver to')):q.hand===key?tr('手中','Holding'):tr('拿取','Pick up'))
    add(name,'b',caption(key))
  })
  if(late){
    $('intent').textContent=tr('这是第 '+q.step+' 步旧画面的回答。用户已经改口，丢弃 v'+q.version+' 复核结果。','This answer uses the old image at step '+q.step+'. The request changed. Discard the v'+q.version+' review.')
    if(q.task==='plan')$('intent').textContent=q.motion?.cut?
      tr('已收到第 '+current.version+' 版。第 '+q.version+' 版只生成一行 '+q.lines[0]+'，未提交任何动作。','Version '+current.version+' has arrived. Version '+q.version+' generated only '+q.lines[0]+'. No line was applied.'):
      q.lines.length?tr('第 '+q.version+' 版生成完毕，控制器丢弃全部 '+q.lines.length+' 行。','Version '+q.version+' finished decoding. All '+q.lines.length+' lines were discarded.'):
      tr('第 '+q.version+' 版刚读完图，下一条指令已经到了。丢弃旧回答，没有生成动作。','Version '+q.version+' finished reading the image after the next edit. Its answer was discarded. No moves were generated.')
  }else if(!present){
    $('intent').textContent=point?.description||tr('正在等待模型读图。','Waiting for a visual answer.')
  }else if(q.task==='check'){
    const answer=record.events.find(e=>e.event==='check'&&e.seq===q.seq)
    $('intent').textContent=answer?.agree?tr('新画面的回答与当前目标相同，继续执行已生成的动作。','The fresh view agrees with the goal. The current motion continues.'):tr('新画面未能确认当前目标。','This check did not confirm the goal.')
    if(answer&&!answer.agree){
      $('intent').textContent=tr('复核选了 '+answer.goal+'，当前计划是 '+answer.expected+'。新的开合爪指令暂时不能开始。','The review chose '+answer.goal+'. The plan requires '+answer.expected+'. Further gripper transitions are blocked.')
      if(record.code==='order')$('intent').textContent+=tr('这次松爪已在第 240 步开始。','This release already started at step 240.')
    }
  }else if(seen(q.plan)){
    $('intent').textContent=transfers(q.plan.text)
  }else{
    $('intent').textContent=tr('模型从画面选出两个区域。字母对应首帧的相机位置，指令里没有物体坐标。','The model identifies two regions. Letters refer to the first image. The prompt has no object coordinates.')
  }
  $('transfer').textContent=seen(q.plan)?voice(q.plan.worker)+tr(' 搬运计划　',' plan  ')+q.plan.text:''
  $('transfer').classList.toggle('highlight',!!seen(q.plan))
  $('motor').textContent='Fast-RUA '+voice(plan.motion?.worker??requests.find(j=>j.motion)?.motion.worker??q.worker)+'  ·  '+tr('控制指令','Motion')
  $('jump').onclick=()=>raw(q.seq)
  if(!selected||!$('raw').matches(':focus-within'))raw(q.seq)
}
function action(r,q){
  let c=r.control
  const wall=record.config.clock==='wall'
  if(wall&&!c){
    $('armStep').textContent=label(r.step)
    $('line').className=''
    $('line').textContent=tr('尚未发出动作','No action issued')
    $('effect').textContent=tr('相机记录初始画面，模型生成第一条动作。','The model is reading the initial image and writing the first move.')
    $('joint').textContent=''
    $('drive').replaceChildren()
    return
  }
  const commit=!wall&&commits.find(x=>x.after_step===r.step)
  if(commit)c=steps[at(r.step+1)].control
  const last=r.step===steps.at(-1).step
  const str=last&&record.outcome.execution_complete?'END':c?.line||requestFor(q).lines[0]
  $('armStep').textContent=commit?tr('第 '+(r.step+1)+' 步开始','Starts at step '+(r.step+1)):label(r.step)
  $('line').textContent=str
  $('line').classList.toggle('new',(c?.version||q.version)>1)
  const [op,id,z]=str.split(' ')
  const xy=record.regions.book[id]?.center.slice(0,2).join(', ')
  const words={
    MOVE:tr('模型选择 '+id+'，要求夹爪高度 '+z+' mm。深度相机测得该区域的 XY 为 ('+xy+') mm。','Model target '+id+' at '+z+' mm. The depth camera measured XY as ('+xy+') mm.'),
    OPEN:tr('腕部测到支撑力，按模型指令松爪。','The wrist sensed support. The model commanded the fingers to open.'),
    CLOSE:tr('模型要求闭爪。控制器读取两指间距来判断是否夹到物体。','The model closes the gripper. The controller reads finger separation to estimate a grasp.'),
    END:tr('模型结束动作。另一次物理重放检查最终状态。','The model ended the program. A separate physics replay checked the result.')}
  $('effect').textContent=words[op]
  if(op==='MOVE'&&r.version===2&&record.summary.expected==='milk'&&id==='G'&&q.version===2&&record.config.shuffle===34){
    $('effect').textContent=tr('夹爪里还有橙汁，先回到 G 的上方，再取 D 牛奶。G 的平面位置由深度相机测得，模型指定高度 '+z+' mm。','The arm must put the juice back at G before picking up D. Depth supplies the XY location. The model requests '+z+' mm.')
  }
  const s=r.step
  const claim=[...commits].reverse().find(x=>wall?x.after_step<s:x.after_step<=s)
  $('joint').textContent=claim&&claim.version>1?tr('从第 '+(claim.after_step+1)+' 步起由 v'+claim.version+' 控制，旧版本此后提交 0 步。','v'+claim.version+' took over at step '+(claim.after_step+1)+'. No old controls followed.'):tr('仿真控制器将这条指令转换为七维控制量。','The controller maps this call to seven control values.')
  if(wall&&r.version<r.requested)$('joint').textContent=tr('已收到 v'+r.requested+'。新动作尚未通过校验，仍由 v'+r.version+' 沿当前轨迹前进。','v'+r.requested+' is pending. Until a new action clears validation, v'+r.version+' keeps moving.')
  if(wall&&claim?.version>1&&s===claim.after_step+1){
    const origin=record.events.find(e=>e.event==='request'&&e.version===claim.version).received_ns
    const first=record.events.find(e=>e.seq===claim.seq&&e.kind==='call')
    const ms=v=>Math.round((v-origin)/1e6)
    $('joint').textContent=(claim.version>2?tr('第 '+(claim.version-1)+' 次改口后，','After edit '+(claim.version-1)+', '):'')+tr('+'+ms(first.received_ns)+' ms 收到首行动作，+'+ms(r.begin_ns)+' ms 从当前位姿接手。此时模型还在写后续动作。','First line received at +'+ms(first.received_ns)+' ms. Control switched at +'+ms(r.begin_ns)+' ms, while the rest was still being generated.')
  }
  if(last&&!record.outcome.execution_complete){
    $('joint').textContent=record.code==='ambiguous'?tr('空手无法执行 BACK C。第 3 版没有取得控制，画面停在最后一步。','An empty gripper cannot execute BACK C. Version 3 never took over. This is the final step.'):tr('复核和计划不一致。这次在松爪前停止，牛奶仍在桌上。','The review disagreed with the plan. The run stopped before release. Milk stayed on the table.')
  }
  if(last&&record.code==='lost')$('joint').textContent=tr('第 4 版选了 E，随后复核选了 C。两次都没有选对 G。控制器拒绝松爪，牛奶仍在手里。','Version 4 chose E. A later review chose C. Both missed G. Release was blocked and milk remained in the hand.')
  if(last&&record.code==='bound')$('joint').textContent=tr('新的动作还没到，旧轨迹已经接近桌面。控制器没有继续下降。','The new call was still pending when the arm approached the table. The controller rejected further descent.')
  const kv=$('drive')
  kv.replaceChildren()
  const actual=commit?steps[at(s+1)]:r
  add(kv,'p',tr('测量值来自夹爪自身。前三项控制平移，接下来三项控制旋转，最后一项为夹爪开合。','Readings come from the arm. Three translation commands, three rotation commands and one gripper command.'))
  add(kv,'pre',label(actual.step)+'\n'+tr('位置','Position')+'  '+actual.eef.map(v=>(1000*v).toFixed(1)).join('  ')+' mm\n'+tr('开度','Width')+'  '+(actual.width*1000).toFixed(1)+' mm\n'+tr('腕力','Force')+'  '+actual.wrench.map(v=>v.toFixed(2)).join('  ')+' N\n\nenv.step(['+(c?.action||[]).map(v=>v.toFixed(5)).join(', ')+'])')
}
function update(i,preferred){
  const r=steps[i]
  // Two independent events may occur before the next frame arrives.
  const idx=cues[preferred]?.frame===i?preferred:nearest(cues.map(c=>c.frame),i)
  const q=cues[idx].request
  if(active!==q.seq||record.config.clock==='wall'&&lastCue!==idx){
    active=q.seq
    decision(q,cues[idx])
  }
  if(lastCue!==idx){
    lastCue=idx
    Array.from($('pointsBar').children).forEach((b,j)=>b.setAttribute('aria-pressed',String(j===idx)))
    for(const b of $('ticks').children)b.setAttribute('aria-pressed',String(+b.dataset.index===idx))
  }
  $('stamp').textContent=label(r.step)+'  /  '+steps.at(-1).step
  $('watch').textContent=(times[i]/1000).toFixed(2)+' / '+(times.at(-1)/1000).toFixed(2)+'s'
  $('time').value=String(i)
  flowDraw?.(times[i])
  if(drawn!==i){
    drawn=i
    action(r,q)
    laneDraw?.(r)
  }
}
function seek(i,point){
  film.pause()
  const n=Math.max(0,Math.min(i,times.length-1))
  film.currentTime=(times[n]+.01)/1000
  update(n,point)
  stopped=lastCue
}
function tick(){
  if(loading||!record)return
  const i=nearest(times,Math.round(film.currentTime*1000))
  if(!film.paused&&$('pause').checked&&stopped+1<cues.length&&cues[stopped+1].frame<=i){
    jump(stopped+1)
    return
  }
  update(i)
  if(!film.paused)requestAnimationFrame(tick)
}
function play(){
  if(!film.paused)return film.pause()
  if(film.ended||+$('time').value===steps.length-1)seek(0)
  stopped=lastCue
  film.play().catch(showError)
}
$('play').onclick=$('surface').onclick=play
film.onplay=()=>{$('play').textContent=tr('暂停','Pause');tick()}
film.onpause=()=>{$('play').textContent=tr('播放','Play')}
$('time').oninput=e=>seek(+e.target.value)
$('replay').onclick=()=>{seek(0);play()}
$('calls').onchange=e=>raw(+e.target.value)
function jump(n){
  seek(cues[n].frame,n)
  raw(cues[n].request.seq)
  history.replaceState(null,'','#'+record.code+'/'+(n+1))
}
function realtime(){
  const ev=record.events,turns=ev.filter(e=>e.event==='request')
  const plans=requests.filter(q=>q.task==='plan')
  const first=plans[0],origin=turns[1].received_ns,multi=turns.length>2
  const atVersion=v=>plans.find(x=>x.version===v)
  const after=(q,name,stamp,frame,description,extra={})=>({request:q,name,stamp,frame:at(frame),description,...extra,delta:
    (stamp<origin?'':'+'+Math.round((stamp-origin)/1e6)+' ms')})
  const points=[
    after(first,tr('初始指令','Initial order'),turns[0].received_ns,first.step,tr('模型收到指令、当前全景和所有初始特写。','The model receives the instruction, overview and all initial patches.')),
    after(first,tr('开始执行','Start'),commits[0].ts,commits[0].after_step+1)]
  for(const r of turns.slice(1)){
    const q=atVersion(r.version)
    const numbered=r.version>2
    const prior=r.version-1
    const message=q?(multi&&numbered&&!commits.some(c=>c.version===prior)?
        tr('又收到一条指令。第 '+prior+' 版没有取得控制。模型要重新判断手中物品的去向。','Another edit arrived. Version '+prior+' never took control. The model must reconsider where to put the item.'):
        tr('控制器只更新了请求。新动作就绪前，机械臂继续沿原轨迹移动。','Only the requested version changed. The arm follows the approved trajectory.')):
        tr('模型仍在复核，改口进入待处理队列。下一次改口先到了，所以没有单独发送这条请求。','The worker was reviewing. A newer edit replaced the queued request before dispatch.')
    const shown=q||{task:'plan',seq:0,version:r.version,step:r.step,worker:first.worker,queued:true,
                     messages:turns.slice(0,r.version).map(x=>x.text)}
    const title=turns.length>3?tr('改口 ','Edit ')+prior:numbered?tr('再次改口','Edit again'):tr('改口','Correction')
    points.push(after(shown,title,r.received_ns,r.step+1,message))
    if(!q)continue
    const send=(reply,name,description)=>{
      if(!reply||reply.late)return
      points.push(after(q,name,reply.ts,reply.step+1,description))
    }
    send(q.resolve,tr('补全指令','Resolve'),tr('模型已根据上下文补全要求，接着查看第 '+q.step+' 步的相机画面。','The model resolved the request using the dialogue. It now reads the image from step '+q.step+'.'))
    send(q.vision,multi?tr('读图 v','Vision v')+q.version:tr('读图','Vision'))
    send(q.plan,tr('搬运计划','Transfers'))
    const hand=commits.find(e=>e.version===q.version)
    if(hand)points.push(after(q,tr('接手','Handover'),hand.ts,hand.after_step+1))
  }
  for(const e of ev.filter(e=>e.event==='discard')){
    const old=requests.find(q=>q.seq===e.seq)
    const latest=turns.filter(t=>t.received_ns<=e.ts).at(-1)
    points.push(after(old,old.motion?.cut?tr('截断旧生成','Cut decode'):tr('丢弃旧结果','Discard'),e.ts,e.step+1,'',{retired:true,latest}))
  }
  const takeover=commits.find(e=>e.version===turns.length)
  const checks=ev.filter(e=>e.event==='check')
  const review=takeover&&checks.find(e=>e.ts>takeover.ts)
  for(const [i,event] of checks.entries()){
    const recovered=i>0&&!checks[i-1].agree&&event.agree
    if(event!==review&&event.agree&&!recovered)continue
    const name=recovered?tr('再次确认','Confirmed again'):event.agree?tr('复核','Review'):tr('复核不一致','Disagreement')
    points.push(after(requests.find(q=>q.seq===event.seq),name,event.ts,event.step+1))
  }
  const count=checks.filter(e=>e.agree).length
  if(overlap){
    const q=plans.find(p=>p.version===steps[at(overlap.frame)].requested)
    points.push(after(q,tr('并行推理','Overlap'),steps[at(overlap.frame)].begin_ns,overlap.frame,
      tr('同一时刻的多路推理。','Simultaneous model calls.'),{peak:true}))
  }
  const info=models.length+' × RTX 4090 · '+[...new Set(models.map((_,i)=>voice(i)))].join(' + ')+' · '
  if(takeover){
    const last=turns.at(-1)
    const owner=commits.at(-2).version
    const during=steps.filter(r=>r.begin_ns>=last.received_ns&&r.begin_ns<takeover.ts&&r.version===owner).length
    const duration=((takeover.ts-last.received_ns)/1e9).toFixed(3)
    $('bench').textContent=info+tr('最后一次改口到交接 '+duration+' 秒',duration+' s from last edit to handover')
    const skipped=turns.slice(1,-1).filter(t=>!commits.some(e=>e.version===t.version)).map(t=>'v'+t.version).join(', ')
    const summary=multi?tr('时间轴从第一次改口算起。'+skipped+' 控制 0 步，最后一次改口后 v'+owner+' 继续执行了 '+during+' 步。','Times start at the first edit. '+skipped+' controlled zero steps. v'+owner+' continued for '+during+' steps after the last edit. '):
      tr('改口后，机械臂继续执行了 '+during+' 步旧轨迹。','After the edit, the original plan continued for '+during+' steps. ')
    $('scope').textContent=summary+tr('新动作在第 '+(takeover.after_step+1)+' 步接手。'+checks.length+' 次复核中 '+count+' 次与当前目标一致。','The new action took over at step '+(takeover.after_step+1)+'. '+count+' of '+checks.length+' visual checks agreed with the active target.')
  }else{
    $('bench').textContent=info+tr('未交接','No handover')
    $('scope').textContent=tr('第 2 版的 69 个词元生成完才轮到第 3 版。此时已抵达下降边界，控制器中止本回合。','Version 2 finished generating all 69 tokens before version 3 got a turn. The controller aborted at the descent boundary.')
  }
  return points
}
async function load(code,n=0){
  const token=++sequence
  loading=true
  film.pause()
  if(!(Object.hasOwn(cases,code)||failures.includes(code)))code='relay'
  const path=root+code+'/'
  const [d,reports]=await Promise.all([get(path+'trace.json'),multiCases.includes(code)?get(root+'overlap.json'):null])
  if(token!==sequence)return
  laneDraw=flowDraw=null
  overlap=reports?.[code]
  $('multiFilms').hidden=!overlap
  $('singleFilms').hidden=!!overlap
  $('lanePanel').hidden=$('laneDetails').hidden=!overlap
  $('desk').classList.toggle('multi',!!overlap)
  record=d;steps=d.steps;times=d.times;models=d.config.replicas;dir=path
  requests=d.events.filter(x=>x.event==='dispatch')
  commits=d.events.filter(x=>x.event==='commit')
  for(const q of requests){
    q.lines=[]
    for(const e of d.events.filter(e=>e.event==='reply'&&e.seq===q.seq)){
      if(e.kind==='call')q.lines.push(e.line)
      else q[e.kind]=e
    }
  }
  const wall=d.config.clock==='wall'
  $('elapsed').hidden=!wall
  $('ticks').replaceChildren()
  cues=wall?realtime():requests.filter(q=>q.vision).map(q=>({request:q,frame:at(q.step),name:stage(q)}))
  for(const e of d.events.filter(e=>e.event==='reached')){
    const job=requests.find(j=>j.task==='plan'&&j.version===e.version)
    const op=job?.lines[e.index]
    if(['CLOSE','OPEN'].includes(op))cues.push({name:op==='CLOSE'?tr('闭爪','Close'):tr('松爪','Open'),frame:at(e.step),request:job})
  }
  const end=steps.length-1
  if(!cues.some(c=>c.frame===end))cues.push({frame:end,name:d.summary.passed?tr('结果','Result'):tr('停止','Stop'),request:d.summary.passed?requests.filter(q=>q.task==='plan').at(-1):requests.at(-1)})
  cues.sort((a,b)=>a.frame-b.frame)
  $('pointsBar').replaceChildren()
  cues.forEach((c,i)=>{
    const b=add($('pointsBar'),'button',c.name)
    b.onclick=()=>jump(i)
    if(c.delta){
      const tick=add($('ticks'),'button')
      add(tick,'small',c.name)
      add(tick,'b',c.delta)
      tick.onclick=b.onclick
      tick.dataset.index=i
    }
  })
  if(overlap)laneDraw=window.cameraLanes({d,report:overlap,requests,tr,
    inspect:seq=>{
      film.pause()
      raw(seq)
      $('raw').scrollIntoView({block:'start'})
    },
    focus:()=>{
      jump(cues.findIndex(c=>c.peak))
      $('desk').scrollIntoView({block:'start'})
    }
  })
  $('calls').replaceChildren(...requests.map(q=>new Option(label(q.step)+'  /  '+stage(q)+'  ·  '+(overlap?'GPU '+overlap.cards[q.worker]+' · ':'')+voice(q.worker),q.seq)))
  $('trace').href=dir+'trace.json'
  const media='media/'+d.video
  $('download').href=media
  $('time').max=steps.length-1
  $('desk').hidden=false
  $('fullChart').hidden=!overlap
  if(overlap)flowDraw=window.streamChart({host:$('fullChart'),d,tr,jump:(row,worker,seq)=>{
    seek(at(row.step))
    if(seq)raw(seq)
  }})
  $('cases').replaceChildren()
  for(const [id,name] of Object.entries(cases)){
    if(id==='relay'||id==='online'||id==='swap')add($('cases'),'small',id==='relay'?tr('四卡','4 GPUs'):id==='online'?tr('单卡','1 GPU'):tr('步进','Step clock'))
    const b=add($('cases'),'button',name)
    b.dataset.code=id
    b.setAttribute('aria-pressed',String(code===id))
    b.onclick=()=>{history.replaceState(null,'','#'+id+'/1');load(id).catch(showError)}
  }
  for(const id of failures){
    $(id).setAttribute('aria-pressed',String(code===id))
    $(id).onclick=async()=>{
      await load(id,Number.MAX_SAFE_INTEGER).catch(showError)
      history.replaceState(null,'','#'+id+'/'+cues.length)
      $('desk').scrollIntoView({block:'start'})
    }
  }
  const secs=((d.outcome.finished_ns-d.config.started_ns)/1e9).toFixed(1)
  const method=d.config.strategy!=='planned'?tr('模型结合对话直接读图，再写动作。','The model reads the dialogue with the image, then writes actions.'):tr('模型补全改口，读图，规划搬运顺序，再写动作。','The model resolves the edit, reads the image, plans transfers and writes actions.')
  $('intro').textContent=method+' '+tr('物体真值只用于事后评分。','Object state is reserved for post-run scoring.')+' '+(wall?tr('单卡实速。','Single GPU, real time.'):tr('按 20 Hz 仿真时间播放，省去同步推理等待。','20 Hz simulation time omits synchronous inference waits.'))
  if(overlap)$('intro').textContent=tr('四个副本在独立 GPU 上运行，物体真值仅供事后评分。','Four replicas on separate GPUs. Object state is reserved for scoring. ')+
    (code==='parallel'?tr('9B 看图、决策与复核，4B 按计划写动作。','9B reads the image, decides and reviews. 4B writes the moves.'):tr('选“并行推理”可暂停核对每张卡。','Select Overlap to inspect each worker.'))
  if(code==='ambiguous')$('intro').textContent=tr('失败记录 · 同样的对话和画面，改进指代提示后可完成。点击“两次改口”查看复测。按仿真步播放。','Failed attempt on the step clock. Compare Two edits with the same dialogue, same image and a revised instruction for resolving references.')
  if(code==='conflict')$('intro').textContent=tr('失败记录 · 单卡实速。9B 第 229 步取图，第 241 步复核选错，控制器拒绝松爪。','Failed attempt, single GPU in real time. An image from step 229 led to a conflicting decision at step 241. The controller refused to open the gripper.')
  if(code==='order')$('intro').textContent=tr('拿橙汁、改拿牛奶、要放回，最后又要“最开始那盒”。9B 根据对话恢复出橙汁，写出放回牛奶和重新抓取的动作。单卡实速，物体真值只在事后评分时读取。','Juice, then milk, then put it back, then “the first one”. 9B resolves that to juice and writes the moves to return the milk and pick up the juice again. One GPU, real time. Object state is read only for scoring.')
  if(code==='lost')$('intro').textContent=tr('失败记录 · 与“四轮对话”相同的指令和发送步数。这次直接读图，模型没有认出“最开始要的那盒”。','Failed attempt. Same dialogue and submission steps as Four turns. With direct visual decisions, the model lost track of the first carton.')
  if(code==='bound')$('intro').textContent=tr('失败记录 · 第 2 版生成期间又改口，直到下降边界仍无新动作。选择“生成中改口”查看优化后的同一对话。','Failed attempt. The second edit missed the descent boundary. Compare Interrupt decode on the same dialogue.')
  $('clockNote').textContent=wall?tr('从首条指令开始 · 1 倍速','First request to finish · 1×'):tr('模型加载后实际用时 ','Wall time after model load ')+secs+' s'
  const summary=d.summary
  const item=summary.expected==='milk'?tr('牛奶','Milk'):tr('橙汁','Orange juice')
  $('outcome').textContent=(summary.passed?(summary.expected==='return'?tr('已放回原位','Returned to the table'):tr(item+'已入篮、松爪',item+' released into the basket')):tr('未达到目标','Goal missed'))+tr('。物理重放核对了 '+summary.actions+' 步、'+summary.rgb_checked+' 帧。','. Replay verified '+summary.actions+' actions and '+summary.rgb_checked+' frames.')
  active=lastCue=stopped=-1;drawn=null;selected=null
  film.onloadedmetadata=()=>{
    if(token!==sequence)return
    loading=false
    const k=n==='peak'&&overlap?cues.findIndex(c=>c.peak):Math.min(cues.length-1,Math.max(0,Number(n)||0))
    seek(cues[k].frame,k)
  }
  film.src=media
  film.load()
}
const which=location.hash.slice(1).split('/')
function visit([code,part],first=false){
  if(!first&&!Object.hasOwn(cases,code)&&!failures.includes(code))return
  const n=part==='peak'&&multiCases.includes(code)?'peak':/^[1-9][0-9]*$/.test(part)?Number(part)-1:0
  if(!loading&&record?.code===code)jump(n==='peak'?cues.findIndex(c=>c.peak):Math.min(cues.length-1,n))
  else load(code,n).catch(showError)
}
visit(which,true)
window.addEventListener('hashchange',()=>visit(location.hash.slice(1).split('/')))

async function points(){
  const study=await get(root+'grounding.json')
  const metric=study.report
  const worst=metric.worst_mm[0].toFixed(2),median=metric.median_px[0].toFixed(1)
  $('study').textContent=tr('同一场景的 7 个布局，每张画面各问牛奶和橙汁一次。4B 直接报饮料盒中心时，中位误差为 '+median+' 像素。','Two questions per layout across seven resets of the same scene. The median error of 4B’s carton centre was '+median+' pixels.')
  $('seed').replaceChildren(...study.views.map((v,i)=>new Option(tr('布局 ','Layout ')+(i+1),i)))
  function paint(){
    const seed=+$('seed').value,index=seed*2+(+$('drink').value)
    const v=study.views[seed],r=metric.rows[index]
    $('scene').src='data/'+v.path
    const svg=$('overlay')
    svg.replaceChildren()
    const shape=(tag,attrs)=>{
      const s=document.createElementNS(svg.namespaceURI,tag)
      for(const [key,val] of Object.entries(attrs))s.setAttribute(key,val)
      svg.append(s)
    }
    for(const [i,key] of r.addresses.entries()){
      const [x,y,l,b]=v.book[key].rect
      shape('rect',{x,y,width:l-x,height:b-y,stroke:'#00ffcd','stroke-width':2.5,fill:'none'})
      const [cx,cy]=r.point[i]
      shape('circle',{cx,cy,r:6,fill:'#e75013',stroke:'white','stroke-width':2})
      if($('reveal').checked){
        const [u,w]=r.reference[i]
        for(const [stroke,width] of [['white',5],['#172b35',2.5]])shape('path',{d:'M'+(u-8)+','+w+'h16M'+u+','+(w-8)+'v16',stroke,'stroke-width':width})
      }
    }
    const el=$('difference')
    el.replaceChildren()
    const pixels=add(el,'div')
    add(pixels,'b',tr('①  直接从完整画面报点','①  Point from the full RGB image'))
    add(pixels,'strong',tr('饮料盒 ','Carton ')+r.pixels[0].toFixed(1)+' px','warm')
    add(pixels,'p',tr('篮口偏差 ','Basket rim error ')+r.pixels[1].toFixed(1)+' px')
    add(pixels,'p',tr('橙点为模型输出，十字是事后独立投影的参考位置。','Orange dots are predictions. Crosses are projected scoring references.'))
    const letters=add(el,'div')
    add(letters,'b',tr('②  看图选区域，用深度测量','②  Choose a region, measure with depth'))
    add(letters,'strong',r.addresses.join(' → ')+'  ·  '+r.millimetres[0].toFixed(2)+' mm')
    add(letters,'p',tr('上方是本次饮料盒的平面定位误差，篮子偏差为 ','This is the planar carton error. Basket error ')+r.millimetres[1].toFixed(2)+' mm')
    add(el,'p',tr('4B 选对了 '+metric.correct+' / 14 组物体和篮子。深度换算后，饮料盒平面误差最大 '+worst+' 毫米。这组测试只评估定位。','4B chose '+metric.correct+' of 14 pairs correctly. The largest depth-derived carton XY error was '+worst+' mm. This tests localization only.'))
    const open=$('pointEvidence')
    open.replaceChildren()
    add(open,'p',tr('两组都使用未训练改动的 Fast-RUA-4B-SFT。第一组要求输出以左上角为原点的 0 到 1000 归一化坐标，放回 640 × 480 后算像素距离。篮口参考点取篮子轴线上与篮沿等高的位置。','Both probes use unmodified Fast-RUA-4B-SFT. The first returns normalized points from 0 to 1000. Pixel distance uses the original 640 × 480 view. The basket reference lies on its axis at rim height.'))
    add(open,'pre',study.pixels[index].prompt)
    add(open,'code',study.pixels[index].text)
    add(open,'p',tr('第二组用深度图分出所有桌面区域，顺序随布局打乱。物体中心平面误差按毫米计算。两种单位分别对应图像和物理空间。橙汁的位置在这些布局中基本固定。','The second uses shuffled depth components from the table. XY errors are measured in millimetres. Pixel and physical distances answer different questions. The juice location is nearly fixed across resets.'))
    add(open,'pre',study.pairs[index].prompt)
    add(open,'code',study.pairs[index].text)
    const a=add(open,'a',tr('全部输入输出与误差 ↓','All prompts and measurements ↓'))
    a.href=root+'grounding.json';a.download='grounding.json'
  }
  for(const id of ['seed','drink','reveal'])$(id).onchange=paint
  paint()
  if(which[0]==='points')requestAnimationFrame(()=>$('points').scrollIntoView())
}
async function compare(){
  const [result,large]=await Promise.all([get(root+'pairs.json'),get(root+'qa35.json')])
  const replies=new Map(large.answers.map(row=>[row.key,row]))
  const menu=$('sample')
  const names={held:tr('持物时','In hand'),scene:tr('起始画面','Initial view'),recorded:tr('途中改口录像','Motion clip')}
  const order=['held','recorded','scene']
  const stats=$('pairStats')
  const stat=(...values)=>{
    const row=add(stats,'div','','row')
    values.forEach(value=>add(row,'span',value))
  }
  stat(tr('严格匹配','Exact match'),'4B','9B','35B')
  for(const group of order){
    const scores=result.scores[group]
    const count=model=>scores[model].exact+' / '+scores[model].total
    const score=large.scores[group]
    stat(names[group],count('4b'),count('9b'),score.exact+' / '+score.n)
    const rows=result.samples.filter(s=>s.group===group)
    rows.forEach((r,i)=>menu.add(new Option(names[group]+' · '+(i+1)+' / '+rows.length,r.key)))
  }
  function render(){
    const row=result.samples.find(r=>r.key===menu.value)
    $('pairImage').src=root+row.image
    const context=$('pairContext')
    context.replaceChildren()
    const text=row.prompt.split('Gripper: ').at(-1).split('<|im_end|>')[0]
    const holder=text.match(/^holding ([A-Z])/)
    const previous=text.match(/Previous user request: (.+)/)
    add(context,'p',holder?tr('夹爪持有 ','Holding ')+holder[1]:tr('夹爪为空','Empty gripper'))
    if(previous)add(context,'p',tr('上一条　','Previously  ')+previous[1])
    add(context,'strong',text.split('User: ').at(-1))
    add(context,'p',tr('评分参考　','Reference  ')+row.expected+tr('　物品在前，目的地在后。','  Item first, destination second.'))
    const answers=$('pairAnswers')
    answers.replaceChildren()
    const q4=replies.get(row.key)
    for(const key of ['4b','9b','35b']){
      const value=(key==='35b'?q4:row[key]).text
      const hit=value.trim()===row.expected
      const box=add(answers,'div','',''+(hit?'hit':'miss'))
      add(box,'b',key.toUpperCase())
      add(box,'strong',value)
      const status=hit?tr('回答一致','Exact match'):value.replaceAll(' ','')===row.expected.replaceAll(' ','')?
        tr('缺少空格','Missing space'):tr('字母选择有误','Different choice')
      add(box,'small',status)
    }
    $('pairPrompt').textContent='4B / 9B\n'+row.prompt+'\n4B   '+JSON.stringify(row['4b'].ids)+'\n9B   '+JSON.stringify(row['9b'].ids)+'\n\nQwen4-35B-A3B\n'+q4.prompt+'\n35B   '+JSON.stringify(q4.ids)
  }
  menu.value='held-0-0'
  menu.onchange=render
  render()
}
async function performanceStudy(){
  const names={
    planned:tr('分步规划','Explicit plan'),
    deferred:tr('直接决策，空闲后取图','Direct, later image'),
    direct:tr('直接决策，改口时取图','Direct, immediate image'),
    finish:tr('让旧版继续生成','Finish old generation'),
    preempt:tr('截断旧版生成','Stop stale generation')
  }
  const [a,b]=await Promise.all(['series','interruptions'].map(id=>get(root+id+'.json')))
  const details=[]
  const unit=ns=>ns==null?'—':(ns/1e6).toFixed(1)
  for(const [data,host] of [[a,$('carryPlot')],[b,$('interruptPlot')]]){
    const header=add(host,'div','','tline tkey')
    for(const title of [tr('处理方式','Method'),tr('接手中位数','Median handover'),tr('最慢','Slowest'),tr('完成','Passed')])add(header,'span',title)
    for(const [key,row] of Object.entries(data.summary)){
      const s=add(host,'div','','tline')
      add(s,'span',names[key])
      const meter=add(s,'div','','meter')
      if(row.start_ms.n){
        const strip=add(meter,'i')
        strip.style.width=(row.start_ms.p50/13)+'%'
        add(meter,'b',Math.round(row.start_ms.p50)+' ms')
      }else{
        add(meter,'b',tr('未接手','No switch'),'none')
      }
      add(s,'span',!row.start_ms.n?'—':Math.round(row.start_ms.maximum)+' ms')
      add(s,'b',row.passed+' / '+row.attempts,row.passed===row.attempts?'hit':'miss')
      const trials=data.trials.filter(r=>r.variant===key)
      details.push(names[key]+'   '+tr('接手耗时','Handover')+' (ms)\n'+trials.map(t=>unit(t.revision?.start_ns??t.start_ns)+(t.score.passed?'':' ×')).join('    '))
      details.push(tr('全程步间隔 p95 / 最大','Step interval p95 / max')+'   '+row.interval_ms.p95+' / '+row.interval_ms.maximum+' ms\n')
    }
  }
  $('trialDetails').textContent=details.join('\n')
}
Promise.all([points(),compare(),performanceStudy(),window.cameraScaling({$,tr,root,get,add})]).then(()=>{
  if(['models','points','raw','failures','performance','prefill'].includes(which[0])&&$(which[0]))requestAnimationFrame(()=>$(which[0]).scrollIntoView())
}).catch(showError)
})()
