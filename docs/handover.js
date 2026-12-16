'use strict'
;(() => {
const $=id=>document.getElementById(id)
const url=new URL(location.href)
const zh=url.searchParams.get('lang')!=='en'
const tr=(cn,en)=>zh?cn:en
const locale=tr('zh','en')
const q='?lang='+locale
document.documentElement.lang=tr('zh-CN','en')
if(!zh)document.querySelectorAll('[data-en]').forEach(node=>node.textContent=node.dataset.en)
$('home').href='./'+q+'#inside'
$('full').href='camera.html'+q+'#relay/peak'
$('compare').href='choices.html'+q+'#original/7'
$('guide').href='guide.html'+q
$('lang').textContent=tr('English','中文')
const v=$('cut')
const make=(parent,tag,txt)=>{
  const node=document.createElement(tag)
  if(txt!=null)node.textContent=txt
  parent.append(node)
  return node
}
const get=async file=>{
  const r=await fetch('data/camera/'+file+'.json')
  if(!r.ok)throw new Error(file+' '+r.status)
  return r.json()
}
const showError=e=>{
  $('notice').hidden=false
  $('notice').textContent=tr('无法读取回放。','Could not load replay. ')+e.message
}
const stamp=t=>(Math.floor(t/60000))+':'+String(Math.floor(t/1000)%60).padStart(2,'0')
const step=n=>tr('第 '+n+' 步','Step '+n)
const names={resolve:tr('理解对话','Resolve'),vision:tr('看图选目标','Vision'),plan:tr('制定计划','Plan'),motion:tr('写动作','Moves'),check:tr('复核目标','Review')}
const stage=(job,phase)=>phase==='vision'&&job.task==='check'?'check':phase
const labels={A:tr('篮子','basket'),G:tr('橙汁','juice'),D:tr('牛奶','milk')}
const queryText=(p,kind)=>{
  const body=p.split('<|im_end|>')[0]
  const lines=body.split('\n')
  if(kind==='resolve')return lines.filter(l=>l.startsWith('用户说 ')).join('\n')
  if(kind==='vision')return lines.slice(-2).join('\n')
  return lines.at(-1)
}
function begin([film,d]){
  const {cues,frames}=film
  const length=frames.at(-1).at+50
  const tracks=new Map(d.events.filter(r=>r.event==='dispatch').map(job=>[job.seq,{...job,lines:[]}]))
  for(const e of d.events.filter(e=>e.event==='reply')){
    const job=tracks.get(e.seq)
    if(e.kind==='call')job.lines.push(e)
    else if(names[e.kind])job[e.kind]=e
  }
  const byStep=new Map(d.steps.map(row=>[row.step,row]))
  const buttons=cues.map((c,i)=>{
    const b=make($('chapters'),'button')
    b.dataset.key=c.key
    make(b,'time',stamp(c.at))
    make(b,'span',c[locale])
    b.onclick=()=>chapter(i)
    return b
  })
  let manual=null,follow=false,shown=-1,current=-2,identity='',animation=0
  let until=Infinity
  const tabs=film.cards.map((model,i)=>{
    const b=make($('tabs'),'button')
    make(b,'strong','GPU '+model.cuda_index)
    const status=make(b,'em')
    const output=make(b,'span')
    b.onclick=()=>{
      v.pause()
      manual=i
      follow=false
      inspect(frames[shown],true)
    }
    return {b,status,output}
  })
  const flow=window.streamChart({host:$('flow'),d,edited:frames,tr,jump:(f,i,seq,kind,at)=>{
    manual=i??null
    follow=manual!=null
    go(at??(f.at+1))
  }})
  const drivers=tr(
    {resolve:'输入是到这一句为止的用户对话。这个调用不看图片，输出的一句话会随相机图交给下一次调用。',
    vision:'上方是这一帧的相机图，下方是首帧特写，二者构成一张输入图。夹持字母由最近一次闭爪目标和手指间距估计。字母不包含物体名称。',
    check:'复核用新取的相机图、首帧特写、夹持估计和补全的指令，独立选一次物品和终点。当前计划的目标字母没有写进问题。',
    plan:'输入是夹持估计和读图输出的两个字母。模型决定是否先归还手里的东西。',
    motion:'输入是夹持估计和模型刚写的搬运计划。模型逐行给出区域编号和高度，控制器根据深度测得的位置执行。'},
    {resolve:'Only the conversation so far goes in. The next call sees the rewritten instruction with the image.',
    vision:'One image contains this camera frame and first-frame crops. The last close target and finger spacing give the grip estimate. The letters carry no object names.',
    check:'A review takes a new image, first-frame crops, the estimated grip and the resolved order. The current plan’s target letters are withheld.',
    plan:'The grip estimate and two letters returned by vision go in. The model chooses whether to return the held item first.',
    motion:'The replica receives the grip estimate and the plan it just wrote. It streams region IDs and heights. The controller uses depth for horizontal positioning.'})
  function inspect(f,force=false){
    const focus=manual!=null&&f.lanes[manual]?manual:f.step===416?1:f.step>=458?0:f.version===4?3:f.version===3?2:0
    for(const [i,tab] of tabs.entries()){
      const pair=f.lanes[i]
      tab.b.disabled=!pair
      tab.b.setAttribute('aria-pressed',String(i===focus))
      if(!pair){
        tab.status.textContent=tr('待命','Ready')
        tab.output.textContent='—'
        continue
      }
      const job=tracks.get(pair.seq)
      const type=stage(job,pair.stage)
      tab.status.textContent='v'+job.version+' · '+names[type]+(pair.discarded?tr(' · 丢弃',' · Discarded'):'')
      tab.output.textContent=pair.answered?(type==='motion'?
        (job.version===f.arm?f.move:job.lines[0].line):job[pair.stage].text):tr('等待输出','Awaiting output')
    }
    const pair=f.lanes[focus]
    if(!pair)return
    const job=tracks.get(pair.seq)
    const different=pair.running&&pair.running!==pair.stage
    $('follow').hidden=!different
    $('follow').textContent=follow?tr('返回画面中的输入输出','Show the pair in the video'):
      tr('查看正在推理的输入','Inspect the running call')+'  ·  '+names[stage(job,pair.running)]
    $('follow').onclick=()=>{v.pause();follow=!follow;manual=focus;inspect(f,true)}
    const kind=follow&&different?pair.running:pair.stage
    const call=job[kind]
    const what=stage(job,kind)
    const hash=pair.seq+':'+kind
    $('source').textContent='GPU '+film.cards[focus].cuda_index+'   ·   v'+job.version+'   ·   '+names[what]+'   ·   '+step(job.step)+tr(' 的请求',' request')
    $('received').textContent=pair.discarded?tr('已丢弃','Discarded'):
      pair.running?tr('正在推理  ','Computing  ')+names[stage(job,pair.running)]:pair.answered?tr('已返回','Received'):tr('准备输入','Preparing input')
    if(force||hash!==identity){
      identity=hash
      $('where').textContent=drivers[what]
      $('prompt').textContent=call.prompt
      $('question').textContent=queryText(call.prompt,kind)
      $('largeImage').hidden=kind!=='vision'
      if(kind==='vision'){
        const path='data/camera/relay/'+job.seq+'.webp'
        $('largeImage').href=path
        $('actual').src=path
      }else{
        $('actual').removeAttribute('src')
        $('largeImage').removeAttribute('href')
      }
    }
    const answer=kind==='motion'?job.lines.slice(0,pair.lines).map(l=>l.line).join('\n'):call.received_ns<=f.ns?call.text:''
    const display=answer||tr('尚未返回','No reply yet')
    if($('answer').textContent!==display)$('answer').textContent=display
    let meaning=''
    if(answer&&kind==='vision'){
      const [a,b]=answer.split(' ')
      meaning=a===b?tr('两个字母相同，将'+labels[a]+'放回原位。','Same ID twice. Return the '+labels[a]+'.'):
        tr('第一个字母指'+labels[a]+'，第二个字母指'+labels[b]+'。','First the '+labels[a]+', then the '+labels[b]+'.')
    }
    if(answer&&kind==='motion'){
      meaning=tr('MOVE 依次给出区域和高度（毫米）。CLOSE 闭爪，OPEN 松爪，END 结束。','MOVE takes a region and height in millimeters. CLOSE and OPEN control the fingers. END closes the program.')
    }
    if(answer&&kind==='plan'){
      meaning=tr('BACK 是归还物品，SEND 是把物品送到指定区域。','BACK returns an item. SEND carries it to its destination.')
    }
    if(pair.discarded)meaning+=tr('此请求已经过期，返回值被丢弃。',' This stale reply was discarded.')
    else if(job.version<f.version&&job.task==='plan'&&job.version!==f.arm)meaning+=tr('已有更新的指令，这一版不能接手。',' A newer request superseded this one.')
    $('meaning').textContent=meaning
    const r=byStep.get(f.step),control=r.control
    $('control').textContent=step(f.step)+'   ·   v'+f.arm+'   '+f.move
    $('control').dataset.arm=f.arm
    const [op,letter,z]=f.move.split(' ')
    const xy=d.regions.book[letter]?.center.slice(0,2).join(', ')
    $('position').textContent=op==='MOVE'?tr('模型选择区域 '+letter+'，给出高度 '+z+' mm。首帧深度对应的 XY 为 ('+xy+') mm。','The model selects '+letter+' at '+z+' mm. First-frame depth gives XY ('+xy+') mm.'):
      op==='CLOSE'?tr('闭合夹爪。','Close the gripper.'):tr('张开夹爪。','Open the gripper.')
    $('seven').textContent=tr('平移 3 维、旋转 3 维、夹爪 1 维','3 translation, 3 rotation, 1 gripper')+'\n\nenv.step(['+control.action.join(', ')+'])'
  }
  function render(ms){
    ms=Math.min(ms,length)
    const i=Math.max(0,frames.findLastIndex(f=>f.at<=ms+.02))
    const k=cues.findLastIndex(c=>c.at<=ms+.02)
    flow(ms)
    $('time').value=String(Math.floor(ms))
    $('clock').textContent=stamp(ms)+' / '+stamp(length)
    if(k!==current){
      current=k
      buttons.forEach((b,n)=>b.setAttribute('aria-current',String(n===k)))
      $('prev').disabled=k<=0
      $('next').disabled=k===cues.length-1
      const bar=$('chapters'),b=buttons[k]
      if(b&&bar.scrollWidth>bar.clientWidth+1){
        bar.scrollLeft+=b.getBoundingClientRect().left-bar.getBoundingClientRect().left-bar.clientWidth/2+b.offsetWidth/2
      }
    }
    if(shown!==i){
      shown=i
      const f=frames[i]
      $('reading').textContent=step(f.step)+tr('   ·   最新指令 v','   ·   Latest v')+f.version+tr('   ·   机械臂 v','   ·   Arm v')+f.arm
      $('sourceTime').textContent=tr('相对第 4 句  ','From message 4  ')+(f.elapsed>=0?'+':'')+f.elapsed.toFixed(3)+' ms'
      inspect(f)
    }
  }
  function selectURL(key){
    const dest=new URL(location.href)
    dest.hash=key||''
    if($('pause').checked)dest.searchParams.set('pause','1')
    else dest.searchParams.delete('pause')
    if(dest.href!==location.href)history.replaceState(null,'',dest)
  }
  function go(ms){
    v.pause()
    until=Infinity
    ms=Math.max(0,Math.min(ms,length-1))
    v.currentTime=ms/1000
    shown=-1
    render(ms)
    selectURL(cues[current]?.key)
  }
  function chapter(i){
    follow=false
    manual=null
    go(cues[Math.max(0,Math.min(cues.length-1,i))].at+1)
  }
  function armPause(){
    const next=cues.find(c=>c.at>v.currentTime*1000+20)
    until=$('pause').checked&&next?next.at:Infinity
  }
  function update(){
    const ms=v.currentTime*1000
    if(!v.paused&&!v.seeking&&ms>=until){
      manual=null
      follow=false
      go(until+1)
      return
    }
    render(ms)
  }
  function tick(){
    update()
    if(!v.paused)animation=requestAnimationFrame(tick)
  }
  function toggle(){
    if(!v.paused){v.pause();return}
    if(v.ended||v.currentTime>v.duration-.02)go(0)
    manual=null
    follow=false
    shown=-1
    v.play().catch(showError)
  }
  function openHash(){
    const key=location.hash.slice(1)
    const cue=cues.findIndex(c=>c.key===key)
    if(cue!==-1)chapter(cue)
    else go(0)
  }
  $('time').max=String(length-1)
  $('time').oninput=e=>{manual=null;follow=false;go(Number(e.target.value))}
  $('pause').checked=url.searchParams.get('pause')==='1'
  $('pause').onchange=()=>{armPause();selectURL(cues[current]?.key)}
  $('speed').onchange=e=>{v.playbackRate=Number(e.target.value)}
  $('prev').onclick=()=>chapter(current-1)
  $('next').onclick=()=>chapter(current+1)
  $('play').onclick=$('surface').onclick=toggle
  $('lang').onclick=()=>{
    const dest=new URL(location.href)
    dest.searchParams.set('lang',tr('en','zh'))
    dest.hash=cues[current]?.key||''
    location.assign(dest)
  }
  for(const tab of document.querySelectorAll('#crop button'))tab.onclick=()=>{
    $('window').dataset.view=tab.dataset.view
    for(const b of $('crop').children)b.setAttribute('aria-pressed',String(b===tab))
  }
  $('max').onclick=async()=>{
    if(document.fullscreenElement){await document.exitFullscreen();return}
    const screen=matchMedia('(min-width:840px) and (min-height:585px)').matches?
      document.querySelector('main'):$('window')
    if(screen.requestFullscreen){
      try{await screen.requestFullscreen();return}catch{/* try native video below */}
    }
    if(v.webkitEnterFullscreen)v.webkitEnterFullscreen()
    else window.open(v.src,'_blank','noopener')
  }
  document.addEventListener('fullscreenchange',()=>{
    $('max').textContent=document.fullscreenElement?tr('退出全屏','Exit'):tr('全屏','Fullscreen')
    render(v.currentTime*1000)
  })
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.metaKey||e.ctrlKey||/^(INPUT|SELECT|BUTTON|SUMMARY|A)$/.test(e.target.tagName))return
    if(e.key==='ArrowRight')chapter(current+1)
    else if(e.key==='ArrowLeft')chapter(current-1)
    else if(e.key===' ')toggle()
    else return
    e.preventDefault()
  })
  v.addEventListener('play',()=>{
    $('play').textContent=tr('暂停','Pause')
    armPause()
    cancelAnimationFrame(animation)
    tick()
  })
  v.addEventListener('pause',()=>{
    $('play').textContent=v.ended?tr('重播','Replay'):tr('播放','Play')
    cancelAnimationFrame(animation)
    update()
    selectURL(cues[current]?.key)
  })
  for(const event of ['timeupdate','seeked','ended'])v.addEventListener(event,update)
  v.addEventListener('error',()=>showError(new Error(v.error?.message||'MP4')))
  v.addEventListener('loadedmetadata',openHash,{once:true})
  window.addEventListener('hashchange',openHash)
  window.addEventListener('resize',()=>{shown=-1;current=-2;render(v.currentTime*1000)})
  v.src=$('download').href='media/camera-decisions'+tr('','-en')+'.mp4'
}
Promise.all([get('pacing'),get('relay/trace')]).then(begin).catch(showError)
})()
