const $ = id => document.getElementById(id)
const titles = {
  breakfast: ['LIBERO', 'MuJoCo', '帮我收拾一下早餐', 'Clear the breakfast table', 'zh'],
  juice: ['LIBERO', 'MuJoCo', '还是拿最开始说的橙汁', 'Back to orange juice', 'zh'],
  milk: ['LIBERO', 'MuJoCo', '换个顺序，先说牛奶', 'Milk came first', 'zh'],
  redirect: ['RoboTwin', 'SAPIEN', '拿稳了，换到右边', 'Change the destination', 'zh'],
  team: ['RoboTwin', 'SAPIEN', '两只手分工，分别放好', 'Two arms, two deliveries', 'en'],
  car: ['RoboDojo', 'Isaac Sim', '把玩具车放回原位', 'Return the toy car', 'zh'],
  shampoo: ['RoboDojo', 'Isaac Sim', '放回洗发水，再拿玩具车', 'Put the shampoo back', 'en']
}
const get = async url => {
  const r=await fetch(url)
  if (!r.ok) throw Error(r.status+' '+url)
  return r.json()
}
const folder = key => key==='breakfast' ? 'v05/breakfast/' : 'v05/demos/'+key+'/'
const image = key => folder(key)+(key==='breakfast'?'cover.webp':'poster.webp')
const stamp = seconds => {
  const s = Math.round(seconds)
  return [Math.floor(s/60),s%60].map(i=>String(i).padStart(2,'0')).join(':')
}
const node = (tag, text) => {
  const n=document.createElement(tag)
  if (text) n.textContent=text
  return n
}

export async function prepare(params, inspectTick) {
  const manifest = await get('v05/demos/library.json')
  const list = ['breakfast',...manifest.available]
  const choice=params.get('demo')
  const id=list.includes(choice)?choice:'breakfast'
  const base=folder(id)
  const [audit,film]=await Promise.all([get(base+'audit.json'),get(base+'film.json')])
  const [scene,engine,zh,en,language]=titles[id]
  const mp4=base+(id==='breakfast'?'breakfast.mp4':'replay.mp4')
  $('film').poster=image(id)
  $('film').src=mp4
  $('film').setAttribute('aria-label',scene)
  document.querySelector('.layout').setAttribute('aria-label',scene)
  $('scene').textContent=(scene+'   /   '+engine).toUpperCase()
  $('download').href=mp4
  $('trace').href=base+'trace.json'
  $('audit').href=base+'audit.json'
  document.body.dataset.scene=id
  if (id!=='breakfast') {
    $('summary').hidden=false
    $('overlap').textContent=(100*audit.metrics.model_fraction_in_motion).toFixed(1)+'%'
    $('executed').textContent=audit.evidence.executed
    $('ahead').textContent=audit.lookahead
  }
  const cards=[]
  for (const key of list) {
    const [bench,,cn,eg]=titles[key]
    const link=node('a')
    link.className='episode'
    const screen=node('div')
    const img=node('img')
    img.alt=''
    img.src=image(key)
    img.loading='lazy'
    const meta=node('span',bench)
    const name=node('h3')
    const duration=key==='breakfast'?manifest.feature:manifest.durations[key]
    const timer=node('time',stamp(duration))
    screen.append(img,timer)
    let badge
    if (manifest.outcomes?.[key]===false) {
      badge=node('b')
      badge.className='missed'
      screen.append(badge)
    }
    link.append(screen,meta,name)
    if (key===id) link.setAttribute('aria-current','page')
    cards.push({link,name,key,cn,eg,badge})
    $('cards').append(link)
  }
  const notes={
    breakfast:['牛奶抬起后有 1.93 秒等待。','The 1.93 s wait after lifting the milk remains in the film.'],
    team:['双臂碰撞预检拒绝过一条动作。模型收到反馈后让左臂避让。','A collision check rejected one motion. The model moved the left arm clear.']
  }
  const score=audit.score
  let checkpoint
  if (score?.checks?.new_stable_grasp===false && score.second_min_final_lift_mm<score.limits.lift_mm) {
    const measured=score.second_min_final_lift_mm.toFixed(2)
    const target=score.limits.lift_mm
    notes[id]=[
      '最后 '+score.limits.stable_ticks+' 个控制步内，洗发水瓶底最低抬升 '+measured+' mm，要求至少 '+target+' mm。',
      'Minimum lift of the bottle base over the last '+score.limits.stable_ticks+' control ticks was '+measured+' mm. The task requires '+target+' mm.'
    ]
    checkpoint={tick:-score.limits.stable_ticks, label:['查看末段夹持','Inspect the final grasp']}
  } else if (score?.checks?.holding_at_undo===false && score.checks.carry===false) {
    const height=score.undo_lift_mm.toFixed(2), travel=score.undo_toward_operator_mm.toFixed(2)
    notes[id]=[
      '撤销语音开始时，洗发水瓶底抬升 '+height+' mm，向用户移动 '+travel+' mm，分别要求至少 '+score.limits.lift_mm+' 和 '+score.limits.carry_mm+' mm。',
      'At the start of the undo request the bottle base had risen '+height+' mm and moved '+travel+' mm toward the user. The minimum distances are '+score.limits.lift_mm+' and '+score.limits.carry_mm+' mm.'
    ]
    checkpoint={tick:score.speech_ticks[1], label:['查看撤销时刻','Inspect the undo request']}
  }
  const voice=language==='zh'?['中文原声','Mandarin audio']:['英文原声','English audio']
  const follow=$('follow')
  return {
    base,
    stream(latest, action, english, multiple) {
      $('owner').textContent=action ? ' · #'+action.seq+' / '+(english?'action ':'动作 ')+(action.index+1) : ''
      $('subframe').hidden=!multiple
      follow.disabled=!action
      return action && follow.getAttribute('aria-pressed')==='true' ? action.seq : latest?.seq
    },
    translate(english) {
      const label=english?en:zh
      $('chart').src='v05/demos/performance.'+(english?'en':'zh')+'.svg'
      $('chart').alt=english?'Median time to physical takeover, 6.604 s serial and 4.396 s streaming':'语音开口至实际接管的中位数，串行 6.604 秒，流式 4.396 秒'
      document.title=label+' · Skydive StreamRUA'
      $('title').textContent=label
      const l=Number(english)
      $('caption').textContent=stamp(film.duration)+'   ·   '+voice[l]+'   ·   '+(english?'Uncut':'全程原速')
      $('result').textContent=audit.success?(english?'Passed':'通过'):(english?'Incomplete':'未通过')
      $('result').classList.toggle('missed',!audit.success)
      const note=$('note')
      note.textContent=(english?note.dataset.en:note.dataset.zh)+(notes[id]?' '+notes[id][l]:'')
      if (checkpoint) {
        const jump=node('button',checkpoint.label[l])
        jump.type='button'
        jump.onclick=()=>inspectTick(checkpoint.tick)
        note.append(' ',jump)
      }
      for (const card of cards) {
        const arg=card.key==='breakfast'?'':'demo='+card.key
        const query=[arg,english?'lang=en':''].filter(Boolean).join('&')
        card.link.href='v05-showcase.html'+(query?'?'+query:'')
        card.name.textContent=english?card.eg:card.cn
        if (card.badge) card.badge.textContent=english?'Incomplete':'未通过'
      }
      const current = new URL(location.href)
      if (english) current.searchParams.set('lang','en')
      else current.searchParams.delete('lang')
      history.replaceState({},'',current)
    }
  }
}
