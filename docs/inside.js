;(() => {
  'use strict'
  const $ = id => document.getElementById(id)
  const player = $('movie')
  const params = new URLSearchParams(location.search)
  const zh = params.get('lang') !== 'en'
  const lang = zh ? 'zh' : 'en'
  const t = (en,cn) => zh ? cn : en
  const main = 'reference.html?lang='+lang
  if(!zh){
    document.documentElement.lang='en'
    document.title='The first 471 milliseconds · Skydive StreamRUA'
    for(const el of document.querySelectorAll('[data-en]'))el.textContent=el.dataset.en
    $('language').textContent='中文'
  }
  $('home').href=main
  $('language').onclick=()=>{
    const url=new URL(location.href)
    url.searchParams.set('lang',t('zh','en'))
    url.hash=location.hash.startsWith('#time/')?$('clockLink').hash:'t'+Math.round(1000*player.currentTime)
    location.assign(url)
  }
  function label(ms){
    const sec=Math.floor(ms/1000)
    return Math.floor(sec/60)+':'+String(sec%60).padStart(2,'0')
  }
  const data=window.DECISIONS
  const choices=[['D05',2],['D05',1],['D08',1],['D08',2],['D08',3],['D07',1],['D07',2]]
  const req=$('request')
  for(const [key,v] of choices){
    const c=data.episodes[key].commands.find(x=>x.version===v)
    req.add(new Option(key+'   /   v'+v+'   ·   '+t('Request ','推理请求 ')+'#'+c.seq,key+'-'+v))
  }
  let view='vision'
  function present(){
    const [key,version]=req.value.split('-')
    const c=data.episodes[key].commands.find(x=>x.version===+version)
    $('user').textContent='“'+c.instruction+'”'
    $('inspect').href=main+'#action/'+key+'/'+version+'/1'+(c.accepted?'/'+c.commit_step:'')
    $('pictures').replaceChildren()
    for(const [i,digest] of c.rgb_sha256.entries()){
      const {path,width,height}=data.images[digest]
      const img=new Image(width,height)
      img.alt=i?t('Crop ','特写 ')+i:t('Scene','全景')
      img.src=path
      const a=document.createElement('a')
      a.href=path
      const name = i?img.alt+' · '+(c.proposals[i-1].body==='milk_1'?t('Milk','牛奶'):t('Juice','橙汁')):img.alt+'   '+width+' × '+height+'   ·   '+t('Step ','物理步 ')+c.step
      a.append(img,document.createTextNode(name))
      $('pictures').append(a)
    }
    for(const b of document.querySelectorAll('[data-view]'))b.setAttribute('aria-pressed',String(b.dataset.view===view))
    const p=c.program
    $('prompt').textContent=view==='vision'?c.prompt:view==='motion'?p.prompt:p.text
    $('prompt').scrollTop=0
    $('selection').textContent=view==='vision'
      ? t('Visual choice ','视觉选择 ')+c.selected+'   ·   '+c.token_count+' tokens   ·   '+c.forward_ms.toFixed(1)+' ms'
      : view==='motion'
      ? p.prompt_tokens+' tokens   ·   '+t('Simulator coordinates, calibrated Z and four examples','仿真 XY 坐标、标定高度和四个示例')
      : p.tokens+' tokens   ·   '+(c.accepted?t('First applied at step ','首次执行于第 ')+c.commit_step+t('',' 步'):t('Stale result discarded. Zero control steps.','版本过期，已丢弃，执行步数为零。'))
  }
  let follow=true
  const following=enabled=>{
    follow=enabled
    $('follow').setAttribute('aria-pressed',String(enabled))
  }
  req.onchange=()=>{following(false);present()}
  for(const b of document.querySelectorAll('[data-view]'))b.onclick=()=>{following(false);view=b.dataset.view;present()}
  present()
  let viewer
  function diagram(name){
    for(const b of document.querySelectorAll('[data-diagram]'))b.setAttribute('aria-pressed',String(b.dataset.diagram===name))
    $('stillLink').href=$('still').src='media/inside-'+name+'.webp'
    if(viewer)viewer.select({lanes:'D05',burst:'D08',voice:'D07'}[name])
  }
  for(const b of document.querySelectorAll('[data-diagram]'))b.onclick=()=>{player.pause();diagram(b.dataset.diagram)}
  $('goClock').onclick=()=>player.pause()
  diagram('lanes')
  function ready([plan,details]){
    viewer=window.createLaneViewer(plan,details,t,id=>{
      following(false)
      view='vision'
      req.value=id
      present()
    })
    const rows=plan.chapters
    const utterances=plan.cues
    const seekpoints = new Map([...rows,...utterances].map(r=>[r.key,r.start]))
    const at=key=>seekpoints.get(key)??(/^t[0-9]{1,7}$/.test(key)?Math.min(+key.slice(1),plan.duration_ms-100):0)
    function jump(key,play=true,save=true){
      const ms=at(key)
      following(true)
      if(save)history.replaceState(null,'','#'+key)
      player.currentTime=ms/1000
      if (play) player.play().catch(()=>{})
      if(play&&(player.getBoundingClientRect().top<0||player.getBoundingClientRect().bottom>innerHeight)){
        player.scrollIntoView({block:'nearest'})
      }
      sync(ms)
    }
    for(const [index,c] of rows.entries()){
      const button=document.createElement('button')
      const time=document.createElement('time')
      time.textContent=label(c.start)
      button.append(time,document.createTextNode(c[lang]))
      button.dataset.chapter=c.key
      button.onclick=()=>jump(c.key)
      $('chapters').append(button)
      const marker=document.createElement('button')
      marker.style.flex=String(c.end-c.start)
      marker.setAttribute('aria-label',c[lang])
      marker.title=label(c.start)+'   '+c[lang]
      marker.onclick=button.onclick
      $('cuts').append(marker)
    }
    for(const c of utterances){
      const line=document.createElement('button')
      const time=document.createElement('time')
      time.textContent=label(c.start)
      line.append(time,document.createTextNode(c[lang]))
      line.onclick=()=>jump(c.key)
      $('speech').append(line)
    }
    function highlight(el,current){
      if(current)el.setAttribute('aria-current','true')
      else el.removeAttribute('aria-current')
    }
    let current=-1,spoken=-1
    function sync(ms=player.currentTime*1000){
      const i=Math.max(0,rows.findLastIndex(c=>c.start<=ms+.5))
      if(i!==current){
        current=i
        ;[...$('chapters').children].forEach((b,n)=>{
          highlight(b,n===i)
          const piece=$('cuts').children[n]
          piece.dataset.seen=String(n<i)
          highlight(piece,n===i)
        })
        const chapter=rows[i]
        $('position').textContent=String(i+1).padStart(2,'0')+' / '+rows.length+'   ·   '+label(plan.duration_ms)
        diagram(chapter.case==='D08'?'burst':chapter.case==='D07'?'voice':'lanes')
      }
      if(follow){
        const key=rows[i].key
        const which=key==='i'?(ms>=at('i6')?'D08-3':'D08-2'):key==='j'?'D07-2':'D05-2'
        const next={e:ms>=at('e4c')?'result':'motion',f:'result',g:'result',h:'result',i:'result'}[key]||'vision'
        if(req.value!==which||view!==next){
          req.value=which
          view=next
          present()
        }
      }
      const j=utterances.findLastIndex(c=>c.start<=ms+.5)
      if(j!==spoken){
        if(spoken>=0)highlight($('speech').children[spoken],false)
        spoken=j
        if(j>=0)highlight($('speech').children[j],true)
      }
    }
    player.addEventListener('timeupdate',()=>sync())
    $('follow').onclick=()=>{following(!follow);if(follow)sync()}
    player.addEventListener('seeked',()=>sync())
    for(const b of document.querySelectorAll('[data-seek]'))b.onclick=()=>jump(b.dataset.seek)
    function route(){
      const key=location.hash.slice(1)
      const match=key.match(/^time\/(D05|D07|D08)\/(-?\d{1,7})$/)
      if(match){
        const id=match[1]
        jump({D05:'c',D07:'j4',D08:'i'}[id],false,false)
        diagram(viewer.tabs[id])
        viewer.select(id,Number(match[2])/1000)
        $('timing').scrollIntoView({block:'start'})
      }else if(key==='timing'||key==='inputs'){
        sync()
        $(key).scrollIntoView({block:'start'})
      }else if(key)jump(key,false,false)
      else sync()
    }
    window.addEventListener('hashchange',route)
    function initial(){
      if(!zh)player.textTracks[0].mode='showing'
      route()
      document.documentElement.dataset.ready='true'
    }
    if(player.readyState>=1)initial()
    else player.addEventListener('loadedmetadata',initial,{once:true})
  }
  Promise.all(['inside','handover'].map(name=>fetch('data/'+name+'.json').then(r=>r.json()))).then(ready).catch(()=>{
    $('message').textContent=t('Chapter data could not load. Open the loopback preview to use the chapter controls.','章节数据加载失败，请通过本机预览打开。')
    $('message').hidden=false
  })
})()
