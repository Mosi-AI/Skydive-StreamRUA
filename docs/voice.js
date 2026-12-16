'use strict'
;(() => {
  const url = new URL(location.href)
  const archive = /^#(D\d\d|action|step|display|long|inside|demos|decisions|probe|branches|layouts|results|setup|boomerang|story|inspection|cut|straight|trial|case|compare|chapter|film|runs|motion|branch|layout)(?:[-/]|$)/i
  function routeOldLinks() {
    const oldPage = archive.test(location.hash) ? 'reference.html'
      : url.searchParams.has('at') || /^#(demo|io|run)(?:$|[-/])/.test(location.hash) ? 'history.html' : ''
    if (oldPage) location.replace(oldPage + location.search + location.hash)
    return oldPage
  }
  if (routeOldLinks()) return
  addEventListener('hashchange', routeOldLinks)

  const $ = id => document.getElementById(id)
  const pick = selector => [...document.querySelectorAll(selector)]
  const film = $('film'), begin = $('begin')
  const playIcon = 'M4 2v16l14-8z', pauseIcon = 'M4 2h4v16H4zM12 2h4v16h-4z'
  const clock = t => Math.floor(t/60) + ':' + String(Math.floor(t%60)).padStart(2,'0')
  film.controls = false
  function controls() {
    const muted = film.muted || film.volume === 0
    const playing = !film.paused && !film.ended
    $('play').querySelector('path').setAttribute('d',playing ? pauseIcon : playIcon)
    $('wave').setAttribute('d',muted ? 'M16 9l6 6M22 9l-6 6' : 'M15 8q4 4 0 8M18 5q7 7 0 14')
    function name(key,label) {
      $(key).title = label
      $(key).setAttribute('aria-label',label)
    }
    name('play',playing ? say('暂停','Pause') : say('播放','Play'))
    name('sound',muted ? say('打开声音','Unmute') : say('静音','Mute'))
    name('expand',document.fullscreenElement ? say('退出全屏','Exit full screen') : say('全屏','Full screen'))
    name('seek',say('播放位置','Seek'))
  }
  const catalog = window.StreamRUAFilms
  const english = pick('[data-zh]').map(node => [node, node.textContent])
  const requested = url.searchParams.get('demo')
  let current = Object.hasOwn(catalog, requested) ? requested : 'libero'
  let en = url.searchParams.has('lang') ? url.searchParams.get('lang') !== 'zh' : !navigator.language.startsWith('zh')
  let serial = 0, points = [], started = false
  const say = (zh, english) => en ? english : zh
  const seconds = ms => (ms / 1000).toFixed(3) + ' s'
  const step = n => say('第 ' + n + ' 步', 'Step ' + n)
  const text = (id, value) => { $(id).textContent = value }
  function labels() {
    document.documentElement.lang = en ? 'en' : 'zh-CN'
    document.title = say('StreamRUA · 语音改口实录', 'StreamRUA · Voice corrections in motion')
    for (const [node, original] of english) node.textContent = en ? original : node.dataset.zh
    text('language', say('English', '中文'))
    $('language').lang = en ? 'zh-CN' : 'en'
    $('archive').href = 'history.html?lang=' + (en ? 'en' : 'zh')
    $('sync').href = 'bench/showcase/StreamRUA-Sync.html?lang=' + (en ? 'en' : 'zh')
  }
  function timeline() {
    const now = Math.round(1000 * film.currentTime)
    $('seek').value = String(film.currentTime)
    $('seek').style.setProperty('--p', Math.min(100,100*now/catalog[current].duration)+'%')
    text('elapsed',clock(film.currentTime))
    const active = points.reduce((k, t, i) => t <= now + 5 ? i : k, 0)
    pick('[data-jump]').forEach((button, i) => {
      if (i === active) button.setAttribute('aria-current','step')
      else button.removeAttribute('aria-current')
    })
  }
  function play(loud=false) {
    if (loud) {
      film.muted = false
      if (!film.volume) film.volume = 1
    }
    const ticket = serial
    film.play().catch(err => {
      if (ticket === serial && err.name !== 'AbortError') begin.hidden = false
    })
  }
  function select(id, resume=false, offset=0) {
    const d = catalog[id]
    if (!d) return
    const ticket = ++serial
    current = id
    const lang = en ? 'en' : 'zh'
    const bench = d.file.startsWith('bench-')
    const base = 'media/' + d.file
    const suffix = bench ? '-' + lang : (en ? '-en' : '')
    const src = base + suffix + '.mp4'
    const rapid = id === 'rapid' || id === 'host'
    const description = id === 'robotwin' ? say('红方块抬高 11.51 厘米','Red block lifted 11.51 cm')
      : id === 'robodojo' ? say('玩具车抬高 10.01 厘米','Toy car lifted 10.01 cm')
      : id === 'reverse' ? say('橙汁放入篮中','Orange juice in basket')
      : rapid ? say('连改三次，牛奶入篮','Three edits, milk in basket')
      : say('牛奶放入篮中','Milk in basket')
    film.pause()
    $('problem').hidden = true
    $('download').href = src
    film.poster = base.replace('camera-stream-real','camera-stream') + '-cover' + suffix + '.webp'
    film.setAttribute('aria-label',d.model + ' · ' + description)
    started = offset > 0
    begin.hidden = started || resume
    points = [0, Math.max(0,d.voices[1]-200), Math.max(d.revision,d.at-430),d.duration-3150]
    film.onloadedmetadata = () => {
      if (serial !== ticket) return
      if (offset > 0) film.currentTime = Math.min(offset,film.duration)
      timeline()
    }
    film.src = src
    $('seek').max = String(d.duration / 1000)
    text('length',clock(d.duration/1000))
    film.load()
    if (resume) play()
    pick('.case').forEach(button => button.setAttribute('aria-pressed',String(button.dataset.case === id)))
    $('more').value = bench ? '' : id
    text('timing',d.model + '  ·  ' + step(d.edit) + ' → ' + d.takeover)
    text('outcome',description)
    text('clock',say(
      '运动耗时 ' + d.wall.toFixed(2) + ' 秒，仿真时间 ' + d.sim.toFixed(2) + ' 秒。',
      'Motion took ' + d.wall.toFixed(2) + ' s on the host and ' + d.sim.toFixed(2) + ' s in simulation.'))
    text('mode',d.host ? say('原速实录','Host speed') : say('变速回放，语音原速','Guided playback · original speech speed'))
    text('origin',say('计时从收到' + (rapid ? '最后一次' : '') + '改口文本开始，使用实际耗时。','Host time from the ' + (rapid ? 'final ' : '') + 'recognized correction.'))
    text('edit',step(d.edit))
    text('delta','+' + seconds(d.inference))
    text('takeover','+' + seconds(d.control))
    text('turn','+' + seconds(d.turn))
    text('first',d.firstAction)
    text('next',d.action)
    const overlap = say('新动作生成期间，机械臂继续移动了 ' + d.before + ' 步。第 ' + d.takeover + ' 步起执行新动作。',
      'The arm kept moving for ' + d.before + ' ticks during inference. The new command took over at step ' + d.takeover + '.')
    text('detail',(rapid ? say('中间两次改口未接管。','The two intermediate requests never took control. ') : '') + overlap)
    url.searchParams.set('demo',id)
    url.searchParams.set('lang',lang)
    url.hash = location.hash
    if (location.protocol !== 'file:') history.replaceState(null,'',url)
    timeline()
    controls()
  }
  film.addEventListener('timeupdate',timeline)
  film.addEventListener('playing',()=>{started=true;begin.hidden=true})
  film.addEventListener('play',()=>{begin.hidden=true})
  film.addEventListener('ended',()=>{started=false;begin.hidden=false})
  film.addEventListener('error',()=>{if(film.error){$('problem').hidden=false;begin.hidden=true}})
  begin.addEventListener('click',()=>{if (film.ended) film.currentTime=0; play(true)})
  function toggle() { if (film.paused) play(); else film.pause() }
  film.addEventListener('click',toggle)
  $('play').addEventListener('click',toggle)
  $('seek').addEventListener('input',()=>{
    film.currentTime = Number($('seek').value)
    begin.hidden = true
    timeline()
  })
  $('sound').addEventListener('click',()=>{
    film.muted = !film.muted
    if (!film.volume) {film.volume=1;film.muted=false}
  })
  $('expand').addEventListener('click',async()=>{
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else if ($('player').requestFullscreen) await $('player').requestFullscreen()
      else if (film.webkitEnterFullscreen) film.webkitEnterFullscreen()
      else window.open(film.src,'_blank','noopener')
    } catch { film.controls = true }
  })
  for (const event of ['play','pause','volumechange','ended']) film.addEventListener(event,controls)
  document.addEventListener('fullscreenchange',controls)
  document.addEventListener('keydown',event=>{
    if (event.altKey || event.metaKey || event.ctrlKey || event.target !== document.body) return
    if (event.code==='Space') {event.preventDefault();toggle()}
    if (event.code==='ArrowLeft'||event.code==='ArrowRight') {
      event.preventDefault()
      film.currentTime = Math.max(0,Math.min(film.duration,film.currentTime+(event.code==='ArrowRight'?1:-1)))
      begin.hidden = true
    }
  })
  pick('.case').forEach(btn => btn.addEventListener('click',()=> select(btn.dataset.case,true)))
  $('more').addEventListener('change',()=>select($('more').value,true))
  pick('[data-jump]').forEach((btn,i)=>btn.addEventListener('click',()=>{
    film.currentTime = points[i]/1000
    play(i===1 || !started)
  }))
  $('language').addEventListener('click',()=>{
    en = !en
    labels()
    select(current,!film.paused,film.currentTime)
  })
  labels()
  select(current)
})()
