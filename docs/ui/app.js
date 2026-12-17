import { mountComparison } from './comparison.js'

const $ = (sel, parent = document) => parent.querySelector(sel)
const params = new URLSearchParams(location.search)
const zh = params.get('lang') !== 'en'
const t = (en, cn) => zh ? cn : en
document.documentElement.lang = t('en', 'zh-CN')
if (!zh) {
  document.querySelectorAll('[data-en]').forEach(el => { el.textContent = el.dataset.en })
  $('#guide').href = $('#guide').href.replace('RUNTIME.zh-CN.md', 'RUNTIME.md')
  $('#filters').setAttribute('aria-label', 'Select an environment')
}
$('#language').onclick = () => {
  const url = new URL(location.href)
  url.searchParams.set('lang', t('zh', 'en'))
  location.assign(url)
}
const load = async name => {
  const response = await fetch('data/' + name + '.json')
  if (!response.ok) throw new Error(name)
  return response.json()
}
function notice(error) {
  console.error(error)
  $('#notice').hidden = false
  $('#notice').textContent = t('Could not load a local file. Use ./run.sh preview and refresh.', '未能读取本地文件，请用 ./run.sh preview 启动并刷新。')
}
const stamp = seconds => [Math.floor(seconds / 60), seconds % 60].map(x => String(x).padStart(2, '0')).join(':')
const groups = [
  ['libero', 'LIBERO', 'Fast-RUA 9B · MuJoCo',
    t('Continuous Conversation', '连续对话'),
    t('Same final recording. Which item did the speaker ask for first?', '最后一句录音完全相同。还记得最开始要的是哪一件吗？')],
  ['robotwin', 'RoboTwin', 'GPT-6.3 Astra · SAPIEN',
    t('Change the Destination', '持物改向'),
    t('The robot is carrying the block when the destination changes. Watch the grip through the turn.', '改口时方块已经离开桌面。留意转向过程中夹爪有没有松开。')],
  ['dojo', 'RoboDojo', 'GPT-6.3 Astra · Isaac Sim',
    t('Undo and Replan', '撤销与重规划'),
    t('Put the first item back, release it and pick up the other one. The scene stays live throughout.', '放回第一件物品、松手，再拿起另一件。场景全程不重置。')]
]
const titles = {
  juice: t('Orange juice → Milk → Orange juice', '橙汁 → 牛奶 → 橙汁'),
  milk: t('Milk → Orange juice → Milk', '牛奶 → 橙汁 → 牛奶'),
  redirect: t('One arm · Left → Right', '单臂 · 左边 → 右边'),
  team: t('Two arms · Right → Left, then green', '双臂分工 · 右边 → 左边，再搬绿块'),
  car: t('Toy car → Shampoo', '玩具车 → 洗发水'),
  shampoo: t('Shampoo → Toy car', '洗发水 → 玩具车')
}
let active = null
let request = 0
const all = () => [...document.querySelectorAll('video')]
function stopPair() {
  ++request
  const pair = active
  active = null
  if (!pair) return
  cancelAnimationFrame(pair.tick)
  pair.players.forEach(v => { v.pause(); v.muted = false })
  pair.refresh()
}
function solo(video) {
  if (active && !active.players.includes(video)) stopPair()
  all().filter(v => v !== video && !active?.players.includes(v)).forEach(v => v.pause())
}
const trailer = $('#trailer')
const startFilm = $('#play-film')
trailer.controls = false
startFilm.hidden = false
startFilm.onclick = () => {
  trailer.controls = true
  startFilm.hidden = true
  trailer.play().catch(() => { startFilm.hidden = false })
}
trailer.addEventListener('play', () => {
  startFilm.hidden = true
  trailer.controls = true
  solo(trailer)
})
trailer.addEventListener('ended', () => {
  trailer.controls = false
  startFilm.hidden = false
})

// Seek both movies to their own speech clock. Never trim or accelerate either source.
function readyAt(video, seconds) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(new Error('Video seek timed out')), 18000)
    function finish(error) {
      clearTimeout(timer)
      video.removeEventListener('loadedmetadata', seek)
      video.removeEventListener('seeked', check)
      video.removeEventListener('canplay', check)
      video.removeEventListener('error', fail)
      if (error) reject(error)
      else resolve()
    }
    function fail() { finish(video.error) }
    function check() {
      if (!video.seeking && video.readyState >= 3 && Math.abs(video.currentTime - seconds) < .08) finish()
    }
    function seek() {
      video.currentTime = seconds
      check()
    }
    video.addEventListener('error', fail)
    video.addEventListener('seeked', check)
    video.addEventListener('canplay', check)
    if (video.readyState >= 1) seek()
    else {
      video.addEventListener('loadedmetadata', seek)
      video.preload = 'auto'
      video.load()
    }
  })
}

function attachPair(container, episodes) {
  const players = [...container.querySelectorAll('video')]
  const sync = $('.sync', container)
  const sound = $('.sound', container)
  const starts = episodes.map(e => e.voices[1].onset / 1000 - 1)
  let audible = 0
  const pair = {players, refresh, started: false}
  function refresh() {
    sync.textContent = active === pair ? t('Pause both', '同时暂停') : t('Play at correction', '对齐改口播放')
    sound.hidden = active !== pair
    sound.textContent = audible ? t('Audio · B', '声音 · B') : t('Audio · A', '声音 · A')
    sound.title = t('Switch audio track', '切换声音')
    if (active === pair) players.forEach((v, i) => { v.muted = i !== audible })
  }
  refresh()
  sound.onclick = () => { audible = 1 - audible; refresh() }
  const end = () => { if (active === pair && pair.started) stopPair() }
  players.forEach((video, i) => {
    video.addEventListener('play', () => solo(video))
    video.addEventListener('ended', end)
    video.addEventListener('pause', () => { if (video.paused) end() })
    video.addEventListener('volumechange', () => {
      if (active === pair && !video.muted && audible !== i) { audible = i; refresh() }
    })
  })
  sync.onclick = async () => {
    if (active === pair) return stopPair()
    stopPair()
    all().forEach(v => v.pause())
    const id = request
    pair.started = false
    active = pair
    refresh()
    try {
      players.forEach(v => { v.playbackRate = 1 })
      await Promise.all(players.map((v, i) => readyAt(v, starts[i])))
      if (id !== request) return
      await Promise.all(players.map(v => v.play()))
      if (id !== request) return
      pair.started = true
      function align() {
        if (active !== pair) return
        const [a, b] = players
        if (a.ended || b.ended) return stopPair()
        const elapsed = a.currentTime - starts[0]
        if (!a.seeking && !b.seeking && Math.abs(elapsed - (b.currentTime - starts[1])) > .16) {
          b.currentTime = Math.max(0, starts[1] + elapsed)
        }
        pair.tick = requestAnimationFrame(align)
      }
      align()
    } catch (error) {
      if (id === request) { stopPair(); notice(error) }
    }
  }
}

function card(episode, i) {
  const {id, audio, voices, file, fps, frames} = episode
  const card = document.createElement('article')
  const sub = audio === 'en' ? 'zh' : 'en'
  const title = (i ? 'B　' : 'A　') + titles[id]
  card.className = 'card'
  card.innerHTML = `
    <video id="${id}" controls playsinline preload="none" src="media/${file}" poster="media/${id}-still.webp">
      <track kind="subtitles" srclang="${sub}" label="${sub === 'en' ? 'English' : '中文'}" src="media/${id}.${sub}.vtt" ${sub === t('en', 'zh') ? 'default' : ''}>
    </video>
    <h4></h4>
    <p class="meta"><span>${stamp(Math.round(frames / fps))}　·　${audio === 'zh' ? t('Mandarin', '中文') : t('English', '英文')}　·　1080p</span>
      <a href="media/${file}" download>${t('Download', '下载')}</a></p>
    <div class="steps"></div>
    <details>
      <summary>${t('Inspect voice and model output', '查看语音和模型原文')}</summary>
      <div class="steps">
        <button class="prev">${t('−1 frame', '上一帧')}</button>
        <button class="next">${t('+1 frame', '下一帧')}</button>
        <output class="frame"></output>
      </div>
      <p class="kicker">${t('Latest speech', '最近一句语音')}</p><p class="caption"></p>
      <p class="kicker">${t('Model output so far', '截至此刻的模型输出')}</p><pre class="raw"></pre>
      <p class="kicker">${t('Last command started', '最近启动的命令')}</p><pre class="action"></pre>
      <a href="data/${id}.json">${t('Open full trace', '完整记录')}</a>
    </details>`
  $('h4', card).textContent = title
  const video = $('video', card)
  video.setAttribute('aria-label', title)
  const details = $('details', card)
  const buttons = voices.map((voice, index) => {
    const button = document.createElement('button')
    button.textContent = stamp(Math.floor(voice.onset / 1000)) + ' · ' + (index ? t('Edit ', '改口 ') + index : t('Start', '开口'))
    button.title = voice[t('en', 'zh')]
    button.onclick = () => {
      stopPair()
      solo(video)
      video.currentTime = Math.max(0, voice.onset / 1000 - .4)
      video.play().catch(notice)
    }
    $('.steps', card).append(button)
    return button
  })
  let trace
  const frame = () => Math.min(frames - 1, Math.max(0, Math.floor(video.currentTime * fps + 1e-5)))
  const last = (list, predicate) => {
    for (let i = list.length - 1; i >= 0; i--) if (predicate(list[i])) return list[i]
  }
  function update() {
    const position = video.currentTime * 1000
    const voice = last(voices, v => v.onset <= position)
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(voice === voices[i])))
    if (!details.open || !trace) return
    $('.frame', card).textContent = (frame() + 1) + ' / ' + frames
    const job = last(trace.jobs, j => j.begin <= position)
    const command = last(trace.commands, cmd => cmd.at <= position)
    $('.caption', card).textContent = voice?.[t('en', 'zh')] ?? '—'
    const output = $('.raw', card)
    const value = job?.deltas?.filter(d => d[0] <= position).map(d => d[1]).join('') || '—'
    if (output.textContent !== value) {
      output.textContent = value
      output.scrollTop = output.scrollHeight
    }
    $('.action', card).textContent = command ? '#' + command.step + '  ' + command.line : '—'
  }
  details.addEventListener('toggle', async () => {
    if (!details.open) return
    try { trace ??= await load(id); update() } catch (error) { notice(error) }
  })
  for (const [name, diff] of [['prev', -1], ['next', 1]]) {
    $('.' + name, card).onclick = () => {
      stopPair()
      video.pause()
      const target = Math.min(frames - 1, Math.max(0, frame() + diff))
      video.currentTime = (target + .5) / fps
    }
  }
  for (const event of ['loadedmetadata', 'timeupdate', 'seeked', 'pause']) video.addEventListener(event, update)
  return card
}
function mountDemos(episodes) {
  groups.forEach(([scene, name, model, heading, note], i) => {
    const pair = episodes.filter(e => e.scene === scene)
    const section = document.createElement('section')
    section.id = scene
    section.className = 'bench'
    section.innerHTML = `
      <p class="eyebrow">0${i + 1}　/　${name}　 ·　${model}</p>
      <div class="section-top"><h3>${heading}</h3><div class="pair-buttons">
        <button class="sync accent"></button><button class="sound"></button>
      </div></div>
      <p class="bench-note">${note}</p><div class="pair"></div>`
    $('.pair', section).append(...pair.map(card))
    $('#pairs').append(section)
    attachPair(section, pair)
  })
  const panels = [...document.querySelectorAll('.bench')]
  function selectGroup() {
    const id = location.hash.slice(1)
    const group = panels.find(el => el.id === id)
    const filter = group?.id ?? 'demos'
    if ($('#pairs').dataset.filter !== filter) {
      stopPair()
      panels.forEach(el => {
        el.hidden = Boolean(group && el !== group)
        if (el.hidden) el.querySelectorAll('video').forEach(video => video.pause())
      })
      $('#pairs').dataset.filter = filter
      document.querySelectorAll('#filters a').forEach(link => {
        if (link.hash === '#' + filter) link.setAttribute('aria-current', 'true')
        else link.removeAttribute('aria-current')
      })
    }
    const target = group ? $('#filters') : document.getElementById(id)
    if (target) target.scrollIntoView()
  }
  window.addEventListener('hashchange', selectGroup)
  selectGroup()
}

try {
  const [episodes, study, motion] = await Promise.all(['episodes', 'comparison', 'movement'].map(load))
  mountDemos(episodes)
  mountComparison(study.pairs, motion, t)
} catch (error) { notice(error) }
