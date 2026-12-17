// All coordinates come from measured feedback. The scrubber works on the host clock.
export function mountComparison(pairs, motion, t) {
  const byId = id => document.getElementById(id)
  const svg = byId('graph')
  const clock = byId('clock')
  const choice = byId('seed')
  const play = byId('replay')
  const modes = ['serial', 'stream']
  const names = [t('Serial', '串行'), t('Streaming', '流式')]
  const colors = ['#ffb785', '#8ff4ca']
  const ms = motion.sample_ms
  let row, samples, running, timer, origin, mapX, mapY
  const seconds = time => (time / 1000).toFixed(3) + ' s'
  function node(tag, attrs, text = '') {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag)
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value)
    el.textContent = text
    svg.append(el)
    return el
  }
  const line = (x1, y1, x2, y2, stroke, attrs) => node('line', { x1, y1, x2, y2, stroke, ...attrs })
  function draw() {
    const w = svg.clientWidth
    const h = svg.clientHeight
    const xmax = Number(clock.max)
    const values = [...samples.serial, ...samples.stream]
    const ymin = Math.floor(Math.min(...values) / 50) * 50
    const ymax = Math.max(50, Math.ceil(Math.max(...values) / 50) * 50)
    mapX = time => 51 + (w - 70) * time / xmax
    mapY = value => h - 31 - (h - 48) * (value - ymin) / (ymax - ymin)
    svg.replaceChildren()
    svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h)
    for (let y = ymin; y <= ymax; y += 50) {
      line(51, mapY(y), w - 19, mapY(y), y === 0 ? '#658283' : '#27373b')
      node('text', { x: 42, y: mapY(y) + 4, 'text-anchor': 'end' }, y === 0 ? '0 mm' : (y > 0 ? '+' : '') + y)
    }
    for (const x of w > 520 ? [0, 2, 4, 6, 8, 10, 11] : [0, 3, 6, 9, 11]) {
      node('text', { x: mapX(x * 1000), y: h - 6, 'text-anchor': 'middle' }, x + ' s')
    }
    modes.forEach((mode, i) => {
      const x = mapX(row[mode].control)
      line(x, 10, x, h - 31, colors[i], {'stroke-dasharray': '5 5', opacity: .75})
      node('polyline', {
        points: samples[mode].map((v, j) => mapX(j * ms).toFixed(2) + ',' + mapY(v).toFixed(2)).join(' '),
        fill: 'none', stroke: colors[i], 'stroke-width': 2.8, 'stroke-linejoin': 'round'
      })
    })
    line(0, 10, 0, h - 31, '#f6fcfc', { id: 'cursor', opacity: .65 })
    modes.forEach((mode, i) => node('circle', { id: mode + '-pin', r: 5, stroke: '#0a1012', 'stroke-width': 1.5, fill: colors[i] }))
    update()
  }
  function update() {
    const time = Number(clock.value)
    const x = mapX(time)
    byId('time').textContent = (time / 1000).toFixed(2) + ' s'
    byId('cursor').setAttribute('transform', 'translate(' + x + ' 0)')
    modes.forEach((mode, i) => {
      const value = samples[mode][Math.round(time / ms)]
      const pin = byId(mode + '-pin')
      pin.setAttribute('cx', x)
      pin.setAttribute('cy', mapY(value))
      byId(mode + '-value').textContent = names[i] + '　' + (value > 0 ? '+' : '') + value.toFixed(1) + ' mm'
    })
  }
  function pause() {
    running = false
    cancelAnimationFrame(timer)
    play.textContent = t('Play', '播放')
  }
  function tick() {
    const time = performance.now() - origin
    clock.value = String(Math.round(time / ms) * ms)
    update()
    if (time >= Number(clock.max)) pause()
    else timer = requestAnimationFrame(tick)
  }
  function show() {
    pause()
    row = pairs[choice.selectedIndex]
    samples = motion.samples[row.seed]
    byId('spoken').textContent = '“' + row.transcripts[1] + '”'
    byId('timings').replaceChildren()
    modes.forEach((mode, i) => {
      const tr = document.createElement('tr')
      const metric = row[mode]
      const name = document.createElement('td')
      name.className = mode
      name.textContent = names[i]
      tr.append(name)
      for (const key of ['recognition', 'control', 'turn']) {
        const cell = document.createElement('td')
        cell.textContent = seconds(metric[key])
        tr.append(cell)
      }
      byId('timings').append(tr)
    })
    clock.step = ms
    clock.max = (samples.serial.length - 1) * ms
    clock.value = 0
    draw()
  }
  modes.forEach(mode => {
    const span = document.createElement('span')
    span.id = mode + '-value'
    span.className = mode
    byId('legend').append(span)
  })
  pairs.forEach(p => {
    const bin = p.reverse ? t('Left', '左') : t('Right', '右')
    choice.add(new Option(t('Seed ', '种子 ') + p.seed + ' · ' + p.lang.toUpperCase() + ' → ' + bin, p.seed))
  })
  choice.onchange = show
  clock.oninput = () => { pause(); update() }
  svg.addEventListener('pointerdown', event => {
    pause()
    const ratio = (event.clientX - svg.getBoundingClientRect().left - 51) / (svg.clientWidth - 70)
    clock.value = Math.round(ratio * Number(clock.max) / ms) * ms
    update()
  })
  play.onclick = () => {
    if (running) return pause()
    if (clock.value === clock.max) clock.value = '0'
    running = true
    origin = performance.now() - Number(clock.value)
    play.textContent = t('Pause', '暂停')
    tick()
  }
  show()
  new ResizeObserver(draw).observe(svg)
}
