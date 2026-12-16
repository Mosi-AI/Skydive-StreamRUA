// Exercise the local static gallery with a real CPU decoder. No Chromium profile is reused.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { buffer } from 'node:stream/consumers'
import { gunzipSync } from 'node:zlib'
import {launch} from './launch.mjs'

const url = new URL('reference.html', process.argv[2] || 'http://127.0.0.1:8080/')
assert.ok(['127.0.0.1', 'localhost'].includes(url.hostname))
const errors = []
const browser = await launch()
try {
  const page = await browser.newPage({
    viewport: {width: 1440, height: 920}, locale: 'en-US', colorScheme: 'light',
  })
  page.setDefaultTimeout(15000)
  page.on('pageerror', e => errors.push(e.message))
  page.on('response', r => { if (r.status() >= 400) errors.push(r.status() + ' ' + r.url()) })
  await page.route(u => u.origin !== url.origin, route => {
    errors.push('External request ' + route.request().url())
    return route.abort('blockedbyclient')
  })
  const click = (selector, i = 0) => page.locator(selector).nth(i).click()
  const noOverflow = async () => {
    const layout = await page.evaluate(async () => {
      await document.fonts.ready
      const root = document.documentElement
      const controls = [
        '.navrow', '.stage figcaption', '#tabs', '#dialogue', '.capabilities',
        '#takeList', '#takeChapters', '.buttons',
        '#taskText', '#osc', '#versions', '.proof', '.lines', '#transport',
      ]
      return {
        context: [innerWidth, root.lang, root.dataset.theme].join(' / '),
        overflow: root.scrollWidth - innerWidth,
        clipped: [...document.querySelectorAll(controls.join(','))]
          .filter(el => el.scrollWidth > el.clientWidth + 1)
          .map(el => el.id || el.className || el.tagName),
      }
    })
    assert.equal(layout.overflow, 0, layout.context)
    assert.deepEqual(layout.clipped, [], layout.context)
  }
  const settled = () => page.waitForFunction(() => {
    const v = document.querySelector('#demoVideo')
    const still = document.querySelector('#still')
    return v.paused && !v.seeking && v.readyState >= 2 &&
      !still.hidden && still.dataset.frame === document.querySelector('#scrub').value
  })
  const index = () => page.evaluate(() => +document.querySelector('#scrub').value)
  async function inspectCommand(selector, key) {
    const version = await page.locator(selector).getAttribute('data-version')
    await click(selector)
    const panel = page.locator('#decisions')
    assert.equal(await panel.getAttribute('data-key'), key)
    assert.equal(await panel.getAttribute('data-version'), version)
    const evidence = await panel.evaluate(el => {
      const ep = window.DECISIONS.episodes[el.dataset.key]
      const item = ep.commands.find(c => c.version === +el.dataset.version &&
        c.attempt === +el.dataset.attempt)
      return {
        policy:ep.policy, version:item.version, attempt:item.attempt, accepted:item.accepted,
        raw:item.program?.text, text:el.querySelector('details').textContent,
        goal:item.program?.prompt.split('\n').find(row=>row.startsWith('Goal: '))?.split('<|im_end|>')[0],
        rows:el.querySelectorAll('.dc-lines tbody tr').length,
        expected:item.program?.lines.length || 0,
        images:el.querySelectorAll('.dc-frames img').length,
        inputs:item.rgb_sha256?.length || 0
      }
    })
    assert.equal(evidence.policy,'arm')
    assert.ok(evidence.accepted)
    const sample=panel.locator('.dc-sample')
    await page.waitForFunction(()=>document.querySelector('.dc-sample')?.getAttribute('aria-busy')==='false')
    assert.equal(await sample.getAttribute('data-error'),null,key+' verified controls')
    const step=await sample.getAttribute('data-step')
    assert.equal(new URL(page.url()).hash,'#action/'+key+'/'+version+'/'+evidence.attempt+'/'+step)
    assert.ok(await sample.locator('.dc-observation code').count()===3)
    if(evidence.raw){
      assert.equal(await panel.locator('.dc-selected').count(),1)
      assert.equal(await panel.locator('.dc-goal samp').textContent(),evidence.goal)
      const match=await panel.locator('.dc-match samp').allTextContents()
      assert.match(match[0],/ XY = -?\d+ -?\d+$/)
      assert.match(match[1],/^Z = \d+ mm$/)
      assert.equal(match[2],'G '+match[0].split(' = ')[1]+' '+match[1].split(' ')[2])
    }
    assert.equal(evidence.rows,evidence.expected)
    assert.equal(evidence.images,evidence.inputs)
    if (evidence.raw) assert.ok(evidence.text.includes(evidence.raw))
    await panel.locator('.dc-frames img').evaluateAll(images => Promise.all(images.map(im=>im.decode())))
    return evidence
  }
  const stageReady = (id, playing) => page.waitForFunction(([id, playing]) => {
    const v = document.querySelector('#heroVideo')
    return v.currentSrc.endsWith('/stage-' + id + '.mp4') && v.readyState >= 2 &&
      !v.seeking && !document.querySelector('#stage').hidden && document.querySelector('#stageCover').hidden &&
      (playing ? !v.paused && v.currentTime > 0.06 : v.paused)
  }, [id, playing])

  // Read back the composited image, so a poster, blank canvas or unmasked atlas fails.
  const previewPixels = () => page.locator('#stage').evaluate(canvas => {
    const copy = document.createElement('canvas')
    copy.width = 80
    copy.height = 64
    const ctx = copy.getContext('2d')
    ctx.drawImage(canvas, 0, 0, copy.width, copy.height)
    const pixels = ctx.getImageData(0, 0, copy.width, copy.height).data
    let opaque = 0, clear = 0, signature = 0
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i + 3] > 240) opaque++
      if (pixels[i + 3] < 16) clear++
      signature = Math.imul(signature ^ pixels[i], 16777619)
    }
    return {opaque, clear, signature}
  })

  async function checkStageFrame(id, frame) {
    await stageReady(id, false)
    const state = await page.evaluate(({id, frame}) => {
      const [ms, step, active, , , speed] = window.EPISODES[id].samples[frame]
      const [, , x, y] = window.STAGE[id].samples[frame]
      const point = document.querySelector('#trailEnd')
      const v = document.querySelector('#heroVideo')
      return {
        ms, step, active, speed, x, y,
        time: v.currentTime * 1000,
        index: +document.querySelector('#heroScrub').value,
        path: [+point.getAttribute('cx'), +point.getAttribute('cy')],
      }
    }, {id, frame})
    assert.equal(state.index, frame, id + ' preview sample')
    assert.ok(Math.abs(state.time - state.ms) < 1, id + ' preview time')
    assert.deepEqual(state.path, [state.x, state.y], id + ' projected gripper')
    assert.equal(await page.locator('#stepSpeed').textContent(), state.speed.toFixed(1) + ' mm/s')
    assert.ok((await page.locator('#heroPhase').textContent()).includes('v' + state.active))
    return state
  }

  async function checkPreview(id, slot) {
    await click('#tabs button', slot)
    assert.equal(await page.locator('#featureID').textContent(), id)
    assert.equal(await page.locator('#tabs button[aria-pressed=true] span').textContent(), id)
    const metadata = await page.evaluate(id => {
      const stage = window.STAGE[id], episode = window.EPISODES[id]
      return {
        sameRun: stage.run === episode.run,
        sameSteps: stage.frames === episode.samples.length && episode.samples.every(([ms, step], i) =>
          stage.samples[i][0] === ms && stage.samples[i][1] === step),
        last: stage.frames - 1,
        angle: stage.view.azimuth,
        commands: episode.requests.map(r => ({
          version: r.version, commit: r.commit,
          frame: episode.samples.findIndex(row => row[0] >= r.at),
        })),
      }
    }, id)
    assert.ok(metadata.sameRun && metadata.sameSteps, id + ' camera alignment')
    assert.equal(await page.locator('#dialogue button').count(), metadata.commands.length)
    assert.equal(await page.locator('#ticks i').count(), metadata.commands.length - 1)
    assert.equal(await page.locator('#listen').isVisible(), id === 'D07')
    if (await page.locator('#heroVideo').evaluate(v => v.paused)) await click('#heroToggle')
    await stageReady(id, true)
    assert.ok(await page.evaluate(id => {
      const stage = window.STAGE[id]
      const video = document.querySelector('#heroVideo')
      const canvas = document.querySelector('#stage')
      return canvas.width === stage.width && canvas.height === stage.height &&
        video.videoWidth === stage.width * 2 && video.videoHeight === stage.height
    }, id), id + ' color and coverage planes')
    if (id === 'D07') {
      await click('#listen')
      await page.waitForFunction(() => {
        const v = document.querySelector('#heroVideo')
        return !v.muted && v.webkitAudioDecodedByteCount > 0
      })
    }
    await click('#heroToggle')
    await stageReady(id, false)
    const first = await previewPixels()
    assert.ok(first.opaque > 100 && first.clear > 100, id + ' transparent camera image')
    for (const enabled of [false, true]) {
      await click('#showPath')
      assert.equal(await page.locator('#showPath').getAttribute('aria-pressed'), String(enabled))
      assert.equal(await page.locator('#projection').isVisible(), enabled)
    }
    const range = page.locator('#heroScrub')
    await range.click()
    const middle = Number(await range.inputValue())
    assert.ok(Math.abs(middle - metadata.last / 2) < 3, id + ' scrub midpoint')
    await checkStageFrame(id, middle)
    assert.notEqual((await previewPixels()).signature, first.signature, id + ' image after seek')
    await range.press('ArrowRight')
    await checkStageFrame(id, middle + 1)

    // Switch only the replay camera. Check the physical sample, decoded time,
    // active arm instruction, pause state and D07 sound selection in both views.
    const line = await page.locator('#heroCall').textContent()
    const frame = Number(await range.inputValue())
    await click('#modelView')
    await page.waitForFunction(id => {
      const v = document.querySelector('#heroVideo')
      return v.paused && !v.seeking && v.readyState >= 2 &&
        v.currentSrc.endsWith('/' + id + '.mp4') && v.videoWidth === 640 && v.videoHeight === 480
    }, id)
    const camera = await page.evaluate(({id, frame}) => {
      const v = document.querySelector('#heroVideo')
      return {time: v.currentTime * 1000, ms: window.EPISODES[id].samples[frame][0], muted:v.muted}
    }, {id, frame})
    assert.ok(Math.abs(camera.time - camera.ms) < 1, id + ' original view time')
    assert.equal(camera.muted, id !== 'D07')
    assert.equal(await page.locator('#modelView').getAttribute('aria-pressed'), 'true')
    assert.equal(await page.locator('#projection').isVisible(), false)
    assert.equal(await page.locator('#heroCall').textContent(), line)
    assert.equal(Number(await range.inputValue()), frame)
    await noOverflow()
    await click('#studioView')
    await checkStageFrame(id, frame)
    assert.equal(await page.locator('#heroCall').textContent(), line)
    assert.equal(await page.locator('#studioView').getAttribute('aria-pressed'), 'true')

    for (const {version, frame} of metadata.commands) {
      await click('#dialogue button', version - 1)
      const {active, step} = await checkStageFrame(id, frame)
      assert.equal(await page.locator('#dialogue [aria-current=true] span').textContent(), 'v' + version)
      const label = version > active ? 'v' + version + ' pending' : '#' + String(step).padStart(3, '0')
      assert.equal(await page.locator('#heroCommand').textContent(), label)
    }
    if (id === 'D08') {
      assert.equal(metadata.commands[1].commit, undefined)
      assert.equal(await page.locator('#dialogue .superseded span').textContent(), 'v2')
      assert.ok(await page.evaluate(() => window.EPISODES.D08.samples.every(s => s[2] !== 2)))
    }
    await noOverflow()
    await click('#inspect')
    await settled()
    assert.equal(new URL(page.url()).hash, '#' + id)
    assert.equal(await index(), metadata.commands[1].frame, id + ' first revision in agentview')
    assert.equal(await page.locator('#requests [aria-current=true]').getAttribute('data-version'), '2')
    assert.equal(await page.locator('#ownership i').last().textContent(), 'v1')
    console.log(id, 'alternate view, path, playback, requests and inspection OK')
    return metadata.angle
  }

  async function download(selector, path) {
    assert.equal(await page.locator(selector).getAttribute('href'), path)
    const pending = page.waitForEvent('download')
    await click(selector)
    const file = await pending
    assert.equal(file.suggestedFilename(), path.split('/').at(-1))
    return buffer(await file.createReadStream())
  }

  async function checkCaptions(subtitles) {
    // The native player lets viewers select either track independently of the page language.
    await page.locator('#take').evaluate(v => {
      for (const track of v.textTracks) track.mode = track.language === 'en' ? 'showing' : 'hidden'
    })
    await page.waitForFunction(() => {
      const tracks = [...document.querySelectorAll('#take track')]
      return tracks.length === 2 && tracks.every(track => track.readyState === 2)
    })
    for (const lang of ['en', 'zh']) {
      const cues = await page.locator('#take').evaluate((v, lang) => {
        for (const track of v.textTracks) track.mode = track.language === lang ? 'showing' : 'hidden'
        const active = [...v.textTracks].find(track => track.mode === 'showing')
        return Array.from(active.cues, c => [Math.round(c.startTime * 1000), Math.round(c.endTime * 1000), c.text])
      }, lang)
      assert.deepEqual(cues, subtitles.map(c => [c.start_ms, c.end_ms, c[lang]]), lang + ' caption timeline')
    }
  }

  async function checkLongTake(key, slot) {
    await click('#takeList button', slot)
    assert.equal(new URL(page.url()).hash, '#' + key)
    const events = 'data/' + key + '.json'
    assert.equal(await page.locator('#takeEvents').getAttribute('href'), events)
    const film = await page.evaluate(async path => (await fetch(path)).json(), events)
    assert.equal(film.case, key)
    assert.equal(await page.locator('#takeList [aria-pressed=true] b').textContent(), film.title.en)
    assert.equal(await page.locator('#takeChapters button').count(), film.chapters.length)
    const mp4 = await download('#takeFile', 'media/' + key + '.mp4')
    assert.equal(createHash('sha256').update(mp4).digest('hex'), film.sha256)
    const trace = JSON.parse(gunzipSync(await download('#takeTrace', 'data/traces/' + key + '.json.gz')))
    assert.equal(trace.run, film.run)
    const commands = trace.events.filter(e => e.event === 'command')
    assert.equal(commands.length, film.chapters.length)
    assert.ok(commands[0].received_ns < 0 && film.chapters[0].start_ms === 0)
    // Seek before metadata has loaded, then return to the pre-roll request.
    const order = [...film.chapters.keys()]
    order.splice(0, 2, 1, 0)
    for (const i of order) {
      const chapter = film.chapters[i]
      const expected = Math.max(0, Math.round(commands[i].received_ns / 1e6))
      assert.equal(chapter.version, commands[i].version)
      assert.equal(chapter.start_ms, expected)
      await click('#takeChapters button', i)
      await page.waitForFunction(({key, expected}) => {
        const v = document.querySelector('#take')
        return v.currentSrc.endsWith('/' + key + '.mp4') && v.paused && !v.seeking &&
          v.readyState >= 2 && Math.abs(v.currentTime * 1000 - expected) < 1
      }, {key, expected})
      const current = page.locator('#takeChapters [aria-current=true]')
      assert.equal(await current.locator('b').textContent(), chapter.en, key + ' chapter ' + chapter.version)
      const clock = await current.locator('time').textContent()
      const [minutes, seconds] = clock.split(':').map(Number)
      assert.equal(Math.round((minutes * 60 + seconds) * 100), Math.floor(expected / 10))
      const owner = trace.steps.find(step => step.version === chapter.version)
      assert.equal(chapter.commit_step, owner?.step ?? null)
      if (key === 'story' && chapter.version === 3) {
        assert.equal(owner, undefined)
        assert.match(await current.getAttribute('class'), /superseded/)
        assert.equal(await current.locator('small').textContent(), 'Dropped')
      } else {
        assert.equal(await current.locator('small').textContent(), '#' + owner.step)
      }
    }
    await checkCaptions(film.subtitles)
    await page.locator('#take').evaluate(v => v.play())
    await page.waitForFunction(ms => {
      const v = document.querySelector('#take')
      const track = [...v.textTracks].find(t => t.mode === 'showing')
      return !v.paused && v.currentTime * 1000 > ms + 75 && track.activeCues?.length
    }, film.chapters.at(-1).start_ms)
    await page.locator('#take').evaluate(v => v.pause())
    await noOverflow()
    console.log(key, 'checked both caption tracks, downloads and', commands.length, 'chapter times')
  }

  const enter = async (lang) => {
    await click('#watch')
    await page.waitForFunction(lang => {
      const film = document.querySelector('#reel')
      const track = [...film.textTracks].find(t => t.mode === 'showing')
      return !film.paused && film.currentTime > 0 && film.readyState >= 2 &&
        track?.language === lang && track.cues?.length === 14 && track.activeCues?.length
    }, lang)
    const starts = await page.evaluate(() => window.EPISODES.D10.chapters.map(c=>c.start_ms/1000))
    assert.equal(starts.length,3)
    for (const i of [1, 2, 0]) {
      const time = starts[i]
      await click('[data-start]', i)
      await page.waitForFunction(time => {
        const v = document.querySelector('#reel')
        return !v.seeking && v.currentTime >= time - 0.0001 && v.currentTime < time + 1.8
      }, time)
    }
    await page.keyboard.press('Escape')
    await page.waitForFunction(() => !document.querySelector('#player').open && document.querySelector('#reel').paused)
  }
  const historyReplay=async()=>{
    const load=async path=>(await fetch(new URL('data/camera/'+path+'.json',url))).json()
    const [trace,filmData,realData]=await Promise.all(['mixed/trace','stream','stream-real'].map(load))
    const calls=trace.events.filter(e=>e.seq===15&&e.prompt)
    const response=k=>calls.find(e=>e.kind===k)
    const ready=()=>page.waitForFunction(()=>{
      const v=document.querySelector('#film')
      return v&&v.readyState>=2&&!v.seeking&&document.querySelectorAll('#workers button').length===4
    })
    const film=page.locator('#film')
    const owner=()=>page.locator('#flow .now[data-kind=arm]').getAttribute('data-version')
    const point=async (key,clock=filmData)=>{
      await click('#points [data-key="'+key+'"]')
      await ready()
      const when=clock.cues.find(c=>c.key===key)
      const position=await film.evaluate(v=>v.currentTime*1000)
      assert.ok(Math.abs(position-when.at)<1,key+' at '+position)
      assert.ok((await page.locator('#clock').textContent()).includes(String(when.step)))
      assert.equal(await page.locator('#points [aria-current=true]').getAttribute('data-key'),key)
    }
    for(const lang of ['zh','en']){
      await page.goto(new URL('history.html?lang='+lang,url).href)
      await ready()
      const locale=lang==='en'?'-en':''
      const suffix=locale+'.mp4'
      const archive=lang==='en'?'v0.1 · Four-GPU archive':'v0.1 · 四卡历史回放'
      assert.equal(await page.locator('#archiveTitle').innerText(),archive)
      assert.ok((await page.title()).includes(archive))
      assert.equal(await page.locator('#currentHome').getAttribute('href'),'./?lang='+lang)
      assert.equal(await page.locator('#textOnly').getAttribute('href'),'handover.html?lang='+lang+'&pause=1#410')
      assert.equal(await page.locator('#choices').getAttribute('href'),'choices.html?lang='+lang+'#original/7')
      assert.equal(await film.getAttribute('poster'),'media/legacy-camera-stream-cover'+locale+'.webp')
      assert.equal(await page.locator('#download').getAttribute('href'),'media/legacy-camera-stream'+suffix)
      assert.equal(await film.getAttribute('src'),'media/legacy-camera-stream'+suffix)
      assert.deepEqual(await film.evaluate(v=>[v.videoWidth,v.videoHeight,v.paused,v.muted,v.currentTime]),[1920,1320,true,false,0])
      assert.equal(await page.locator('.built').getAttribute('href'),'https://github.com/roboterax/Fast-RUA')
      assert.equal(await page.locator('#flow .stream-track').count(),6)
      assert.equal(await page.locator('#flow [data-kind=arm][data-version="3"]').count(),0)
      assert.doesNotMatch(await page.locator('main').textContent(),/4B-SFT|D05|D10/)
      await click('#surface')
      await page.waitForFunction(()=>{const v=document.querySelector('#film');return !v.paused&&!v.muted&&v.currentTime>0.06})
      await click('#play')
      await click('#mute')
      assert.ok(await film.evaluate(v=>v.muted))
      await click('#mute')
      assert.ok(await film.evaluate(v=>!v.muted))
      await page.goto(new URL('history.html?lang='+lang+'&at=413',url).href)
      await ready()
      assert.equal(await page.locator('#flow button.now[data-seq]').count(),4)
      assert.equal(await page.locator('#prompt').textContent(),response('resolve').prompt)
      assert.notEqual(await page.locator('#answer').textContent(),response('resolve').text)
      for(const [width,height] of [[320,710],[390,844],[1440,900],[1280,720]]){
        await page.setViewportSize({width,height})
        await noOverflow()
        for (const id of ['#archiveTitle','#currentHome']) {
          const box=await page.locator(id).boundingBox()
          assert.ok(box&&box.width>0&&box.height>0&&box.x>=0&&box.x+box.width<=width&&box.y>=0&&box.y+box.height<=height,id)
        }
        if(width>=1200)assert.ok(await page.locator('#flow').evaluate(e=>e.getBoundingClientRect().bottom<=innerHeight))
        if(width===390){
          for(const view of ['arm','models','all']){
            await click('#zoom [data-pane="'+view+'"]')
            assert.equal(await page.locator('#screen').getAttribute('data-pane'),view)
            await noOverflow()
          }
        }
      }
      for(const key of ['resolve','vision','plan']){
        await point(key)
        assert.equal(await page.locator('#answer').textContent(),response(key).text)
        assert.equal(await page.locator('#prompt').textContent(),response(key).prompt)
        if(key==='vision')assert.equal(await page.locator('#input img').getAttribute('src'),'data/camera/mixed/15.webp')
      }
      await click('#workers button',2)
      assert.equal(await page.locator('#answer').textContent(),'BACK D, SEND A A')
      assert.ok((await page.locator('#events').textContent()).includes('先把手里的放回原处'))
      assert.equal(await owner(),'2')
      await point('line')
      assert.equal(await page.locator('#answer').textContent(),'MOVE D 270')
      assert.equal(await owner(),'2')
      await click('#pause')
      await page.locator('#speed').selectOption('2')
      await click('#play')
      await page.waitForFunction(()=>document.querySelector('#film').paused&&
        document.querySelector('#points [aria-current=true]').dataset.key==='commit')
      await click('#pause')
      await page.locator('#speed').selectOption('1')
      await point('commit')
      assert.equal(await owner(),'4')
      assert.ok((await page.locator('#control').textContent()).includes('MOVE D 270'))
      const request=trace.events.find(e=>e.event==='request'&&e.version===4)
      const took=trace.steps.find(r=>r.version===4)
      const elapsed=((took.begin_ns-request.received_ns)/1e6).toFixed(3)+' ms'
      assert.equal(await page.locator('#events time').last().textContent(),elapsed)
      await click('#prev')
      assert.equal(await owner(),'2')
      await click('#next')
      assert.equal(await owner(),'4')
      await click('#real')
      await ready()
      assert.equal(await film.getAttribute('src'),'media/legacy-camera-stream-real'+suffix)
      assert.equal(await page.locator('#download').getAttribute('href'),'media/legacy-camera-stream-real'+suffix)
      await point('peak',realData)
      assert.equal(await page.locator('#flow button.now[data-seq]').count(),4)
      await point('line',realData)
      assert.equal(await owner(),'2')
      await point('commit',realData)
      assert.equal(await owner(),'4')
      await click('#slow')
      await ready()
      await point('v2')
      assert.equal(await page.locator('#question').textContent(),'换成牛奶')
      await point('v3')
      assert.equal(await page.locator('#question').textContent(),'先把手里的放回原处')
      await point('v4')
      assert.equal(await page.locator('#question').textContent(),trace.events.find(e=>e.event==='request'&&e.version===4).text)
      await click('#method summary')
      await page.waitForFunction(()=>document.querySelector('#method img').naturalWidth>0)
      assert.equal(await page.locator('#method img').getAttribute('src'),lang==='zh'?'method.zh.svg':'method.svg')
      await click('#method summary')
      await click('#flow [data-seq="15"][data-kind="vision"]')
      await ready()
      assert.equal(await page.locator('#prompt').textContent(),response('vision').prompt)
      assert.notEqual(await page.locator('#answer').textContent(),response('vision').text)
      await page.goto(new URL('history.html?lang='+lang+'&at=vision#io',url).href)
      await ready()
      assert.equal(new URL(page.url()).hash,'#io')
      assert.equal(await page.locator('#prompt').textContent(),response('vision').prompt)
      for(const at of ['428','430']){
        await page.goto(new URL('history.html?lang='+lang+'&mode=real&pause=1&at='+at,url).href)
        await ready()
        assert.equal(await page.locator('#points [aria-current=true]').getAttribute('data-key'),'commit')
        assert.equal(await owner(),'4')
        assert.ok(await page.locator('#pause').isChecked())
        assert.equal(await film.getAttribute('src'),'media/legacy-camera-stream-real'+suffix)
      }
    }
    await page.setViewportSize({width:1440,height:920})
    console.log('v0.1 archive · Mixed speech and text, four local workers, input timing, stale result, handover and real-time replay OK')
  }
  await historyReplay()
  await page.goto(url.href, {waitUntil: 'domcontentloaded'})
  await page.waitForFunction(() => document.querySelector('#heroVideo').currentTime > 0.05)
  assert.equal(await page.locator('#insideFilm').getAttribute('href'),'four.html?lang=en')
  assert.equal(await page.locator('.explainFilm:not(.cameraStudy) .filmStops a').count(),4)
  assert.equal(await page.locator('.cameraStudy .filmStops a').count(),4)
  assert.equal(await page.locator('#cameraMini').getAttribute('src'),'media/camera-decisions-en.mp4')
  assert.equal(await page.locator('.cameraStudy .filmStops a').last().getAttribute('href'),'handover.html?lang=en&pause=1#428')
  await noOverflow()
  await enter('en')
  const views = new Set()
  const features = ['D05', 'D07', 'D08']
  assert.equal(await page.locator('#tabs button').count(), features.length)
  for (const [i, id] of features.entries()) views.add(await checkPreview(id, i))
  assert.equal(views.size, 3, 'distinct camera angles')
  await inspectCommand('#heroAction','D08')
  const takes = ['story', 'inspection', 'boomerang']
  assert.equal(await page.locator('#takeList button').count(), takes.length)
  for (const [i, key] of takes.entries()) await checkLongTake(key, i)
  await inspectCommand('#takeAction','boomerang')
  const longJump = page.locator('.dc-lines td a').last()
  const longStep = Number((await longJump.getAttribute('href')).split('/').at(-1))
  await longJump.click()
  await page.waitForFunction(n => {
    const f = window.FILMS.boomerang
    const v = document.querySelector('#take')
    return v.paused && !v.seeking && Math.abs(v.currentTime*1000-f.pts_ms[n-f.first_step])<1
  },longStep)
  const capabilities = await page.locator('.capabilities strong').allTextContents()
  const topics = [/continuous input/i, /low-latency inference/i, /streaming actions/i, /KV cache/i]
  assert.equal(capabilities.length, topics.length)
  for (const [i, topic] of topics.entries()) {
    assert.match(capabilities[i], topic)
    await click('.capabilities button', i)
    assert.equal(await page.locator('#methodList button').nth(i).getAttribute('aria-expanded'), 'true')
    assert.equal(await page.locator('#methodList p a').count(), 1)
    const figure = page.locator('#methodFigure')
    if (i === 0) {
      const inputs = figure.locator('.cameras img')
      assert.equal(await inputs.count(), 3)
      await inputs.evaluateAll(images => Promise.all(images.map(image => image.decode())))
    }
    if (i === 1) assert.equal(await figure.locator('.device').count(), 4)
    if (i === 1) assert.ok(await figure.locator('.device .arm').count() >= 2)
    if (i === 2) {
      const c = await page.evaluate(() => window.EPISODES.D01.requests[1])
      const text = await figure.textContent()
      for (const step of [c.step, c.commit, c.turn_step]) {
        assert.ok(text.includes('#' + String(step).padStart(3, '0')))
      }
      assert.match(text, /20 Hz/)
    }
    if (i === 3) assert.match(await figure.textContent(), /Reused system tokens512/)
  }
  for (const i of [0,1,2]) {
    await click('#motionMetric button', i)
    await page.locator('#motionSlider').press('Home')
    await page.locator('#motionSlider').press('ArrowRight')
    const first = await page.evaluate(() => window.MOTION.start)
    assert.equal(await page.locator('#motionStep').textContent(), '#'+String(first+1).padStart(3,'0'))
    assert.equal(await page.locator('#motionValues code').count(), 3)
    assert.ok(await page.locator('#motionChart polyline').count() === 3)
  }
  await click('#lang')
  assert.equal(await page.locator('html').getAttribute('lang'), 'zh-CN')
  await enter('zh')
  assert.equal(await page.evaluate(async()=> (await document.fonts.load('15px "Skydive Han"','牛奶')).length),1)
  await click('#theme')
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  await noOverflow()
  assert.equal(await page.locator('#choices button').count(), 10)
  for (let i = 0; i < 10; i++) {
    const id = 'D' + String(i + 1).padStart(2, '0')
    await click('#choices button', i)
    await page.waitForFunction(id => {
      const v = document.querySelector('#demoVideo')
      return v.currentSrc.endsWith('/' + id + '.mp4') && v.currentTime > 0.06 && !v.paused
    }, id)
    if (i === 6) {
      await click('#volume')
      assert.ok(await page.locator('#demoVideo').evaluate(v => !v.muted && v.webkitAudioDecodedByteCount > 0))
    }
    const inputs = await page.locator('#requests button').count()
    for (let k = 0; k < inputs; k++) {
      await click('#requests button', k)
      await settled()
      assert.equal(await page.locator('#requests button[aria-current=true]').getAttribute('data-version'), String(k + 1), id)
    }
    const frame = await index()
    await click('#nextFrame')
    await settled()
    assert.equal(await index(), frame + 1, id + ' forward')
    await page.keyboard.press('ArrowLeft')
    await settled()
    assert.equal(await index(), frame, id + ' backward')
    const jumps = await page.locator('#jumps button').count()
    for (let k = 0; k < jumps; k++) {
      await click('#jumps button', k)
      await settled()
      const [want, got, desiredStamp, clock] = await page.evaluate(([id, k]) => {
        const n = +document.querySelector('#scrub').value
        const entry = window.EPISODES[id]
        const row = entry.grid?.samples[n] || entry.samples[n]
        const stamp = row[0] - (entry.grid?.alignment_ms[0] || 0)
        return [Number(document.querySelectorAll('#jumps button')[k].textContent.split('#')[1]),
          entry.grid ? row[4] : row[1], stamp, document.querySelector('#demoVideo').currentTime * 1000]
      }, [id, k])
      assert.equal(got, want, id + ' commit or turn')
      assert.ok(Math.abs(desiredStamp - clock) < 1, id + ' presentation time')
    }
    assert.equal(await page.locator('#trace').getAttribute('href'), 'data/traces/' + id + '.json.gz')
    const selected = await inspectCommand('#demoAction',id)
    if (id === 'D05') {
      const first = page.locator('.dc-lines td a').first()
      const step = Number((await first.getAttribute('href')).split('/').at(-1))
      await first.click()
      await settled()
      assert.match(await page.locator('#stepLabel').textContent(),new RegExp('^#'+String(step).padStart(3,'0')))
      await inspectCommand('#demoAction',id)
    }
    if(id==='D08' || id==='D09'){
      if(id==='D09')assert.equal(selected.attempt,2)
      await click('.dc-versions button',1)
      assert.equal(await page.locator('.dc-outcome.dc-dropped').count(),1)
      assert.equal(await page.locator('.dc-lines td a').count(),0)
      assert.match(await page.locator('.dc-outcome').textContent(),/未接管/)
      assert.equal(new URL(page.url()).hash,'#action/'+id+'/2/1')
    }
    console.log(id, 'decoded, checked', inputs, 'commands and', jumps, 'jump targets')
  }
  for (let i = 0; i < 4; i++) {
    await click('#methodList button', i)
    assert.equal(await page.locator('#methodList button').nth(i).getAttribute('aria-expanded'), 'true')
    await click('#setupPicker button', i)
    assert.match(await page.locator('#commands').textContent(), /\.\/run\.sh/)
  }
  for (const [variant,changes] of [['home',3],['other',3],['basket',3],['all',9]]){
    await click('#probeMotion button[value="'+variant+'"]')
    assert.equal(await page.locator('#probe .probeDiff').count(),changes*2)
  }
  for(const [i,expected] of [[0,[2,1]], [1,[1,2]], [2,[1,2]]]) {
    await click('#probeVision button',i)
    const options=page.locator('#probeVision [data-chosen=true]')
    assert.equal(await options.count(),2)
    assert.deepEqual(await options.evaluateAll(cells=>cells.map(c=>Number(c.textContent[0]))),expected)
    assert.equal(await options.first().locator('img').getAttribute('src'),await options.last().locator('img').getAttribute('src'))
  }
  const displays=await page.evaluate(()=>window.PRESENTATION)
  assert.equal(await page.locator('#displayTiming').isVisible(),displays.length>0)
  for(const view of displays){
    await page.selectOption('#displayPick',view.run)
    for (const [index,step] of [[0,view.commit],[1,view.turn]]){
      const s=view.steps.find(item=>item.step===step)
      await click('.displaySelection button',index)
      assert.equal(await page.locator('#displayStep').inputValue(),String(step))
      const expected=[s.physical_ms,s.visible_ms].map(v=>Number.isFinite(v)?v.toFixed(1)+' ms':'—')
      assert.deepEqual(await page.locator('#displayTiming output').allTextContents(),expected)
      assert.equal(await page.locator('.displaySelection code').textContent(),'#'+step+' · v'+s.version+' · '+(s.call||'—'))
    }
    const path='data/browser/'+view.run+'.json'
    assert.equal(await page.locator('#displayTiming a').getAttribute('href'),path)
    const file=await page.evaluate(async path=>(await fetch(path)).json(),path)
    assert.equal(file.report.turn_step,view.turn)
    assert.equal(file.sample.mode,'stream-4')
    assert.equal(file.sample.policy,'arm')
  }
  const branches=await page.evaluate(()=>window.BRANCHES)
  assert.equal(branches.model,'Fast-RUA-4B-SFT')
  assert.equal(branches.trials.length,6)
  assert.ok(await page.locator('#branches').isVisible())
  const atBranch=async step=>{
    await page.waitForFunction(step=>{
      const cards=[...document.querySelectorAll('#branchCards video')]
      const start=Number(document.getElementById('branchRange').min)
      return cards.length===3 && cards.every(v=>v.readyState>=2 && v.paused && !v.seeking &&
             Math.abs(v.currentTime-Math.min((step-start)/20,v.duration-.05))<.005)
    },step)
    assert.equal(Number(await page.inputValue('#branchRange')),step)
  }
  for(const [i,held] of ['juice','milk'].entries()){
    await click('#branchSelect button',i)
    const group=branches.trials.filter(r=>r.held===held)
    const first=group[0].requests[1].step, switchStep=first+branches.lag_steps+1
    await atBranch(first)
    assert.equal(new Set(group.map(r=>r.common_sha256)).size,1)
    await click('#branchTransfer')
    await atBranch(switchStep)
    const visible=()=>page.locator('#branchCards code').allTextContents()
    assert.deepEqual(await visible(),group.map(r=>'v2  '+r.requests[1].prediction.text.split('\n')[0]))
    await click('#branchPrev')
    await atBranch(switchStep-1)
    assert.ok((await visible()).every(t=>t.startsWith('v1 ')))
    await click('#branchNext')
    await atBranch(switchStep)
    await click('#branchPlay')
    await page.waitForFunction(k=>Number(document.getElementById('branchRange').value)>=k,switchStep+4)
    await click('#branchPlay')
    await atBranch(Number(await page.inputValue('#branchRange')))
    await click('#branches summary')
    const commands=page.locator('#branchPrograms .branchProgram').last()
    const last=group.at(-1).starts.at(-1)
    await commands.locator('button').last().click()
    await atBranch(last.step)
    assert.equal(await commands.locator('[aria-current="true"] small').textContent(),'#'+last.step)
    assert.equal(await page.locator('#branchCards [data-ended="true"]').count(),2)
    await click('#branches summary')
    await click('#branchOrigin')
    await atBranch(first)
    await noOverflow()
  }
  const layouts=await page.evaluate(()=>window.LAYOUTS)
  const layouts9=await page.evaluate(()=>window.LAYOUTS9)
  const layouts35=await page.evaluate(()=>window.LAYOUTS35)
  assert.equal(layouts35.model,'Fast-RUA-Qwen4-35B-A3B-SFT')
  assert.equal(layouts35.trials.length,12)
  assert.equal(layouts.trials.length,12)
  assert.equal(layouts9.trials.length,12)
  await click('#layoutTiming summary')
  assert.ok(await page.locator('#layoutTimes').isVisible())
  for(const row of layouts.trials){
    await click('#layoutSeeds button',row.seed-1)
    await click('#layoutPair button',Number(row.reverse))
    const clip=layouts.media[row.trajectory_sha256]
    const row9=layouts9.trials.find(r=>r.seed===row.seed&&r.reverse===row.reverse)
    const row35=layouts35.trials.find(r=>r.seed===row.seed&&r.reverse===row.reverse)
    for(const record of [row9,row35]){
      assert.equal(record.trajectory_sha256,row.trajectory_sha256)
      assert.deepEqual(record.prediction.generated_ids,row.prediction.generated_ids)
    }
    const runners=await page.locator('#layoutScores td:nth-child(3)').allTextContents()
    assert.match(runners[1],/^(Clarify|请确认)$/)
    assert.match(runners[2],/^(List drinks|列出饮料)$/)
    const clocks=await page.locator('#layoutTimes tr').evaluateAll(rows=>rows.map(
      tr=>[...tr.cells].map(cell=>cell.textContent)))
    for(const [index,data] of [layouts,layouts9,layouts35].entries()){
      const n=data.trials.findIndex(r=>r.seed===row.seed&&r.reverse===row.reverse)
      const measured=data.cpu_times.rows[n]
      assert.equal(clocks[index][0],['4B','9B','35B'][index])
      assert.equal(clocks[index][1],index===2?'BF16':'FP32')
      assert.equal(parseFloat(clocks[index][2]),+(measured.visual_ns/1e9).toFixed(2))
      assert.equal(parseFloat(clocks[index][3]),+(measured.generation_ns/1e9).toFixed(2))
      assert.equal(+clocks[index][4],data.trials[n].prediction.generated_ids.length)
    }
    const inputs=page.locator('#layoutInputs img')
    assert.deepEqual(await inputs.evaluateAll(imgs=>imgs.map(img=>img.src.split('/').pop())),
      row.rgb_sha256.map(x=>x+'.png'))
    await inputs.evaluateAll(imgs=>Promise.all(imgs.map(img=>img.decode())))
    assert.deepEqual(await inputs.evaluateAll(imgs=>imgs.map(img=>[img.naturalWidth,img.naturalHeight])),
      [[640,480],[128,192],[128,192]])
    const {basket,cartons}=row.query.measurements
    assert.deepEqual(await page.locator('#layoutInputs code').allTextContents(),
      [basket,...cartons.map(c=>c.center)].map(v=>v.slice(0,2).join(', ')))
    const selected=await page.locator('#layoutInputs .layoutChosen code').innerText()
    assert.equal(selected,row.prediction.text.split(' ').slice(1,3).join(', '))
    assert.deepEqual(await page.locator('#layoutScores td:last-child').allTextContents(),
      [row,row9,row35].map(r=>r.prediction.margin.toFixed(2)))
    assert.equal(await page.locator('#layoutVideo').getAttribute('src'),'media/'+clip.file)
    const lines=await page.locator('#layoutLines code').allTextContents()
    assert.deepEqual(lines,row.prediction.text.trim().split('\n'))
    const i=lines.indexOf(row.reverse?'O':'C')
    await page.waitForFunction(()=>document.querySelector('#layoutVideo').readyState>=1)
    await click('#layoutLines button',i)
    assert.ok(page.url().endsWith('#layout/'+row.seed+'/'+(row.reverse?'reversed':'normal')+'/'+(i+1)))
    await page.waitForFunction(([i,step])=>{
      const v=document.querySelector('#layoutVideo')
      const selected=document.querySelectorAll('#layoutLines button')[i]
      return v.paused&&!v.seeking&&v.readyState>=2&&Math.floor(v.currentTime*20)===step&&
        selected.getAttribute('aria-current')==='true'
    },[i,clip.starts[i]])
  }
  await page.evaluate(()=>{location.hash='#layout/2/reversed/6'})
  await page.waitForFunction(step=>{
    const v=document.querySelector('#layoutVideo')
    return document.querySelector('#layoutSeeds button[aria-pressed=true]')?.value==='2' &&
      document.querySelector('#layoutPair button:nth-child(2)')?.getAttribute('aria-pressed')==='true' &&
      !v.seeking&&v.readyState>=2&&Math.floor(v.currentTime*20)===step
  },layouts.media[layouts.trials.find(r=>r.seed===2&&r.reverse).trajectory_sha256].starts[5])
  if (await page.evaluate(() => !!window.MEASUREMENTS)) {
    const complete=await page.evaluate(()=>window.MEASUREMENTS.comparison_checks.all_started)
    assert.equal(await page.locator('#pairProgress').isVisible(),!complete)
    assert.equal(await page.locator('#sources .dataLinks a').count(),3)
    if(!complete) {
      const n=await page.evaluate(()=>window.MEASUREMENTS.timelines.length)
      assert.ok((await page.locator('#pairProgress').textContent()).includes(String(n)))
    }
    for (const i of [1, 0]) {
      await click('#benchmarkTabs button', i)
      const task = i ? 'D08':'D10'
      const count = await page.evaluate(t => new Set(window.MEASUREMENTS.timelines.filter(r => r.case===t).map(r=>r.trial)).size,task)
      assert.equal(await page.locator('#pairTrial option').count(),count)
      for (const trial of [2,1]) {
        await page.selectOption('#pairTrial',String(trial))
        assert.ok(page.url().endsWith('#trial/'+task+'/'+trial))
        const rows = await page.evaluate(([t,n]) => window.MEASUREMENTS.timelines.filter(r => r.case===t && r.trial===n),[task,trial])
        assert.equal(await page.locator('#pairs .pairSpan').count(),rows.filter(r=>Number.isFinite(r.handover_ms)).length)
        assert.equal(await page.locator('#pairs .pairSpan i').count(),rows.reduce((n,r)=>n+r.controls.length,0))
        assert.equal(await page.locator('#pairs .pairFail').count(),rows.filter(r=>!r.success).length)
        await page.locator('#pairs .pairSpan').first().focus()
        assert.match(await page.locator('#pairs .pairDetail').textContent(), /serial-1/)
        await page.locator('#pairs .pairSpan').last().focus()
        assert.match(await page.locator('#pairs .pairDetail').textContent(), /stream-4/)
      }
      for(const j of [2,0,1]){
        await click('#summaryPick button',j)
        assert.equal(await page.locator('#experiment tbody tr').count(),4)
        const expected = await page.evaluate(([i,j])=>{
          const key = i ? 'returned_ms' : 'turn_ms'
          const row = window.MEASUREMENTS.measurements[i?'D08':'D10']['stream-4']
          return row[key][['p50','p95','max'][j]].toFixed(1)
        },[i,j])
        assert.equal(await page.locator('#experiment tbody tr:last-child .bar').textContent(),expected)
      }
    }
  }
  await page.setViewportSize({width: 390, height: 844})
  await noOverflow()
  await click('#theme')
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light')
  await noOverflow()
  await click('#mobile')
  assert.equal(await page.locator('#mobile').getAttribute('aria-expanded'), 'true')
  await click('#nav a')
  await page.goto(url.href + '#D05')
  await page.waitForFunction(() => document.querySelector('#chosenID').textContent.startsWith('D05'))
  await page.reload({waitUntil: 'domcontentloaded'})
  await page.waitForFunction(() => document.querySelector('#chosenID').textContent.startsWith('D05'))
  await noOverflow()
  await page.goto(url.href+'#action/D09/2/2')
  await page.reload({waitUntil:'domcontentloaded'})
  await page.waitForSelector('#decisions[data-key=D09][data-attempt="2"]')
  assert.equal(await page.locator('.dc-outcome.dc-dropped').count(),0)
  await click('#lang')
  assert.equal(await page.locator('html').getAttribute('lang'), 'en')
  await noOverflow()
  await click('#theme')
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  for (const [width, height] of [[360, 740], [768, 1024], [1280, 800]]) {
    await page.setViewportSize({width, height})
    await noOverflow()
  }
  await page.goto(url.href+'#step/D05/308')
  await page.reload({waitUntil:'domcontentloaded'})
  await settled()
  assert.match(await page.locator('#stepLabel').textContent(),/^#308/)
  assert.match(await page.locator('#demoCall').textContent(),/^C /)
  // Submitted controls and measured contact changes have different clocks.
  for(const [key,version,step,model,measured] of [
    ['D05',2,187,'O · Open','Both pads on juice'],
    ['D05',2,192,'O · Open','Other contact with juice'],
    ['D05',2,201,'G 150 30 300 mm','No gripper contact'],
    ['D03',2,56,'Paused','No gripper contact'],
    ['D03',3,95,'G -125 -239 100 mm','No gripper contact'],
  ]){
    await page.goto(url.href+'#action/'+key+'/'+version+'/1/'+step)
    await page.waitForFunction(n=>document.querySelector('.dc-sample')?.dataset.step===String(n),step)
    const box=page.locator('.dc-sample')
    assert.equal(await box.locator('code').first().textContent(),model)
    assert.equal(await box.locator('.dc-observation span').last().textContent(),measured)
    assert.equal(await box.locator('.dc-seek a').getAttribute('href'),'#step/'+key+'/'+step)
    if(version===3)assert.match(await box.locator('small').first().textContent(),/source v1/)
    await box.scrollIntoViewIfNeeded()
    await page.waitForFunction(n=>document.querySelector('.dc-still canvas')?.dataset.frame===String(n-13),step)
    await noOverflow()
  }
  await page.locator('.dc-seek input').press('ArrowRight')
  assert.equal(new URL(page.url()).hash,'#action/D03/3/1/96')
  await page.reload({waitUntil:'domcontentloaded'})
  await page.waitForSelector('.dc-sample[data-step="96"]')
  await click('.dc-precision')
  const submitted=page.locator('.dc-observation code').nth(1)
  const confirmPrecision=async()=>{
    assert.equal(await page.locator('.dc-precision').getAttribute('aria-pressed'),'true')
    const exact=JSON.parse(await submitted.getAttribute('title'))
    assert.equal(exact.length,7)
    assert.deepEqual((await submitted.textContent()).split(/\s+/).map(Number),exact)
    assert.equal(await page.locator('.dc-kinematics samp:visible').count(),3)
  }
  assert.equal(await page.locator('.dc-tokens code').last().textContent(),'./run.sh trace D03 96')
  assert.equal(await page.locator('.dc-tokens code').first().textContent(),'38 471 16 17 20 471 17 18 24 220 16 15 15 198')
  await confirmPrecision()
  await click('.dc-seek button',0)
  assert.equal(new URL(page.url()).hash,'#action/D03/3/1/95')
  await confirmPrecision()
  // D08 drops v2. D09 accepts the second attempt. Advancing one step
  // must open the actual controller, including backwards across the join.
  for(const [key,n,version,attempt] of [['D01',56,2,1],['D05',140,2,1],['D08',42,3,1],['D09',63,2,2]]){
    const before='#action/'+key+'/1/1/'+(n-1)
    const after='#action/'+key+'/'+version+'/'+attempt+'/'+n
    await page.goto(url.href+before)
    const previous='.dc-sample[data-step="'+(n-1)+'"]'
    const next='.dc-sample[data-step="'+n+'"]'
    await page.waitForSelector(previous+' .dc-pending')
    if(key==='D01')assert.match(await page.locator('.dc-kinematics samp').first().textContent(),/^107\.87 /)
    await page.locator('.dc-seek input').press('ArrowRight')
    await page.waitForSelector(next)
    if(key==='D01')assert.match(await page.locator('.dc-kinematics samp').first().textContent(),/^102\.23 /)
    assert.equal(new URL(page.url()).hash,after)
    assert.ok(await page.locator('.dc-seek input').evaluate(el=>el===document.activeElement))
    assert.equal(await page.locator('.dc-pending').count(),0)
    await confirmPrecision()
    await page.keyboard.press('ArrowLeft')
    await page.waitForSelector(previous)
    assert.equal(new URL(page.url()).hash,before)
    await click('.dc-seek button',1)
    await page.waitForSelector(next)
    assert.equal(new URL(page.url()).hash,after)
    await click('.dc-seek button',0)
    await page.waitForSelector(previous)
    await noOverflow()
  }
  await page.goto(url.href+'#action/D05/2/1/139')
  await page.waitForSelector('.dc-sample[data-error="step"]')
  assert.equal(await submitted.count(),0)
  const damaged='**/traces/D05.json.gz'
  await page.route(damaged,route=>route.fulfill({status:200,body:'truncated'}))
  await page.goto(url.href+'#action/D05/2/1/187')
  await page.reload({waitUntil:'domcontentloaded'})
  await page.waitForSelector('.dc-sample[data-error="digest"]')
  assert.equal(await submitted.count(),0)
  await page.unroute(damaged)
  await page.goto(url.href+'#action/D05/2/1/192')
  await page.waitForSelector('.dc-sample[data-step="192"]')
  await page.goto(url.href+'#action/D05/2/1/187')
  await page.waitForSelector('.dc-sample[data-step="187"]')
  if (await page.locator('.dc-precision').getAttribute('aria-pressed')!=='true') await click('.dc-precision')
  assert.equal(await page.locator('.dc-tokens code').first().textContent(),'46 198')
  assert.equal(await page.locator('.dc-tokens code').last().textContent(),'./run.sh trace D05 187')
  await noOverflow()
  const guide = await page.locator('#guideLink').getAttribute('href')
  assert.equal(guide,'guide.html?lang=en')
  await page.goto(new URL(guide,url).href)
  assert.equal(await page.locator('a.return').getAttribute('href'),'reference.html')
  assert.equal(await page.locator('a[href="reference.html#action/D05/2/1/187"]').count(),1)
  assert.equal(await page.locator('html').getAttribute('lang'),'en')
  for(const lang of ['zh-CN','en']){
    await click('#switchLang')
    assert.equal(await page.locator('html').getAttribute('lang'),lang)
    assert.equal(await page.locator('nav a:visible').count(),7)
    assert.equal(await page.locator('main section:visible').count(),7)
    assert.equal(await page.locator('h1 span:visible').count(),1)
    for(const width of [360,768,1280]){
      await page.setViewportSize({width,height:800})
      await noOverflow()
    }
    await click('details summary')
    assert.equal(await page.locator('details[open] p:visible').count(), lang==='en'?0:1)
  }
  await page.goto(new URL('runs.html?lang=en',url).href)
  assert.equal(await page.locator('#all button').count(),await page.evaluate(() => window.RUN_LOG.totals.started))
  assert.match(await page.locator('#focus h2').textContent(),/D05/)
  await page.locator('#outcomes button').nth(3).click()
  assert.equal(await page.locator('#all button').count(),2)
  await page.selectOption('#caseFilter','D08')
  assert.match(await page.locator('#focus .note').textContent(),/89/)
  await page.locator('#all button').first().click()
  await page.reload()
  assert.match(await page.locator('#focus h2').textContent(),/D08/)
  await click('#switchLang')
  assert.match(await page.locator('#focus .note').textContent(),/停顿/)
  await click('#clear')
  await page.locator('#outcomes button').nth(1).click()
  assert.equal(await page.locator('#all button').count(),15)
  for(const width of [320,390,420,768,895,930,1280]){
    await page.setViewportSize({width,height:844})
    await noOverflow()
  }
  await page.goto(new URL('gpu.html?lang=zh#event9/D05/143',url).href)
  const armStep=n=>page.waitForFunction(n=>{
    const v=document.getElementById('clip')
    return v.readyState>=2&&!v.seeking&&Number(document.querySelector('#seek').value)===n
  },n)
  await armStep(143)
  assert.match(await page.locator('#liveCall').textContent(),/G 150 30 286/)
  assert.equal(await page.locator('#nTokens').textContent(),'13 / 124 tokens')
  assert.equal(await page.locator('#prefix').textContent(),'G 150 30 286')
  await click('#minus')
  await armStep(142)
  assert.match(await page.locator('#owner').textContent(),/v1/)
  await click('#plus')
  await armStep(143)
  assert.match(await page.locator('#owner').textContent(),/v2/)
  await click('#tasks button',2)
  await armStep(61)
  await click('#taskText button',1)
  await armStep(29)
  assert.match(await page.locator('#version').textContent(),/v2/)
  assert.match(await page.locator('#owner').textContent(),/v1/)
  await click('#versions summary',1)
  assert.equal(await page.locator('#versions details[open] .lines button').count(),0)
  await click('#tasks button',0)
  await armStep(59)
  await click('#waypoints button',3)
  await armStep(62)
  for(const lang of ['zh-CN','en']){
    if(lang==='en')await click('#switchLang')
    assert.equal(await page.locator('html').getAttribute('lang'),lang)
    for(const width of [320,390,720,805,900,1280]){
      await page.setViewportSize({width,height:866})
      await noOverflow()
    }
    await page.reload()
    await armStep(62)
  }
  for(const [model,group,step] of [[1,'event35',146],[0,'event9',143]]){
    await click('#models button',model)
    await page.waitForFunction(n=>document.querySelector('#models [aria-pressed=true]').textContent.includes(n),model?'35B':'9B')
    await click('#tasks button',1)
    await armStep(step)
    assert.match(await page.locator('#owner').textContent(),/v2/)
    assert.ok((await page.locator('#clip').getAttribute('src')).endsWith('gpu-'+group+'-D05.mp4'))
    const data=await page.evaluate(async g=>(await fetch('data/'+g+'.json')).json(),group)
    for(const [j,episode] of data.episodes.entries()){
      await click('#tasks button',j)
      await armStep(episode.changes.at(-1).commit_step)
      const requests=page.locator('#versions details')
      for(const [index,q] of episode.requests.entries()){
        const details=requests.nth(index)
        await details.locator('summary').click()
        const src=await details.locator('.requestImages img').evaluateAll(imgs=>Promise.all(imgs.map(async im=>{
          await im.decode()
          return im.getAttribute('src')
        })))
        assert.deepEqual(src,q.rgb_sha256.map(k=>data.images[k].path))
        const fields=[q.prompt,q.program.prompt,q.program.text]
        for(const [n,text] of fields.entries()){
          await details.locator('.requestTabs button').nth(n).click()
          assert.equal(await details.locator('pre').textContent(),text)
        }
        if(index===1&&j===1){
          for(const width of [320,390,768,1060,1280]){
            await page.setViewportSize({width,height:862})
            await noOverflow()
          }
        }
        await details.locator('summary').click()
      }
    }
  }
  assert.deepEqual(errors, [])
  console.log('Gallery OK · 3 camera previews, 3 long takes, 10 demos, 4 system panels, both languages and themes')
} finally {
  await browser.close()
}
