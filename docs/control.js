'use strict'
// Unpack at most three selected episodes. Treat the control trace, not the
// movie clock or the current request, as the source of an applied waypoint.
;(() => {
  const recent = new Map()
  let stepFocus=null, fullPrecision=false
  let stock
  async function motionIds(episode, command) {
    if (!command.program) return []
    if (!stock) stock=fetch('data/stock.json').then(r=>{
      if (!r.ok) throw Error('comparison')
      return r.json()
    }).catch(e=>{stock=null;throw e})
    const report=await stock
    const pair=report.pairs.find(p=>p.run===episode.run && p.seq===command.seq)
    if (report.summary.weights_sha256!==window.DECISIONS.weights_sha256 ||
        pair?.version!==command.version || !pair.exact ||
        pair.saved_ids.length!==command.program.tokens ||
        pair.saved_ids.length!==pair.generated_ids.length ||
        !pair.saved_ids.every((id,i)=>id===pair.generated_ids[i])) throw Error('motion tokens')
    let start=0
    const spans=command.program.lines.map(line=>{
      const span=pair.saved_ids.slice(start,line.token_end)
      const decode=i=>i>=15&&i<=24?String(i-15):
        ({34:'C',36:'E',38:'G',46:'O',198:'\n',220:' ',471:' -',248046:''})[i]??'�'
      if (![198,248046].includes(span.at(-1)) ||
          span.map(decode).join('').replace(/\n$/,'')!==line.text) throw Error('motion text')
      start=line.token_end
      return span
    })
    if(start!==pair.saved_ids.length) throw Error('incomplete program')
    return spans
  }
  async function read(key, expected) {
    const reply = await fetch('data/traces/' + key + '.json.gz')
    if (!reply.ok) throw Error('trace')
    const bytes = await reply.arrayBuffer()
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
    const hex = Array.from(digest, b=>b.toString(16).padStart(2, '0')).join('')
    if (hex !== expected.trace_sha256) throw Error('digest')
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
    const record = await new Response(stream).json()
    if (record.run !== expected.run || record.label !== key) throw Error('episode')
    return record.steps
  }

  function load(key, episode) {
    if (recent.has(key)) return recent.get(key)
    if (recent.size >= 3) recent.delete(recent.keys().next().value)
    const pending = read(key, episode).catch(err=>{
      if (recent.get(key) === pending) recent.delete(key)
      throw err
    })
    recent.set(key,pending)
    return pending
  }

  function playable(key, n) {
    const ep = window.EPISODES?.[key], film = window.FILMS?.[key]
    if (ep?.grid) return ep.grid.samples.some(row=>row[4]===n)
    if (ep) return ep.samples[n - ep.samples[0][1]]?.[1] === n
    return film?.pts_ms?.[n - film.first_step] != null
  }

  // Decode the camera at the submitted step, separate from the earlier
  // observation that prompted the model. D10's four-way montage has its own
  // time base and stays in the full-size player.
  let preview, timer, observer
  function camera(box,key,lang) {
    if (!window.H264?.[key] || key==='D10' || !window.VideoDecoder) return ()=>{}
    const image=document.createElement('canvas')
    const jump=document.createElement('a')
    image.hidden=true
    jump.className='dc-still'
    jump.append(image)
    box.append(jump)
    preview=new Inspector(image)
    let nearby=false, current
    function draw() {
      clearTimeout(timer)
      preview.clear()
      if(!nearby || !box.isConnected)return
      const frame=current-window.EPISODES[key].samples[0][1]
      timer=setTimeout(()=>{if(box.isConnected)preview.render(key,frame)},65)
    }
    observer=new IntersectionObserver(([entry])=>{
      if(box.isConnected){nearby=entry.isIntersecting;draw()}
    },{rootMargin:'280px'})
    observer.observe(box)
    return n=>{
      current=n
      jump.href='#step/'+key+'/'+n
      image.setAttribute('aria-label',lang==='zh'?'执行后画面 · 第 '+n+' 步':'After control '+n)
      jump.setAttribute('aria-label',lang==='zh'?'在播放器中查看第 '+n+' 步':'Open step '+n+' in the player')
      draw()
    }
  }

  function clearPreview(){
    observer?.disconnect()
    clearTimeout(timer)
    preview?.clear()
    preview=null
  }

  window.showControl = async (host,key,cmd,lang,requestedStep,update) => {
    clearPreview()
    const restore=stepFocus
    stepFocus=null
    if(!cmd.accepted)return
    const box = host.querySelector('.dc-sample')
    const episode = window.DECISIONS.episodes[key]
    const t = (en,zh)=>lang==='zh'?zh:en
    if (!window.DecompressionStream || !window.crypto?.subtle || location.protocol==='file:') {
      box.textContent=t('Open the loopback preview in a current browser to inspect submitted controls.',
        '使用新版浏览器打开本机预览，可查看每步实际提交的控制量。')
      return
    }
    box.setAttribute('aria-busy','true')
    box.textContent=t('Checking the recording…','正在核对轨迹…')
    try {
      const rows = await load(key,episode)
      if (!box.isConnected) return
      const command = cmd.resumed_version ?
        episode.commands.find(c=>c.version===cmd.resumed_version && c.accepted) : cmd
      const start = cmd.commit_step
      const end = rows.findLast(row=>row.version===cmd.version)?.step
      const initial = requestedStep ?? start
      if (!Number.isInteger(start) || !Number.isInteger(end) || initial < start || initial > end ||
          rows[initial]?.version !== cmd.version) throw Error('step')
      const lines = command.program?.lines
      const spans = await motionIds(episode,command)
      if (!box.isConnected) return
      for (let i=start; i<=end; i++) {
        const row=rows[i], arm=row.arm, source=lines?.[arm?.index]
        if (row.step!==i || row.version!==cmd.version || row.action?.length!==7 ||
            !row.action.every(Number.isFinite) || row.action[6]!==row.grip) throw Error('control')
        if (arm ? (!source || arm.seq!==command.seq || source.index!==arm.index ||
            source.first_step>i || source.last_step<i ||
            JSON.stringify(source.call)!==JSON.stringify(arm.call)) :
            !['paused','clarifying'].includes(row.phase)) throw Error('source')
      }
      box.innerHTML='<div class="dc-seek"><b></b><button type="button">−</button>'+
        '<input type="range" step="1"><button type="button">+</button><span></span><a></a></div>'+
        '<div class="dc-observation"><div><small></small><code></code><span></span></div>'+
        '<div><small></small><code></code><span></span></div>'+
        '<div><small></small><code></code><span></span></div></div>'
      const seek=box.querySelector('.dc-seek')
      const [position,back,range,forward,owner,video]=seek.children
      const [model,servo,actual]=box.querySelector('.dc-observation').children
      const vector=(a,digits)=>a.map(x=>x.toFixed(digits)).join('  ')
      const motion=document.createElement('div')
      motion.className='dc-kinematics'
      motion.id='controlKinematics'
      const measures=[
        ['velocity',t('Velocity','速度'),'mm/s',1000,2],
        ['acceleration',t('Acceleration','加速度'),'m/s²',1,3],
        ['jerk',t('Jerk','加加速度'),'m/s³',1,3],
      ]
      const outputs=measures.map(([,label,unit])=>{
        const field=document.createElement('div')
        const title=document.createElement('small')
        title.textContent=label+' · XYZ · '+unit
        const value=document.createElement('samp')
        field.append(title,value)
        motion.append(field)
        return value
      })
      const tokens=document.createElement('div')
      tokens.className='dc-tokens'
      const ids=document.createElement('code')
      const provenance=document.createElement('small')
      const shell=document.createElement('code')
      tokens.append(provenance,ids,shell)
      motion.append(tokens)
      box.append(motion)
      const precision=document.createElement('button')
      precision.type='button'
      precision.className='dc-precision'
      precision.textContent=t('Full precision','完整精度')
      precision.setAttribute('aria-pressed',String(fullPrecision))
      precision.setAttribute('aria-controls',motion.id)
      servo.children[0].append('OSC_POSE · env.step',precision)
      const input=servo.querySelector('code')
      const drawVector=row=>{
        const detailed=precision.getAttribute('aria-pressed')==='true'
        motion.hidden=!detailed
        if(detailed){
          provenance.textContent=row.arm ? t('Motion token IDs · matched to stock decode',
            '动作 token ID · 已核对原版解码') : t('No motion line during this hold','保持期间无动作行')
          ids.textContent=row.arm ? spans[row.arm.index].join(' ') : ''
          shell.textContent='./run.sh trace '+key+' '+row.step
        }
        if(detailed)measures.forEach(([field,,,factor,digits],i)=>{
          const values=row[field].map(v=>v*factor)
          outputs[i].textContent=vector(values,digits)
          outputs[i].title=JSON.stringify(values)
        })
        input.title=JSON.stringify(row.action)
        input.textContent=detailed ? row.action.join('  ') :
          vector(row.action.slice(0,6),4)+(row.action[6]>0?'  +1':'  −1')
      }
      precision.onclick=()=>{
        fullPrecision=!fullPrecision
        precision.setAttribute('aria-pressed',String(fullPrecision))
        drawVector(rows[+range.value])
      }
      const write=(el,title,value,note)=>{
        el.children[0].textContent=title
        el.children[1].textContent=value
        el.children[2].textContent=note
      }
      const search=host.querySelectorAll('.dc-lines tbody tr')
      const frameAt=camera(box,key,lang)
      // Compare against the actual user turn only. A repeated XY pair in
      // the demonstration prompt is not evidence of a scene measurement.
      const prompt=command.program?.prompt || ''
      const inputs=prompt.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0].split('\n')
      const calibration=prompt.split('\n').find(line=>line.startsWith('Calibration: '))||''
      const match=document.createElement('p')
      match.className='dc-match'
      box.append(match)
      const quoted=value=>{
        const item=document.createElement('samp')
        item.textContent=value
        return item
      }
      function sourceOf(line){
        match.replaceChildren()
        match.hidden=!line
        if(!line)return
        const move=line.call.op==='goto'?line:lines.slice(0,line.index).findLast(l=>l.call.op==='goto')
        if(!move){match.hidden=true;return}
        const [x,y,z]=move.call.xyz_mm
        const measured=inputs.find(s=>s.endsWith(' XY = '+x+' '+y))
        const specified=calibration.match(/\b\d+\b/g)?.includes(String(z))
        if(!measured || !specified){match.hidden=true;return}
        match.append(t('Supplied XY  ','提示词已给 XY　'),quoted(measured),
          t('   ·   Calibrated height  ','　·　给定高度　'),quoted('Z = '+z+' mm'),
          t('   ·   Model output  ','　·　模型输出　'),quoted(move.text))
        if(move!==line)match.append(' → ',quoted(line.text))
      }
      // Cross the boundary via the actual adjacent control owner. The next
      // request in the transcript may have expired or never been committed.
      const adjacent=n=>episode.commands.find(c=>c.accepted && c.version===rows[n]?.version)
      const previous=adjacent(start-1), next=adjacent(end+1)
      function move(n,focus) {
        if (n>=start && n<=end) return show(n,true)
        const destination=n===start-1?previous:n===end+1?next:null
        if(!destination)return
        stepFocus=focus
        const hash=window.openDecision(key,destination.version,lang,destination.attempt,n)
        if(hash)history.replaceState(null,'',hash)
      }
      back.setAttribute('aria-label',t('Previous control','上一个控制步'))
      forward.setAttribute('aria-label',t('Next control','下一个控制步'))
      range.setAttribute('aria-label',t('Applied control step','实际控制步'))
      range.min=start
      range.max=end
      video.textContent=t('View frame ↗','看这一步 ↗')
      function show(n, save) {
        if (n<start || n>end) return
        const row=rows[n], arm=row.arm, line=lines?.[arm?.index]
        sourceOf(line)
        const stamp='#'+String(n).padStart(3,'0')
        box.dataset.step=n
        position.textContent=stamp
        range.value=n
        back.disabled=n===start && !previous
        forward.disabled=n===end && !next
        back.title=n===start&&previous?t('Last step of v','最后一步 · v')+previous.version:back.getAttribute('aria-label')
        forward.title=n===end&&next?t('First step of v','交接第一步 · v')+next.version:forward.getAttribute('aria-label')
        owner.textContent=t('Requested v','请求 v')+row.requested+t(' · Active v',' · 执行 v')+row.version
        owner.classList.toggle('dc-pending',row.requested!==row.version)
        video.hidden=!playable(key,n)
        video.href='#step/'+key+'/'+n
        if (arm) {
          const origin=t('Fast-RUA · source v','Fast-RUA · 来源 v')+command.version
          const source=t('Inference ','推理 ')+arm.seq+t(' · Line ',' · 第 ')+(arm.index+1)+t('',' 行')
          const meaning=line.call.op==='goto'?' mm':line.call.op==='open'?
            t(' · Open',' · 开爪'):t(' · Close',' · 闭爪')
          write(model,origin,line.text+meaning,source)
        } else {
          write(model,t('Controller','控制器'),row.phase==='paused'?t('Paused','已暂停'):
            t('Clarifying','等待澄清'),t('Hold the current pose','保持当前位姿'))
        }
        const grip=row.action[6]>0?t('Close','闭合'):t('Open','张开')
        servo.children[2].textContent=t('XYZ · rotation · gripper ','平移 · 旋转 · 夹爪')+grip
        drawVector(row)
        const contacts=Object.entries(row.contacts)
        const held=contacts.find(([,value])=>value.grasp)
        const touch=held||contacts.find(([,value])=>value.any_gripper)
        const item=touch?.[0]==='milk_1'?t('milk','牛奶'):t('juice','橙汁')
        const pads=held ? t('Both pads on ','双指垫接触')+item : touch ?
          t('Other contact with ','夹爪仍接触')+item : t('No gripper contact','夹爪无接触')
        write(actual,t('Measured XYZ after step','执行后实测 XYZ'),
          vector(row.eef.map(x=>1000*x),2)+' mm',pads)
        for (const tr of search) tr.classList.toggle('dc-selected',!!arm && +tr.dataset.line===arm.index)
        frameAt(n)
        range.setAttribute('aria-valuetext',stamp+' · '+owner.textContent+' · '+model.children[1].textContent)
        update(n,save)
      }
      range.oninput=()=>show(+range.value,false)
      range.onchange=()=>show(+range.value,true)
      back.onclick=()=>move(+range.value-1,'back')
      forward.onclick=()=>move(+range.value+1,'forward')
      range.onkeydown=e=>{
        const n=+range.value
        if(e.key==='ArrowLeft' && n===start && previous){
          e.preventDefault();move(n-1,'range')
        }else if(e.key==='ArrowRight' && n===end && next){
          e.preventDefault();move(n+1,'range')
        }
      }
      show(initial,false)
      box.setAttribute('aria-busy','false')
      if(restore)({back,range,forward})[restore].focus({preventScroll:true})
    } catch(err) {
      if (!box.isConnected) return
      box.dataset.error=err.message
      box.setAttribute('aria-busy','false')
      box.textContent=t('The recording could not be verified at this step. Choose another request or reload.',
        '当前步骤与记录无法核对，请重新选择指令或刷新。')
    }
  }
})()
