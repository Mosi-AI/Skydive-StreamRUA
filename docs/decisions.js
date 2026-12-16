// The page reads the recorded command events locally, including rejected answers.
;(() => {
  'use strict'
  const requests = {
    '把橙汁放进篮子里。': 'Put the orange juice in the basket.',
    '把牛奶放进篮子里。': 'Put the milk in the basket.',
    '等一下，换成牛奶，把它放进篮子里。': 'Wait, put the milk in the basket instead.',
    '换成牛奶。': 'Make that milk.',
    '我改主意了，还是要橙汁。': 'I changed my mind. Orange juice after all.',
    '继续刚才的任务。': 'Resume the previous task.',
    '不要放篮子了，把手里这盒放回原位。': 'Skip the basket. Put that carton back where it was.',
    '把橙汁放回原处，改把牛奶放进篮子。': 'Put the juice back and put the milk in the basket.',
    '把牛奶放回原处，改把橙汁放进篮子。': 'Put the milk back and put the juice in the basket.',
    '取消刚才的选择。先帮我确认一下，桌上有哪两种盒装饮料可选？': 'Cancel that. Which two drinks can I choose from?',
    '选牛奶，放进篮子里。': 'Milk, please. Put it in the basket.',
    '还是橙汁不对改拿牛奶放进篮子': 'Juice… no, put the milk in the basket.',
    '换成牛奶，放进篮子。': 'Switch to milk and put it in the basket.',
    '还是拿橙汁放进篮子。': 'Actually, put the juice in the basket.',
    '先帮我确认一下，桌上有哪两种盒装饮料可选？': 'Which two drinks can I choose from?',
    '还是把手里的牛奶放进篮子。': 'Actually, put that milk in the basket.',
    '检查完了，请解除暂停，恢复之前的任务。': 'Inspection done. Resume the previous task.'
  }
  const labels = {
    D01: ['Change target', '中途换目标'], D02: ['Two revisions', '连续改口'],
    D03: ['Pause & resume', '暂停再继续'], D04: ['Return to origin', '放回原位'],
    D05: ['Swap in hand', '抓起后换物'], D06: ['Ask first', '先问再选'],
    D07: ['Switch to voice', '文字切语音'], D08: ['Late result', '旧结果晚到'],
    D09: ['Injected delay', '人为延迟'], D10: ['Four schedules', '四模式同屏'],
    'D01-late': ['Late revision', '较晚改口'], straight: ['No revision', '不改口'],
    cut: ['Direct switch', '直接切换']
  }
  const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;')
  let key = 'D05', version = 2, attempt = 1, controlStep = null

  window.openDecision = (episode, request, lang, number, step) => {
    const commands = window.DECISIONS?.episodes?.[episode]?.commands
    if (!Array.isArray(commands)) return
    const chosen = number ? commands.find(x => x.version === request && x.attempt === number)
      : commands.find(x => x.version === request && x.accepted) || commands.find(x => x.version === request)
    if (!chosen) return
    key = episode
    version = request
    attempt = chosen.attempt
    controlStep = chosen.accepted && Number.isSafeInteger(step) ? step : null
    window.renderDecisions(lang)
    return '#action/'+key+'/'+version+'/'+attempt+(controlStep===null?'':'/'+controlStep)
  }

  window.renderDecisions = lang => {
    const host = document.getElementById('decisions')
    const data = window.DECISIONS
    if (!host || !data?.episodes) return
    const zh = lang === 'zh'
    const t = (en, cn) => zh ? cn : en
    const keys = Object.keys(data.episodes).filter(k => data.episodes[k].commands.length)
    if (!keys.length) return
    if (!keys.includes(key)) key = keys[0]
    const episode = data.episodes[key]
    const policy = episode.policy ?? 'tools'
    const arm = policy === 'arm'
    const commands = episode.commands
    const cmd = commands.find(c => c.version === version && c.attempt === attempt)
      || commands.find(c => c.version === version) || commands[0]
    version = cmd.version
    attempt = cmd.attempt
    host.dataset.key = key
    host.dataset.version = version
    host.dataset.attempt = attempt
    const permalink = () => history.replaceState(null,'','#action/'+key+'/'+version+'/'+attempt)
    const model = cmd.kind === 'model'
    const pause = cmd.kind === 'control'
    const intent = cmd.candidate_intent || cmd.intent
    const digits = Object.entries(cmd.logits || {}).sort((a,b) => b[1] - a[1])
    const peak = Math.max(1, ...digits.map(d => d[1]))
    const replay = key.startsWith('D10-') ? 'D10' : key
    const canReplay = /^D\d{2}$/.test(replay) || window.FILMS?.[replay]
    const open = host.querySelector('details')?.open
    const title = id => {
      const name = window.FILMS?.[id]?.title?.[lang] || (labels[id] && t(...labels[id]))
      return name ? id + ' · ' + name : id
    }
    const source = pause ? t('Explicit control', '显式控制')
      : cmd.source === 'asr' ? t('Synthetic speech · ASR', '合成语音转写') : t('Scripted user text', '预设用户文字')
    function request(c) {
      if (c.kind === 'control') return t('Pause.', '暂停。')
      return zh ? c.instruction : requests[c.instruction] || c.instruction
    }
    const item = n => cmd.proposals[n-1].body === 'milk_1' ? t('Milk','牛奶') : t('Juice','橙汁')

    // Candidate order is specific to this camera frame. It can change within one take.
    function tool(digit) {
      if (digit === '1' || digit === '2') {
        const name = item(+digit)
        if (cmd.paused) return t('Switch to ' + name.toLowerCase(), '改拿' + name)
        if (cmd.held && cmd.held !== +digit)
          return t('Return ' + item(cmd.held).toLowerCase() + ', pick ' + name.toLowerCase(),
            '放回' + item(cmd.held) + '，' + name + '入篮')
        return t(name + ' into basket', name + '入篮')
      }
      return ({
        0: cmd.paused ? t('Unknown', '无法识别') : t('Ask for clarification', '询问具体需求'),
        3: t('Put back and finish', '放回原位并结束'),
        4: cmd.paused ? t('Stay paused', '维持暂停') : t('Pause', '暂停'),
        5: t('Resume task', '继续原任务'),
        6: t('List drink options', '列出可选饮料')
      })[digit] || cmd.tools[digit]
    }
    function frame(hash, n) {
      const image = data.images[hash]
      const label = n ? n + ' · ' + item(n) : t('Full scene', '场景全图')
      const size = image.width + ' × ' + image.height
      const selected = n && String(n) === cmd.selected
      return `<a href="${esc(image.path)}" target="_blank" rel="noopener" class="${selected ? 'dc-picked' : ''}"
          title="${esc(label)} · ${size} PNG" aria-label="${esc(label)} · ${size} PNG">
        <img width="${image.width}" height="${image.height}" src="${esc(image.path)}" alt="${esc(label)}">
        <span>${esc(label)} <i>↗</i>${n ? '' : '<small>' + size + ' PNG</small>'}</span>
      </a>`
    }
    function outcome() {
      const reason = cmd.reason === 'stale_version' ? t('Superseded', '版本已过时')
        : cmd.reason === 'expired' ? t('Snapshot expired', '画面已过期') : cmd.reason
      return `<div class="dc-outcome${cmd.accepted ? '' : ' dc-dropped'}" role="status">
        <code>${model ? esc(cmd.selected) + ' → ' : ''}${esc(intent?.tool || '—')}</code>
        <strong>${cmd.accepted
          ? t('First control at step ', '首次接管于第 ') + cmd.commit_step + t('', ' 步')
          : esc(reason || t('Discarded', '丢弃')) + t(' · No control', ' · 未接管')}</strong>
      </div>`
    }
    function scores() {
      return `<div class="dc-scores">
        <div class="dc-meta"><span>${esc(data.model)}</span>
          <span>${t('Raw top token', '原始首选')} <b>${esc(cmd.raw_top_text)}</b> · ID ${cmd.raw_top_id}</span></div>
        <table><thead><tr><th colspan="2">${t('Allowed tools', '可选工具')}</th>
          <th>${t('Logit','分数')}</th></tr></thead><tbody>
        ${digits.map(([digit,value]) => `<tr class="${digit === cmd.selected ? 'dc-picked' : ''}">
          <th scope="row" title="${esc(cmd.tools[digit])}"><code>${esc(digit)}</code>${esc(tool(digit))}</th>
          <td><i style="width:${Math.max(0,value/peak*100)}%"></i></td><td>${value.toFixed(3)}</td>
        </tr>`).join('')}
        </tbody></table>
        <div class="dc-line"><span>${t('Top-two gap','前两名分差')} <b>${cmd.margin}</b></span>
          <span>${t('Minimum','最低要求')} <b>${cmd.min_margin}</b></span>
          <span>${t('Vision pass','视觉前向')} <b>${cmd.forward_ms.toFixed(1)} ms</b></span></div>
        ${outcome()}
      </div>`
    }
    const {prompt, program, ...values} = cmd
    const dispositionLabel = {discarded:t('Discarded','已丢弃'),replaced:t('Replaced','已替换'),end:t('End','结束符')}
    const firstStep = line => {
      const n = line.first_step
      if (n == null) return dispositionLabel[line.disposition]
      const entry = window.EPISODES?.[key]
      const film = window.FILMS?.[key]
      const found = entry?.grid ? entry.grid.samples.some(row=>row[4]===n)
        : entry?.samples.some(row=>row[1]===n) || film?.pts_ms?.[n-film.first_step] != null
      if (!found) return '#'+n
      const label = t('See the first frame of this command','查看这条指令的首个执行画面')
      return '<a href="#step/'+esc(key)+'/'+n+'" title="'+label+'">#'+n+' ↗</a>'
    }
    const raw = {...values, policy, mode:episode.mode, trace_sha256:episode.trace_sha256,
      model:data.model, weights_sha256:data.weights_sha256}
    function motion() {
      if (!arm || !model) return ''
      if (!program) {
        const note = cmd.resumed_version
          ? t('Resumed the motion program from v','沿用先前生成的动作程序，来源为 v') + cmd.resumed_version
          : t('This choice generated no new motion program.','这次选择没有生成新的动作程序。')
        return `<p class="dc-note">${note}</p>`
      }
      const scene = cmd.measurements
      // Quote only the live task, excluding the four few-shot examples.
      const task = program.prompt.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0]
      const goal = task.split('\n').find(row=>row.startsWith('Goal: '))
      const poses = [[t('Hand XYZ','夹爪 XYZ'),scene.ee]]
      scene.cartons.forEach((box,i) => {
        const held = cmd.held === i + 1
        poses.push([item(i+1) + (held ? t(' home XY','原位 XY') : ' XY'),
          (held ? box.home : box.center).slice(0,2)])
      })
      poses.push([t('Basket XY','篮子 XY'),scene.basket.slice(0,2)])
      const changed = cmd.replaced_by
      const disposition = changed ? t(
        `v${changed.version} took over at step ${changed.step}. No later step used this program.`,
        `v${changed.version} 在第 ${changed.step} 步接管。此后没有任何一步使用这段程序。`)
        : !cmd.accepted ? t('This program was discarded before it controlled a step.',
          '这段程序在接管前被丢弃，没有控制任何物理步。') : ''
      const displayMs = value => value.toFixed(1) + ' ms'
      const lag = cmd.accepted ? displayMs(cmd.request_to_commit_ms) : ''
      const arrival = cmd.accepted ? t(
        `Step ${cmd.commit_step} began ${lag} after the request, with ${program.decoded_at_control} of ${program.lines.length} lines generated.`,
        `第 ${cmd.commit_step} 步在收到请求 ${lag} 后开始。此时 ${program.lines.length} 行指令中已有 ${program.decoded_at_control} 行生成完毕。`) : ''
      const note = [arrival,disposition].filter(Boolean).join(t(' ',''))
      return `<div class="dc-motion">
        <div>
          <div class="dc-meta"><span>02 · ${t('Motion generation','动作生成')}</span>
            <span>${esc(data.model)} · ${program.tokens} tokens</span></div>
          <h3>${t('From model output to motion','从模型输出到机械臂运动')}</h3>
          <p>${t('G sets an absolute XYZ waypoint in mm. C closes the gripper, O opens it and E ends the program. The clock starts when the model begins generating the motion program.',
            'G 指定绝对 XYZ 路点，单位为毫米。C 闭合夹爪，O 打开夹爪，E 结束程序。用时从模型开始生成动作程序时算起。')}</p>
          <div class="dc-times">
            <span>${t('First line','首条完整指令')}<b>${displayMs(program.first_line_ms)}</b></span>
            <span>${t('First step','首次执行')}<b>${cmd.accepted ? displayMs(program.first_control_ms) : '—'}</b></span>
            <span>${t('All lines','全部生成')}<b>${displayMs(program.total_ms)}</b></span>
          </div>
          <div class="dc-meta"><span>${t('Coordinates supplied to the model','提供给模型的仿真坐标')} · mm</span></div>
          <dl class="dc-poses">${poses.map(([name,xyz]) => `<div><dt>${name}</dt><dd>${esc(xyz.join('  '))}</dd></div>`).join('')}</dl>
          ${goal ? `<div class="dc-goal"><b>${t('Task sent after the visual choice','视觉选择后，程序发给模型的任务')}</b>
            <samp lang="en">${esc(goal)}</samp>
            <span>${t('The system prompt specifies six Z heights and gives four examples with other coordinates, including a swap. The model uses numbered cartons.',
            '系统提示词指定了六种高度，并给出四个不同坐标的示例，其中包含换物。模型在这一步看到的是纸盒编号。')}</span></div>` : ''}
          ${note ? `<p class="dc-note">${esc(note)}</p>` : ''}
        </div>
        <table class="dc-lines"><thead><tr>
          <th>${t('Generated line','生成指令')}</th><th>${t('Ready','生成')}</th>
          <th>${t('Received','收到')}</th><th>${t('First step','首次执行')}</th>
        </tr></thead><tbody>${program.lines.map(line => `
          <tr class="dc-${esc(line.disposition)}" data-line="${line.index}">
            <th scope="row"><span>${String(line.index+1).padStart(2,'0')}</span>${esc(line.text)}</th>
            <td>${displayMs(line.decoded_ms)}</td><td>${displayMs(line.received_ms)}</td>
            <td>${firstStep(line)}</td>
          </tr>`).join('')}
        </tbody></table>
      </div>`
    }
    if (arm && program) {
      const {prompt:motionPrompt, text:generated, ...details} = program
      raw.program = details
    }
    const explanation = arm
      ? t('Fast-RUA first chooses a numbered action from the instruction, scene and two simulator-located crops. For motion, it receives the selected task, measured XY coordinates, fixed heights and examples. The model writes the waypoints and gripper commands. A controller checks each line and tracks it at 20 Hz.',
        'Fast-RUA 先读指令、全图和两张由仿真器定位的特写，从限定选项中选动作。生成动作前，程序会给它对应的任务、物体与篮子的 XY 坐标、标定高度和示例。模型逐行写出路点和夹爪指令，控制器检查后以 20 Hz 跟踪执行。')
      : t('Fast-RUA reads the instruction, the scene and two simulator-guided crops. It picks a tool by number. After checks, a scripted controller computes the seven control values.',
        '仿真器定位两张特写。Fast-RUA 根据全图、特写和指令选择工具编号。检查通过后，脚本控制器计算七维控制量。')
    const check = './run.sh decisions --verify docs/data --case ' + key + ' --version ' + version + ' --step ' + cmd.step
    host.innerHTML = `
      <div class="divider"><span>04</span><strong>${t('MODEL INPUTS', '模型输入')}</strong></div>
      <div class="titleline"><h2>${arm ? t('How did Fast-RUA move the arm?', 'Fast-RUA 如何控制机械臂？') : t('What did Fast-RUA choose?', 'Fast-RUA 选了什么？')}</h2>
        <a class="blueLink" href="data/decisions.json">${t('Records ↗','原始记录 ↗')}</a></div>
      <p class="lede">${explanation}</p>
      ${arm ? `<div class="dc-proof" id="stock">
        <span>${t('A fresh run with the original Transformers decoder matched all 49 visual choices and 3,689 generated tokens across 45 motion outputs. The check includes discarded predictions and compares each output up to its recorded length.',
          '用原版 Transformers 独立重跑，49 次视觉选择与 45 段动作输出的 3,689 个 token 全部吻合。计入被丢弃的结果，每次生成到这条记录的实际长度。')}</span>
        <a class="blueLink" href="data/stock.json">${t('Compare tokens ↗','逐 token 对照 ↗')}</a>
        <a class="blueLink" href="#probe">${t('Change inputs ↓','交换输入实验 ↓')}</a>
        <code title="${t('Run on one idle RTX 4090','使用一张空闲的 RTX 4090')}">./run.sh reproduce ${esc(key)}</code>
      </div>` : ''}
      <div class="dc-controls">
        <select aria-label="${t('Recording','选择回合')}">
          ${keys.map(k => `<option value="${esc(k)}" ${k===key ? 'selected' : ''}>${esc(title(k))}</option>`).join('')}
        </select>
        <div class="dc-versions" role="group" aria-label="${t('Request version','指令版本')}">
          ${commands.map(c => `<button type="button" aria-pressed="${c===cmd}"
            title="${esc(request(c))}">v${c.version}${c.attempt>1 ? '·'+c.attempt : ''}</button>`).join('')}
        </div>
        <code>${t('Policy','策略')} <b>${esc(policy)}</b> · ${esc(episode.mode)}</code>
        ${canReplay ? `<a href="#${esc(replay)}">${t('Replay ↗','查看录像 ↗')}</a>` : ''}
      </div>
      ${cmd.accepted ? '<div class="dc-sample"></div>' : ''}
      <div class="dc-body">
        <div class="dc-input">
          <div class="dc-meta"><span>${arm && model ? '01 · ' : ''}${source} · v${version}</span>
            <span>${t('Step ', '第 ')}${cmd.step}${t('', ' 步')}</span></div>
          <h3>“${esc(request(cmd))}”</h3>
          ${model ? `<div class="dc-frames">${cmd.rgb_sha256.map(frame).join('')}</div>` : ''}
        </div>
        ${model ? scores() : `<div class="dc-direct"><p>${pause
          ? t('An explicit pause goes straight to the controller. This request has no model input or scores.',
            '显式暂停直接交给控制器处理，不调用模型，因此这一条没有输入图片或模型分数。')
          : t('This request was dropped before inference.', '这条请求在模型推理前已被丢弃。')}</p>${outcome()}</div>`}
      </div>
      ${motion()}
      <details ${open ? 'open' : ''}>
        <summary>${program ? t('Both prompts, generated text & values','两次原始提示词、生成文本与数值')
          : model ? t('Original prompt & values','原始提示词与数值') : t('Control record','控制记录')}</summary>
        <div class="dc-raw">
          <div>${program ? `<p>01 · ${t('Visual input','视觉输入')}</p>` : ''}
            ${prompt ? `<pre lang="zh-CN">${esc(prompt)}</pre>` : ''}
            ${program ? `<p>02 · ${t('Motion input','动作输入')}</p><pre lang="en" tabindex="0">${esc(program.prompt)}</pre>` : ''}
            <p>${t('Verify the recording on CPU', '在 CPU 上核查记录')}</p><pre>${esc(check)}</pre></div>
          <div>${program ? `<p>${t('Raw motion output','原始动作输出')}</p><pre>${esc(program.text)}</pre>
            <p>${t('Recorded values','记录数值')}</p>` : ''}
            <pre tabindex="0">${esc(JSON.stringify(raw,null,2))}</pre></div>
        </div>
      </details>`

    window.showControl(host,key,cmd,lang,controlStep,(step,save)=>{
      controlStep=step
      if(save)history.replaceState(null,'','#action/'+key+'/'+version+'/'+attempt+'/'+step)
    })
    host.querySelector('select').onchange = e => {
      controlStep=null
      key = e.target.value
      version = 2
      attempt = 1
      window.renderDecisions(lang)
      permalink()
      host.querySelector('select').focus({preventScroll:true})
    }
    host.querySelectorAll('.dc-versions button').forEach((button, i) => {
      button.onclick = () => {
        controlStep=null
        version = commands[i].version
        attempt = commands[i].attempt
        window.renderDecisions(lang)
        permalink()
        host.querySelector('.dc-versions [aria-pressed=true]').focus({preventScroll:true})
      }
    })
    const link = host.querySelector('.dc-controls a')
    if (link) link.onclick = () => {
      if (location.hash === link.hash) window.dispatchEvent(new HashChangeEvent('hashchange'))
    }
  }
})()
