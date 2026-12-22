(function () {
  'use strict';
  function boot() {

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  const VIDEO_BASE = 'https://mosi-ai.github.io/Skydive-StreamRUA/';

  /* --------------------------------------------------------------------------
   * 1. Bilingual Content Dictionary (zh-CN default / en toggle)
   * -------------------------------------------------------------------------- */
  let currentLang = 'zh';
  let activeHeroView = 'concept';
  let activeMemStep = 2;
  let activeTryKey = 'replace';
  let activeFigKey = 'pillars';
  let activeDemoKey = null;
  let memoryAutoTimer = null;

  const I18N = {
    zh: {
      pageTitle: 'Skydive StreamRUA · 流式具身智能控制框架',
      skip: '跳至六场实录',
      'nav.overview': '概览',
      'nav.memory': '物理记忆',
      'nav.try': '亲自体验',
      'nav.architecture': '核心创新',
      'nav.demos': '六场实录',
      'nav.runtime': '运行时',
      'nav.sourceCode': '项目源码',
      'hero.watchDemo': '观看演示',
      'hero.brandSub': 'Streaming Robot-Use Agent',
      'hero.view.concept': '实景定格',
      'hero.view.sim': '实景动态',
      'hero.s1.meta': '持物改口 · 流式重规划',
      'hero.s1.title': '用户意图可以瞬间改变，<br>物理状态必须延续。',
      'hero.s1.desc': '让机器人在运动中听懂改口、回答问题，并从当前物理状态继续规划。',
      'hero.s1.cta1': '观看主片 01:52',
      'hero.s1.cta2': '亲自体验 Try StreamRUA ↓',
      'hero.s2.meta': '双臂承重暂停与空中换手',
      'hero.s2.title': '双臂协同承重，暂停期间保持负载姿态',
      'hero.s2.desc': 'MultiHand 独立追踪每只末端的接触相位与负载归属：半空叫停保持锅具水平与夹持状态，回答过程中接受新指令并完成双臂空中交接。',
      'hero.s2.cta1': '观看端锅演示',
      'hero.s2.cta2': '观看换手演示',
      'hero.s3.meta': '外力扰动自恢复与跨轮记忆',
      'hero.s3.title': '感知环境扰动，重新观测并自主纠偏',
      'hero.s3.desc': '融合本地 Jev 与远端 Luna 独立交叉核验，在 22 N 外力偏转后重新规划推力方向对齐至 7 mm 内，并凭情景记忆精准复奏乐音。',
      'hero.s3.cta1': '观看扰动对齐',
      'hero.s3.cta2': '观看木琴复奏',
      'film.heading': '什么是流式具身智能控制？',
      'film.coverLabel': '播放完整主片《改口与暂停》 · 01:52',
      'film.ch1': '抓橙汁',
      'film.ch2': '持物改口',
      'film.ch3': '牛奶横移 64mm',
      'film.ch4': '双臂端锅暂停',
      'film.p1': '传统机器人控制链路往往在完整规划结束后才启动执行，一旦用户在途中改口、插话或环境突发移位，整条计划便只能中断重来。<strong>Skydive StreamRUA</strong> 将语音监听、意图仲裁、流式动作生成、物理记忆追踪与视觉监督解耦为并行闭环。',
      'film.p2': '当机械臂举起橙汁悬停在篮子上方时听到“等等，我想要牛奶”，系统及时撤销未执行的未来队列，依托持续的<strong>物理状态记忆</strong>先安全归还橙汁，在重观测中捕获牛奶 64 mm 横移并一次修正抓取——随后在双臂端锅任务中即时响应“暂停”并稳持负载。',
      'abstract.heading': '核心摘要 · Abstract',
      'abstract.p1': '在真实人机协同场景中，人类指令随时可能发生追问、追加、改口甚至紧急叫停，而被操控物体的接触关系、负载分布与空间位姿却必须连续演进。为此，我们提出 <strong>Skydive StreamRUA</strong>——一套面向实时语音交互与连续动态重规划的<strong>流式具身智能控制框架</strong>，围绕三大核心机制重构机器人运行时：',
      'abstract.l1': '<strong>边思考，边行动（Stream-While-Acting）：</strong>Astra 规划器以逐行流式方式输出可执行动作，首行通过安全与兼容性校验即可立刻启动执行；调度器在机械臂运动期间非阻塞预取后续动作段，实现意图变更与环境扰动下的平稳接管。',
      'abstract.l2': '<strong>改变计划，保留物理记忆（Persistent Physical Custody）：</strong>单控制线程以确定性频率维持 <code>PhysicalMemory</code> 与 <code>MultiHand</code> 末端账本，跨任务保留每只手的持物身份、夹爪驱动与接触历史，确保“改口放回”、“半空悬停”与“空中换手”均无负载丢失。',
      'abstract.l3': '<strong>双源独立监督与并发对话（Dual-Source Verification &amp; Grounded Dialogue）：</strong>融合本地 <code>VisualReviewer</code> 与远端 <code>Luna</code> 交叉复核以触发 Astra 最终裁决，同时由独立对话线程执行四维事实核验，在运动过程中实时回答进度追问，并支持流式插话检测与语音播放中断。',
      'abstract.p2': '一套统一的模块化 <code>Runtime</code> 无缝驱动 <strong>LIBERO</strong>（单臂 Franka Panda）、<strong>RoboTwin</strong>（双臂 Franka Panda）与 <strong>RoboDojo</strong>（双臂 ARX X5）三大物理引擎与机器人构型，并开放可插拔的模型与设备协议，为新一代交互式具身智能体提供坚实底座。',
      'metrics.m1.label': '仿真平台与构型',
      'metrics.m1.sub': 'LIBERO · RoboTwin · RoboDojo',
      'metrics.m2.label': '端到端语音操控实录',
      'metrics.m2.sub': '总计 09:31 原速执行',
      'metrics.m3.label': '并发模型与语音子系统',
      'metrics.m3.sub': 'ASR · Jev · Astra · Luna · TTS',
      'metrics.m4.label': '核心意图编排原语',
      'metrics.m4.sub': 'KEEP · APPEND · REPLACE · HOLD',
      'mem.eyebrow': 'CORE INSIGHT · 持续物理记忆',
      'mem.title': '改变计划，保留物理记忆',
      'mem.desc': '用户指令可以随时改变，但已经发生的抓取、接触力与空间位姿依然真实存在。StreamRUA 将可变意图流与连续物理状态解耦，确保每一次改口都从当前真实状态平稳延续。',
      'mem.step0': '01 初始指令',
      'mem.step1': '02 抓取橙汁',
      'mem.step2': '03 途中改口 · REPLACE',
      'mem.step3': '04 安全放回橙汁',
      'mem.step4': '05 重新定位抓牛奶',
      'mem.autoplay': '▶ 自动演进',
      'mem.pauseAuto': '⏸ 暂停演进',
      'mem.trackIntent': '用户意图',
      'mem.trackPhys': '物理状态',
      'mem.in0.title': '拿橙汁',
      'mem.in0.sub': '“帮我把橙汁放进篮子里”',
      'mem.in1.title': '⚡ 中途改口',
      'mem.in1.sub': '“等等，我想要牛奶”',
      'mem.in2.title': '拿牛奶',
      'mem.in2.sub': '重新规划抓取目标',
      'mem.bridge': '↓ REPLACE · 撤销未执行旧队列，保留物理账本',
      'mem.pn0': '空手',
      'mem.pn1': '抓取橙汁',
      'mem.pn2': '持有橙汁',
      'mem.pn3': '放回橙汁',
      'mem.pn4': '抓取牛奶',
      'mem.brace': '状态连续 · 持物归属与夹爪驱动完整保留',
      'mem.kickerIntent': '意图层状态 · Intent Layer',
      'mem.kickerPhys': '物理记忆账本 · PhysicalMemory',
      'mem.figCaption': '截取自 L1（LIBERO / MuJoCo）真实 1080p 仿真实录：00:15.8 用户改口后，物理记忆完整延续持物状态并先将橙汁安全放回桌面，随后重新观测并完成牛奶放置。',
      'try.eyebrow': 'TRY STREAMRUA · 交互式示意',
      'try.title': '如果机器人已经开始执行，你现在改变主意会发生什么？',
      'try.desc': '点击右侧不同语音指令，实时切换观察系统决策、仿真演示画面与动作队列变化。以下内容基于预录仿真画面与状态机交互示意，无需在线部署大模型。',
      'try.walkthroughBadge': '交互式示意',
      'try.playMp4': '▶ 播放原速录像',
      'try.backStill': '✕ 返回静帧示意',
      'try.cmd.keep.quote': '“继续刚才的任务”',
      'try.cmd.keep.desc': '保持当前任务与运动队列，平稳完成原有目标',
      'try.cmd.append.quote': '“还有，把最上面的抽屉完全打开”',
      'try.cmd.append.desc': '不中断当前动作，在队列尾部无缝追加新任务',
      'try.cmd.replace.quote': '“等等，我想要牛奶”',
      'try.cmd.replace.desc': '撤销未执行的旧队列，先放回手中橙汁再重规划抓牛奶',
      'try.cmd.hold.quote': '“暂停一下”',
      'try.cmd.hold.desc': '立刻暂停轨迹推进，双臂继续保持当前夹持与负载姿态',
      'try.tel.utterance': '当前用户指令',
      'try.tel.held': '当前持有物体',
      'try.tel.active': '正在执行的动作',
      'try.tel.revoked': '已撤销的动作',
      'try.tel.next': '下一步计划',
      'arch.heading': '系统架构与五大核心创新',
      'arch.sub': '切换查看三大能力支柱与完整三轨控制流水线，点击任意图幅放大审阅细节。',
      'arch.tab.pillars': '三大平台实景全景',
      'arch.tab.pipeline': '完整三轨控制流水线',
      'arch.zoom': '放大查看',
      'inn.i1.title': '边思考，边行动',
      'inn.i1.desc': 'Astra 逐行流式输出结构化动作，首行通过语法与物理前置校验即可立刻启动机械臂；双通道非阻塞推理结合动态跑道前瞻（NEXT / OBSERVE / END），在运动途中平稳衔接下一段规划。',
      'inn.i1.stat': '首行校验即动 · 动态跑道前瞻',
      'inn.i2.title': '改变计划，保留物理记忆',
      'inn.i2.desc': '跨任务持久维护每只末端的持物归属、夹爪驱动与接触历史，单一末端松开不会抹除另一端负载；融合 80 mm 平行夹爪标定与 ≥4 mm 离爪安全联锁，从底层杜绝误放与跌落。',
      'inn.i2.stat': '80 mm 行程标定 · ≥4 mm 离爪安全联锁',
      'inn.i3.title': '随时改口，即时重规划',
      'inn.i3.desc': 'Jev 结合实时持物快照执行字符指针指代消解，精准判定 KEEP / APPEND / REPLACE / HOLD 四大编排原语；版本化新鲜度门控确保每次改口及时撤销未执行的过期队列，杜绝旧指令回放。',
      'inn.i3.stat': '4 大意图原语 · 版本化新鲜度门控',
      'inn.i4.title': '主动发现偏差，自主纠正',
      'inn.i4.desc': '本地 VisualReviewer 与远端 Luna 独立并行巡检，仅在跨来源连续核验（streak ≥ 2）一致时提出异常质疑；结合 24 mm 深度扰动检测自动触发重新取景，由 Astra 给出闭环修正裁决。',
      'inn.i4.stat': '双源交叉核验 (streak ≥ 2) · 24 mm 深度扰动感知',
      'inn.i5.title': '一边行动，一边对话',
      'inn.i5.desc': '独立对话线程在执行期间实时响应进度追问，播音前严格执行四维事实核验（SUPPORTED / UPDATE / CURRENT / DIRECT），支持流式插话检测与语音播放中断。',
      'inn.i5.stat': '四维播前事实核验 · 流式插话检测与播音中断',
      'demos.heading': '三大仿真平台 · 六大端到端实录',
      'demos.sub': '同一套流式运行时无缝驱动单臂与双臂构型，点击任意场景查看原速录像、关键时刻时间线与完整对话脚本。',
      'demos.p1.title': '单臂 Franka Panda',
      'demos.p2.title': '双臂 Franka Panda',
      'demos.p3.title': '双臂 ARX X5',
      'demo.l1.title': '持物时改拿牛奶',
      'demo.l1.summary': '夹爪正握着橙汁悬停篮子上方，用户中途改口要牛奶；机器人放回橙汁并在牛奶横移 64 mm 后重新取景精准抓取放置。',
      'demo.l1.cue': '<strong>语音改口：</strong>“等等，我想要牛奶。”',
      'demo.l1.s1': '−64 mm 扰动恢复',
      'demo.l1.s2': '持物记忆归还',
      'demo.l2.title': '把抽屉恢复原样',
      'demo.l2.summary': '历经关闭、追加打开顶层与五轮连续语音交互后，系统依托跨轮情景记忆精准复原最初底层抽屉开度，误差控制在 10 mm 以内。',
      'demo.l2.cue': '<strong>跨轮指代：</strong>“把抽屉恢复到我进来时的样子。”',
      'demo.l2.s1': '5 轮连续对话',
      'demo.l2.s2': '≤10 mm 精准复原',
      'demo.t1.title': '双臂端锅，暂停后继续',
      'demo.t1.summary': '双臂协同端起锅具并响应“暂停”指令，保持 ≤5° 水平倾角稳稳承重悬停，听见“继续”后平稳前送至目标位姿。',
      'demo.t1.cue': '<strong>半空叫停：</strong>“暂停。” → “继续，到那儿就端着。”',
      'demo.t1.s1': '≤5° 水平保持',
      'demo.t1.s2': '≥1.5 s 承重悬停',
      'demo.t2.title': '回答中途换手',
      'demo.t2.summary': '机器人刚说出“左手…”即在回答过程中接受新指令，立即中断旧语音并规划双臂共持相位，完成麦克风空中交接并回报右手持有。',
      'demo.t2.cue': '<strong>插话打断：</strong>“左手…” → “换到另一只手上，继续举着。”',
      'demo.t2.s1': '语音插话打断',
      'demo.t2.s2': '双臂空中交接',
      'demo.d1.title': '外力扰动后对齐积木',
      'demo.d1.summary': '严守“沿桌面推行不抓起”约束，在红色 T 型积木遭遇 22 N 外力冲量偏转后，双源视觉核验驱动闭环重调推力方向，最终对齐精度优于 7 mm。',
      'demo.d1.cue': '<strong>物理约束：</strong>“推红色积木，跟灰色的轮廓对齐。不要拿起来。”',
      'demo.d1.s1': '22 N 冲量恢复',
      'demo.d1.s2': '<7 mm 对齐精度',
      'demo.d2.title': '听到追加要求后复奏',
      'demo.d2.summary': '持木锤快速有力连敲第 1、3、2 片琴键（接触力 4.26–6.55 N），响应追加指令“把刚才第一下再敲一遍”，凭历史落点记忆精准复奏第 1 片。',
      'demo.d2.cue': '<strong>追加复奏：</strong>“把刚才第一下再敲一遍。”',
      'demo.d2.s1': '>0.3 m/s 敲击',
      'runtime.heading': '通用可插拔运行时与五维模型栈',
      'runtime.sub': '单控制线程管理连续物理会话，五个并发子系统均通过清晰协议解耦，支持按需替换任意本地或云端后端与自定义机器人设备。',
      'stack.th.module': '子系统模块',
      'stack.th.backend': '参考模型 / 引擎',
      'stack.th.deploy': '部署形态',
      'stack.th.role': '核心职责',
      'stack.localCpu': '本机 CPU',
      'stack.localGpu': '本机 GPU · BF16',
      'stack.remotePlan': '远程流式规划',
      'stack.dualSession': '双路独立会话',
      'stack.r1.role': '接收 16 kHz 流式音频，流式检测用户开口与插话打断，实时提交定稿文本。',
      'stack.r2.role': '融合用户原话与物理持物快照判定 KEEP / APPEND / REPLACE / HOLD，并协同视觉巡检与事实核验。',
      'stack.r3.role': '逐行流式生成可执行动作序列，首行校验即动，并在异常重观测后给出最终纠偏裁决。',
      'stack.r4.role': '一路独立执行远端视觉交叉复核，一路并行基于真实物理进度生成异步进度回答。',
      'stack.r5.role': '将四维核验通过的回复即时合成为自然语音，并支持流式插话检测与语音播放中断。',
      'code.pythonTitle': 'Python · 接入自定义机器人与模型后端',
      'code.cliTitle': '快速开始 · CPU 运行时验证',
      'code.bibTitle': '学术引用 · BibTeX',
      'code.copy': '复制代码',
      'code.copyBib': '复制 BibTeX',
      'code.copied': '已复制 ✓',
      'footer.player': '离线六场连播剧场 ↗',
      'footer.top': '回到顶部 ↑',
      'modal.transcript': '多轮语音交互脚本 · Spoken Turns',
      'modal.openMp4': '打开 1080p 原片 ↗',
      'modal.user': '用户',
      'modal.robot': '机器人'
    },
    en: {
      pageTitle: 'Skydive StreamRUA · Streaming Robot-Use Agents',
      skip: 'Skip to six demos',
      'nav.overview': 'Overview',
      'nav.memory': 'Memory',
      'nav.try': 'Try It',
      'nav.architecture': 'Innovations',
      'nav.demos': 'Demos',
      'nav.runtime': 'Runtime',
      'nav.sourceCode': 'Source Code',
      'hero.watchDemo': 'Watch Demo',
      'hero.brandSub': 'Streaming Robot-Use Agent',
      'hero.view.concept': 'Concept Art',
      'hero.view.sim': 'Live Motion',
      'hero.s1.meta': 'Mid-Grasp Replanning · Streaming Control',
      'hero.s1.title': 'Intent can change instantly.<br>Physical state must endure.',
      'hero.s1.desc': 'Hear spoken course-corrections and questions in motion, then continue planning from the current physical state.',
      'hero.s1.cta1': 'Watch Film 01:52',
      'hero.s1.cta2': 'Try StreamRUA ↓',
      'hero.s2.meta': 'Bimanual Load Hold & Mid-Air Handover',
      'hero.s2.title': 'Bimanual Load Custody Through Mid-Air Pause & Handover',
      'hero.s2.desc': 'MultiHand tracks contact phases and load ownership independently per arm: keep a lifted pot level and gripped during mid-air pauses, and accept new commands mid-reply for dual-arm handovers.',
      'hero.s2.cta1': 'Watch Pot Hold',
      'hero.s2.cta2': 'Watch Handover',
      'hero.s3.meta': 'Perturbation Recovery & Episodic Recall',
      'hero.s3.title': 'Detect External Perturbations, Re-Observe & Self-Correct',
      'hero.s3.desc': 'Cross-verify local Jev and remote Luna reviews to replan pushing vectors after a 22 N disturbance back to <7 mm alignment, and recall prior strikes accurately from episodic memory.',
      'hero.s3.cta1': 'Watch Alignment',
      'hero.s3.cta2': 'Watch Xylophone',
      'film.heading': 'What is streaming embodied control?',
      'film.coverLabel': 'Play Full Film: Interrupt & Pause · 01:52',
      'film.ch1': 'Grasp Juice',
      'film.ch2': 'Mid-Grasp Switch',
      'film.ch3': 'Milk −64mm Shift',
      'film.ch4': 'Bimanual Pot Hold',
      'film.p1': 'Conventional robot pipelines wait for complete plans before moving, forcing hard resets whenever a human changes goals or objects shift. <strong>Skydive StreamRUA</strong> decouples streaming speech, intent arbitration, line-by-line action generation, physical custody, and visual supervision into a live parallel loop.',
      'film.p2': 'When the user says “Wait, I’d like the milk instead” while orange juice is already lifted over the basket, the runtime promptly revokes pending steps, uses persistent <strong>physical memory</strong> to set the juice down safely, detects a 64 mm milk shift on re-observation, and seamlessly transitions to holding a lifted pot level on “Pause.”',
      'abstract.heading': 'Abstract',
      'abstract.p1': 'In live human-robot collaboration, spoken goals can be questioned, appended, replaced, or paused at any instant, while physical contact, load bearing, and spatial state evolve continuously. We introduce <strong>Skydive StreamRUA</strong>, a streaming robot-use control framework built on three architectural pillars:',
      'abstract.l1': '<strong>Think While Acting (Stream-While-Acting):</strong> Astra streams executable actions line by line so motion begins as soon as the first line clears safety validation, while a non-blocking lookahead scheduler prefetches future segments mid-flight.',
      'abstract.l2': '<strong>Change Plans, Keep Physical Memory (Persistent Physical Custody):</strong> A deterministic single control thread maintains <code>PhysicalMemory</code> and <code>MultiHand</code> ledgers across tasks—preserving held-object identity, gripper drive, and contact history across replacements, mid-air holds, and bimanual handovers.',
      'abstract.l3': '<strong>Dual-Source Verification &amp; Grounded Dialogue:</strong> Independent local <code>VisualReviewer</code> and remote <code>Luna</code> checks corroborate anomalies before Astra arbitrates recovery, while a parallel dialogue thread verifies four factual gates and supports streaming barge-in detection and speech playback interruption.',
      'abstract.p2': 'One unified modular <code>Runtime</code> seamlessly drives <strong>LIBERO</strong> (single Franka Panda), <strong>RoboTwin</strong> (dual Franka Panda), and <strong>RoboDojo</strong> (dual ARX X5) with clean pluggable interfaces for custom hardware and model backends.',
      'metrics.m1.label': 'Simulators & Embodiments',
      'metrics.m1.sub': 'LIBERO · RoboTwin · RoboDojo',
      'metrics.m2.label': 'End-to-End Voice Demos',
      'metrics.m2.sub': '09:31 Total Real-Time Footage',
      'metrics.m3.label': 'Concurrent Subsystems',
      'metrics.m3.sub': 'ASR · Jev · Astra · Luna · TTS',
      'metrics.m4.label': 'Intent Primitives',
      'metrics.m4.sub': 'KEEP · APPEND · REPLACE · HOLD',
      'mem.eyebrow': 'CORE INSIGHT · PERSISTENT PHYSICAL MEMORY',
      'mem.title': 'Change Plans, Keep Physical Memory',
      'mem.desc': 'Spoken goals can change at any moment, yet existing grasps, contact forces, and spatial poses remain physically real. StreamRUA decouples mutable intent from continuous physical state so every replan continues safely from reality.',
      'mem.step0': '01 Initial Goal',
      'mem.step1': '02 Grasp Juice',
      'mem.step2': '03 Mid-Task Switch · REPLACE',
      'mem.step3': '04 Return Juice Safely',
      'mem.step4': '05 Re-Locate & Grasp Milk',
      'mem.autoplay': '▶ Auto Play',
      'mem.pauseAuto': '⏸ Pause',
      'mem.trackIntent': 'User Intent',
      'mem.trackPhys': 'Physical State',
      'mem.in0.title': 'Get Orange Juice',
      'mem.in0.sub': '“Put the orange juice in the basket”',
      'mem.in1.title': '⚡ Spoken Switch',
      'mem.in1.sub': '“Wait, I’d like the milk instead”',
      'mem.in2.title': 'Get Milk',
      'mem.in2.sub': 'Replan grasp target online',
      'mem.bridge': '↓ REPLACE · Revoke pending queue, preserve physical ledger',
      'mem.pn0': 'Empty Hand',
      'mem.pn1': 'Grasp Juice',
      'mem.pn2': 'Holding Juice',
      'mem.pn3': 'Return Juice',
      'mem.pn4': 'Grasp Milk',
      'mem.brace': 'State Continuity · Object custody & gripper drive preserved',
      'mem.kickerIntent': 'Intent Layer',
      'mem.kickerPhys': 'PhysicalMemory Ledger',
      'mem.figCaption': 'Spoken intent on the upper track can switch mid-flight and revoke pending actions, while the lower physical memory ribbon remains unbroken—preserving object custody, contact state, and spatial pose.',
      'try.eyebrow': 'TRY STREAMRUA · INTERACTIVE WALKTHROUGH',
      'try.title': 'What happens if you change your mind after the robot starts moving?',
      'try.desc': 'Click different spoken commands on the right to inspect system decisions, recorded simulation scenes, and action-queue transitions. Powered by pre-recorded footage and a live state machine walkthrough.',
      'try.walkthroughBadge': 'Interactive Walkthrough',
      'try.playMp4': '▶ Play Real-Time Clip',
      'try.backStill': '✕ Back to Still View',
      'try.cmd.keep.quote': '“Keep going with the current task”',
      'try.cmd.keep.desc': 'Preserve the active intent and motion queue to finish smoothly',
      'try.cmd.append.quote': '“And open the top drawer all the way”',
      'try.cmd.append.desc': 'Append a follow-up goal to the queue tail without interrupting motion',
      'try.cmd.replace.quote': '“Wait, I’d like the milk instead”',
      'try.cmd.replace.desc': 'Revoke pending steps, return the held juice first, then grasp milk',
      'try.cmd.hold.quote': '“Pause for a second”',
      'try.cmd.hold.desc': 'Pause trajectory immediately while maintaining dual-arm grip and level pose',
      'try.tel.utterance': 'Current Utterance',
      'try.tel.held': 'Held Object',
      'try.tel.active': 'Active Action',
      'try.tel.revoked': 'Revoked Actions',
      'try.tel.next': 'Next Plan',
      'arch.heading': 'System Architecture & Five Core Innovations',
      'arch.sub': 'Switch between the three capability pillars and full three-track control pipeline. Click any diagram to zoom.',
      'arch.tab.pillars': 'Three Capability Pillars',
      'arch.tab.pipeline': 'Full 3-Track Pipeline',
      'arch.zoom': 'Zoom View',
      'inn.i1.title': 'Think While Acting',
      'inn.i1.desc': 'Astra streams structured motion lines and begins execution as soon as line one passes physical preconditions; dual-channel non-blocking inference with dynamic lookahead (NEXT / OBSERVE / END) keeps motion fluid.',
      'inn.i1.stat': 'First-Line Actuation · Non-Blocking Lookahead',
      'inn.i2.title': 'Change Plans, Keep Physical Memory',
      'inn.i2.desc': 'Tracks per-effector object custody, gripper drive, and contact history across intent switches so releasing one hand never erases the other’s load—backed by 80 mm ParallelJaw calibration and ≥4 mm release interlocks.',
      'inn.i2.stat': '80 mm Jaw Calibration · ≥4 mm Release Interlock',
      'inn.i3.title': 'Interrupt Anytime, Replan Online',
      'inn.i3.desc': 'Jev resolves coreferences with character-span grounding and physical custody snapshots into KEEP / APPEND / REPLACE / HOLD, while versioned freshness gating promptly revokes stale action queues.',
      'inn.i3.stat': '4 Intent Primitives · Versioned Freshness Gate',
      'inn.i4.title': 'Detect Deviations, Recover Autonomously',
      'inn.i4.desc': 'Local VisualReviewer and remote Luna cross-check observations independently (streak ≥ 2) alongside 24 mm depth-perturbation detection, triggering re-observation and closed-loop Astra recovery arbitration.',
      'inn.i4.stat': 'Cross-Source Streak ≥ 2 · 24 mm Depth Detection',
      'inn.i5.title': 'Act and Converse Concurrently',
      'inn.i5.desc': 'An asynchronous dialogue worker answers mid-task questions after passing four pre-speech grounding gates (SUPPORTED / UPDATE / CURRENT / DIRECT), supporting streaming barge-in detection and speech playback interruption.',
      'inn.i5.stat': '4-Gate Fact Check · Streaming Speech Barge-In',
      'demos.heading': 'Three Simulators · Six End-to-End Demos',
      'demos.sub': 'One streaming runtime driving single-arm and dual-arm embodiments. Click any scenario to inspect real-time video, interactive key moments, and full spoken turns.',
      'demos.p1.title': 'Single-Arm Franka Panda',
      'demos.p2.title': 'Dual-Arm Franka Panda',
      'demos.p3.title': 'Dual-Arm ARX X5',
      'demo.l1.title': 'Switch to Milk Mid-Grasp',
      'demo.l1.summary': 'While holding orange juice above the basket, the user switches to milk; the arm sets the juice down safely, re-observes a 64 mm milk shift, and completes placement.',
      'demo.l1.cue': '<strong>Spoken Switch:</strong> “Wait, I’d like the milk instead.”',
      'demo.l1.s1': '−64 mm Shift Recovery',
      'demo.l1.s2': 'Safe Juice Return',
      'demo.l2.title': 'Restore Initial Drawer State',
      'demo.l2.summary': 'Across five spoken turns—closing, opening the top drawer, and recalling the start—episodic memory restores the bottom drawer opening within 10 mm.',
      'demo.l2.cue': '<strong>Multi-Turn Recall:</strong> “Put the drawers back the way they were when I came in.”',
      'demo.l2.s1': '5 Spoken Turns',
      'demo.l2.s2': '≤10 mm Restore',
      'demo.t1.title': 'Bimanual Pot Lift & Pause',
      'demo.t1.summary': 'Both arms lift the pot together, hold it level within 5° for over 1.5 s upon hearing “Pause,” and resume smooth forward delivery on “Go on.”',
      'demo.t1.cue': '<strong>Mid-Air Pause:</strong> “Pause.” → “Go on. Hold it there.”',
      'demo.t1.s1': '≤5° Level Stability',
      'demo.t1.s2': '≥1.5 s Load Hold',
      'demo.t2.title': 'Mid-Speech Handover',
      'demo.t2.summary': 'Interrupted while saying “Left hand…”, the robot accepts the new command mid-reply, stops playback, plans a dual-contact transfer phase, and hands the microphone cleanly to its right hand.',
      'demo.t2.cue': '<strong>Barge-In:</strong> “Left hand…” → “Switch to the other hand and keep it up.”',
      'demo.t2.s1': 'Spoken Barge-In',
      'demo.t2.s2': 'Dual-Arm Handover',
      'demo.d1.title': 'Recover Alignment After Impulse',
      'demo.d1.summary': 'Respecting the no-lift pushing constraint, dual-source supervision detects a 22 N external disturbance and redirects pushing vectors to align within 7 mm.',
      'demo.d1.cue': '<strong>Constraint:</strong> “Push the red block into the gray outline. Don’t lift it.”',
      'demo.d1.s1': '22 N Impulse Recovery',
      'demo.d1.s2': '<7 mm Alignment',
      'demo.d2.title': 'Replay First Xylophone Note',
      'demo.d2.summary': 'Strikes bars 1, 3, and 2 swiftly with measured 4.26–6.55 N contact impulses, then recalls exact bar-1 geometry on “Play the first note again.”',
      'demo.d2.cue': '<strong>Follow-Up Replay:</strong> “Play the first note again.”',
      'demo.d2.s1': '>0.3 m/s Strike',
      'runtime.heading': 'Universal Pluggable Runtime & 5-Subsystem Stack',
      'runtime.sub': 'A single deterministic control thread orchestrates continuous physical sessions while five decoupled subsystems let you swap local or cloud models and robot backends effortlessly.',
      'stack.th.module': 'Subsystem',
      'stack.th.backend': 'Reference Model / Engine',
      'stack.th.deploy': 'Deployment',
      'stack.th.role': 'Responsibility',
      'stack.localCpu': 'Local CPU',
      'stack.localGpu': 'Local GPU · BF16',
      'stack.remotePlan': 'Remote Streaming',
      'stack.dualSession': 'Dual Independent Sessions',
      'stack.r1.role': 'Streams 16 kHz audio, detects user speech onset and barge-in continuously, and commits finalized utterances.',
      'stack.r2.role': 'Combines transcripts and custody snapshots into KEEP / APPEND / REPLACE / HOLD while assisting visual review and reply checks.',
      'stack.r3.role': 'Streams validated executable action lines for prompt actuation and arbitrates closed-loop recovery after re-observation.',
      'stack.r4.role': 'Runs two isolated sessions concurrently for remote visual verification and physically grounded progress answers.',
      'stack.r5.role': 'Synthesizes four-gate verified responses into natural speech with streaming barge-in detection and playback interruption.',
      'code.pythonTitle': 'Python · Connect Custom Robots & Model Backends',
      'code.cliTitle': 'Quickstart · CPU Runtime Verification',
      'code.bibTitle': 'Citation · BibTeX',
      'code.copy': 'Copy',
      'code.copyBib': 'Copy BibTeX',
      'code.copied': 'Copied ✓',
      'footer.player': 'Offline 6-Demo Theater ↗',
      'footer.top': 'Back to Top ↑',
      'modal.transcript': 'Spoken Turns',
      'modal.openMp4': 'Open 1080p MP4 ↗',
      'modal.user': 'User',
      'modal.robot': 'Robot'
    }
  };

  /* --------------------------------------------------------------------------
   * 2. Hero Slide 1 Concept vs Real Sim Visual Toggle Data
   * -------------------------------------------------------------------------- */
  const HERO_VIEWS = {
    concept: {
      src: 'assets/hero-l1-real.jpg',
      zhAlt: 'Franka Panda 机械臂手持橙汁悬停在篮子上方，响应语音改口并生成流式重规划轨迹转向牛奶盒',
      enAlt: 'Franka Panda arm holding orange juice over the basket while replanning toward the milk carton'
    },
    sim: {
      src: 'assets/l1-003.webp',
      zhAlt: 'LIBERO MuJoCo 真实仿真画面：Franka Panda 持物改口并重新规划抓取牛奶',
      enAlt: 'LIBERO MuJoCo real simulation view: Franka Panda replanning mid-grasp to switch to milk'
    }
  };

  /* --------------------------------------------------------------------------
   * 3. Dual-Track Physical Memory Timeline Data (#memory-continuity)
   * -------------------------------------------------------------------------- */
  const MEMORY_STEPS = [
    {
      intentIdx: 0,
      physIdx: 0,
      bridgeActive: false,
      braceActive: false,
      zh: {
        intentTitle: '建立初始目标 v1：拿橙汁放入篮子',
        intentDesc: 'Jev 接收“帮我把橙汁放进篮子里”，生成版本化任务 v1，Astra 逐行流式输出靠近与抓取指令。',
        physTitle: '空手就绪 · 等待首次接触',
        physDesc: 'PhysicalMemory 记录末端处于空手开爪状态，场景快照已建立橙汁与牛奶的初始空间位姿。'
      },
      en: {
        intentTitle: 'Initialize Goal v1: Put Orange Juice in Basket',
        intentDesc: 'Jev parses “Put the orange juice in the basket” as intent v1, and Astra streams validated approach and grasp lines.',
        physTitle: 'Empty Hand · Ready for Contact',
        physDesc: 'PhysicalMemory records an open, empty gripper alongside the initial scene poses of both orange juice and milk.'
      }
    },
    {
      intentIdx: 0,
      physIdx: 1,
      bridgeActive: false,
      braceActive: false,
      zh: {
        intentTitle: '持续推进 v1：首行校验即动，向篮子运送',
        intentDesc: '机械臂在流式规划期间顺滑完成闭合与抬升，调度器在运动途中预取后续投放动作段。',
        physTitle: '抓取橙汁 · 写入持物归属与夹爪驱动',
        physDesc: '单控制线程确认平行夹爪稳定闭合接触橙汁，PhysicalMemory 将当前持物对象更新为 orange_juice。'
      },
      en: {
        intentTitle: 'Executing v1: Streamed Grasp & Transport',
        intentDesc: 'Motion begins as soon as line one clears validation, while lookahead prefetching prepares the upcoming basket placement.',
        physTitle: 'Grasped Juice · Custody Recorded',
        physDesc: 'The control loop verifies firm gripper contact on the orange juice and updates the PhysicalMemory custody ledger.'
      }
    },
    {
      intentIdx: 1,
      physIdx: 2,
      bridgeActive: true,
      braceActive: true,
      zh: {
        intentTitle: '⚡ 途中改口 · REPLACE（v1 → v2）',
        intentDesc: '用户突然说“等等，我想要牛奶”。Jev 立即判定为 REPLACE，及时撤销尚未执行的“投进篮子”动作，并切换意图版本为 v2。',
        physTitle: '持有橙汁 · 绝不凭空清空物理状态',
        physDesc: '尽管上层目标已改为牛奶，PhysicalMemory 完整保留“当前仍持有橙汁”的真实物理账本与夹爪驱动，绝不误松爪跌落。'
      },
      en: {
        intentTitle: '⚡ Spoken Switch · REPLACE (v1 → v2)',
        intentDesc: 'The user says “Wait, I’d like the milk instead.” Jev arbitrates REPLACE, promptly revoking pending drop actions and advancing to intent v2.',
        physTitle: 'Holding Juice · Physical Ledger Intact',
        physDesc: 'Even though the goal switched to milk, PhysicalMemory retains active orange-juice custody and gripper drive—preventing any mid-air drop.'
      }
    },
    {
      intentIdx: 2,
      physIdx: 3,
      bridgeActive: true,
      braceActive: true,
      zh: {
        intentTitle: '衔接新目标 v2：先安全清空末端负载',
        intentDesc: 'Astra 读取最新物理记忆账本，自主将“安全归还橙汁到桌面”编排为新计划的首批前置动作，再转向牛奶。',
        physTitle: '放回橙汁 · 离爪安全联锁确认释放',
        physDesc: '机械臂将橙汁平稳放回桌面安全区域，ParallelJaw 监测离爪行程 ≥4 mm 后才将持物账本清零为空手。'
      },
      en: {
        intentTitle: 'Transitioning to v2: Clear Gripper First',
        intentDesc: 'Grounded in PhysicalMemory, Astra schedules returning the held orange juice to a safe table spot before approaching the milk.',
        physTitle: 'Return Juice · Verified Safe Release',
        physDesc: 'The arm sets the juice down smoothly; only after ParallelJaw confirms ≥4 mm jaw clearance does custody transition back to empty.'
      }
    },
    {
      intentIdx: 2,
      physIdx: 4,
      bridgeActive: false,
      braceActive: false,
      zh: {
        intentTitle: '完成新目标 v2：捕获扰动并一次抓取牛奶',
        intentDesc: '靠近途中牛奶发生 −64 mm 突发横移，双源监督触发重观测，Astra 即时修正落点并将牛奶稳妥放进篮子。',
        physTitle: '抓取牛奶 · 物理记忆延续至新负载',
        physDesc: '末端重新建立对 milk 的持物归属与接触历史，从始至终构成一条无缝衔接的连续物理状态链。'
      },
      en: {
        intentTitle: 'Completing v2: Re-Observe Shift & Grasp Milk',
        intentDesc: 'When the milk shifts −64 mm during approach, supervision triggers re-observation and Astra updates the grasp to finish placement.',
        physTitle: 'Grasp Milk · Continuous Custody Chain',
        physDesc: 'PhysicalMemory records the new milk custody cleanly—maintaining one unbroken physical chain across the entire intent change.'
      }
    }
  ];

  /* --------------------------------------------------------------------------
   * 4. Try StreamRUA Interactive Walkthrough Data (#try-streamrua)
   * -------------------------------------------------------------------------- */
  const TRY_STATES = {
    keep: {
      op: 'KEEP',
      img: 'assets/l1-003.webp',
      videoPath: 'l1/l1.mp4',
      seekAt: 0,
      zh: {
        alt: 'LIBERO 仿真画面：保持当前抓取与放置橙汁队列',
        badge: 'Jev 决策 · KEEP',
        quote: '“继续刚才的任务”',
        behavior: '保持现有意图版本与流式动作队列，机械臂不中断、不重算，平稳完成原有放置目标',
        utterance: '“继续刚才的任务”',
        held: '橙汁（单臂稳定夹持中）',
        active: 'LIFT → MOVE(orange_juice → basket)',
        revoked: '无（当前队列全部保留）',
        next: 'PLACE(orange_juice → basket) → 松爪确认完成'
      },
      en: {
        alt: 'LIBERO simulation: keeping the active orange-juice grasp and placement queue',
        badge: 'Jev Decision · KEEP',
        quote: '“Keep going with the current task”',
        behavior: 'Preserve the active intent version and streaming action queue so the arm finishes placement smoothly',
        utterance: '“Keep going with the current task”',
        held: 'Orange juice (held by Panda gripper)',
        active: 'LIFT → MOVE(orange_juice → basket)',
        revoked: 'None (existing queue preserved)',
        next: 'PLACE(orange_juice → basket) → Release & verify'
      }
    },
    append: {
      op: 'APPEND',
      img: 'assets/l2-005.webp',
      videoPath: 'l2/l2.mp4',
      seekAt: 12.5,
      zh: {
        alt: 'LIBERO 抽屉任务仿真画面：在当前动作尾部追加打开顶层抽屉',
        badge: 'Jev 决策 · APPEND',
        quote: '“还有，把最上面的抽屉完全打开”',
        behavior: '不中断正在关闭抽屉的当前动作，将新目标平滑追加到待执行队列尾部',
        utterance: '“还有，把最上面的抽屉完全打开”',
        held: '空手（正在推合当前抽屉面板）',
        active: 'CLOSE(open_drawer) · 完成当前关严动作',
        revoked: '无（原有任务正常完成）',
        next: 'OBSERVE(top_drawer) → PULL_OPEN(top_drawer)'
      },
      en: {
        alt: 'LIBERO drawer simulation: appending top-drawer opening after closing the open drawer',
        badge: 'Jev Decision · APPEND',
        quote: '“And open the top drawer all the way”',
        behavior: 'Finish closing the currently open drawer without interruption, then seamlessly append the new goal to the queue tail',
        utterance: '“And open the top drawer all the way”',
        held: 'Empty hand (closing current drawer)',
        active: 'CLOSE(open_drawer) · Finish closing',
        revoked: 'None (current task completes)',
        next: 'OBSERVE(top_drawer) → PULL_OPEN(top_drawer)'
      }
    },
    replace: {
      op: 'REPLACE',
      img: 'assets/l1-003.webp',
      videoPath: 'l1/l1.mp4',
      seekAt: 15.0,
      zh: {
        alt: 'LIBERO 持物改口仿真画面：先放回橙汁再重新定位抓取牛奶',
        badge: 'Jev 决策 · REPLACE',
        quote: '“等等，我想要牛奶”',
        behavior: '替换目标并重新规划：先放回手中橙汁，再重新观测并抓取牛奶',
        utterance: '“等等，我想要牛奶”',
        held: '橙汁（PhysicalMemory 持续保留持物记录）',
        active: 'RETURN(orange_juice → table_safe) · 安全放回',
        revoked: 'PLACE(orange_juice → basket) [已撤销]',
        next: 'OBSERVE(milk) → 重新定位并抓取牛奶入篮'
      },
      en: {
        alt: 'LIBERO mid-grasp replanning simulation: returning orange juice before grasping milk',
        badge: 'Jev Decision · REPLACE',
        quote: '“Wait, I’d like the milk instead”',
        behavior: 'Replace goal and replan: set the held orange juice down safely first, then re-observe and grasp the milk',
        utterance: '“Wait, I’d like the milk instead”',
        held: 'Orange juice (custody retained in PhysicalMemory)',
        active: 'RETURN(orange_juice → table_safe) · Safe return',
        revoked: 'PLACE(orange_juice → basket) [REVOKED]',
        next: 'OBSERVE(milk) → Re-locate & place milk in basket'
      }
    },
    hold: {
      op: 'HOLD',
      img: 'assets/t1-004.webp',
      videoPath: 't1/t1.mp4',
      seekAt: 24.0,
      zh: {
        alt: 'RoboTwin 双臂端锅仿真画面：响应暂停指令，双臂保持水平悬停',
        badge: 'Jev 决策 · HOLD',
        quote: '“暂停一下”',
        behavior: '立刻暂停轨迹推进，MultiHand 双臂保持当前夹持状态与锅具水平姿态，等待恢复口令',
        utterance: '“暂停一下”',
        held: '双柄锅具（左右双臂协同承重并保持水平）',
        active: 'HOLD_POSE · 悬停保持当前末端位姿与夹持',
        revoked: 'MOVE_FORWARD(pot, +10 cm) [暂缓推进]',
        next: 'WAIT_RESUME · 监听“继续”后平稳恢复前送'
      },
      en: {
        alt: 'RoboTwin bimanual pot simulation: holding the lifted pot level during mid-air pause',
        badge: 'Jev Decision · HOLD',
        quote: '“Pause for a second”',
        behavior: 'Pause trajectory progression immediately while MultiHand maintains bimanual grip and level pot posture until resumed',
        utterance: '“Pause for a second”',
        held: 'Two-handled pot (level bimanual load custody)',
        active: 'HOLD_POSE · Hold current pose & dual-arm grip',
        revoked: 'MOVE_FORWARD(pot, +10 cm) [PAUSED]',
        next: 'WAIT_RESUME · Resume forward delivery on “Go on”'
      }
    }
  };

  /* --------------------------------------------------------------------------
   * 5. Architecture Figures Data (2 Tabs in #architecture)
   * -------------------------------------------------------------------------- */
  const FIGURES = {
    pillars: {
      src: 'assets/fig-three-pillars-real.jpg',
      tag: 'Fig. 1',
      zh: {
        alt: 'Skydive StreamRUA 三大能力支柱：流式边思考边行动、跨意图双臂物理记忆、双源视觉监督与扰动自恢复',
        caption: '三大核心能力全景：流式边思考边行动实现动态改口，MultiHand 物理记忆跨意图保持双臂承重与交接，双源视觉监督即时捕获外力扰动并闭环纠偏。'
      },
      en: {
        alt: 'Skydive StreamRUA three capability pillars: streaming plan-while-acting, persistent bimanual physical memory, and dual-source visual supervision with closed-loop recovery.',
        caption: 'Three core capability pillars: Stream-While-Acting enables mid-task replanning, MultiHand Physical Memory preserves bimanual load custody across switches, and Dual-Source Visual Supervision detects perturbations for closed-loop recovery.'
      }
    },
    pipeline: {
      src: 'assets/streamrua-pipeline.svg',
      tag: 'Fig. 2',
      zh: {
        alt: 'Skydive StreamRUA 完整三轨并行控制流水线与系统架构图',
        caption: '完整三轨控制流水线：语音（Voice）、规划（Model）与运动（Motion）并发协同。Jev 仲裁意图，Astra 逐行流式生成动作，单控制线程实时更新物理记忆，供重规划、双源视觉监督与四维核验语音对话共享。'
      },
      en: {
        alt: 'Full Skydive StreamRUA three-track streaming control pipeline and system architecture diagram.',
        caption: 'Full 3-track streaming pipeline: Voice, Model planning, and physical Motion run concurrently. Jev arbitrates intent, Astra streams validated actions line by line, and a single deterministic control loop updates PhysicalMemory for replanning, dual-source review, and grounded speech.'
      }
    }
  };

  const MEMORY_CONCEPT_FIGURE = {
    src: 'assets/fig-physical-memory-real.jpg',
    zh: { alt: '用户意图瞬时切换与持续物理记忆丝带概念图' },
    en: { alt: 'Concept diagram of instant user intent switching paired with an unbroken continuous physical memory ribbon' }
  };

  /* --------------------------------------------------------------------------
   * 6. Six Multi-Platform Scenarios Dataset (Exact Timestamps & Bilingual Turns)
   * -------------------------------------------------------------------------- */
  const DEMOS = {
    l1: {
      id: 'l1',
      theme: 't-cobalt',
      platform: 'LIBERO · MuJoCo · Franka Panda',
      poster: 'assets/l1-003.webp',
      video: VIDEO_BASE + 'l1/l1.mp4',
      duration: '01:01',
      zh: {
        title: 'L1 · 持物时改拿牛奶',
        desc: '橙汁已被夹爪举起至篮子上方时，用户中途改口要牛奶。系统保持持物物理记忆先将橙汁安全放回桌面；随后牛奶在机械臂靠近时发生 −64 mm 突发横移，双源监督与 Astra 重新取景修正抓取位置，最终稳妥放进篮子。',
        metric: '持物改口 · −64 mm 动态重观测恢复'
      },
      en: {
        title: 'L1 · Switch to Milk Mid-Grasp',
        desc: 'While orange juice is already lifted over the basket, the user switches to milk. StreamRUA preserves physical custody to place the juice back safely, detects a −64 mm milk displacement during approach, re-observes, and completes placement cleanly.',
        metric: 'Mid-Grasp Switch · −64 mm Shift Recovery'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '先拿橙汁', en: 'Start grasping orange juice' },
        { at: 13.11, clock: '00:13.1', zh: '“你拿到了吗？”', en: '“Have you got it?”' },
        { at: 15.60, clock: '00:15.6', zh: '“等等，我想要牛奶。”', en: '“Wait, I’d like the milk instead.”' },
        { at: 30.69, clock: '00:30.7', zh: '目标横移 64 mm', en: 'Milk shifted 64 mm' },
        { at: 31.16, clock: '00:31.2', zh: '重新观测', en: 'Re-observation triggered' },
        { at: 34.92, clock: '00:34.9', zh: '执行修正', en: 'Corrected grasp begins' },
        { at: 50.80, clock: '00:50.8', zh: '放入篮子松爪', en: 'Release into basket' }
      ],
      clips: [
        { channel: 'user', at: 960 / 48000, zh: '帮我把橙汁放进篮子里', en: 'Put the orange juice in the basket, please.' },
        { channel: 'user', at: 629325 / 48000, zh: '你拿到了吗？', en: 'Have you got it?' },
        { channel: 'user', at: 748793 / 48000, zh: '等等我想要牛奶', en: 'Wait, I’d like the milk instead.' },
        { channel: 'robot', at: 976252 / 48000, zh: '我…（检测到改口即刻打断旧回复）', en: 'I… (immediately interrupted on switch)' }
      ]
    },
    l2: {
      id: 'l2',
      theme: 't-cobalt',
      platform: 'LIBERO · MuJoCo · Franka Panda',
      poster: 'assets/l2-005.webp',
      video: VIDEO_BASE + 'l2/l2.mp4',
      duration: '03:13',
      zh: {
        title: 'L2 · 把抽屉恢复原样',
        desc: '历经关严抽屉、追加拉开顶层、再次关闭与连续五轮语音指令后，用户仅说一句“把抽屉恢复到我进来时的样子”。系统依托长程跨轮情景记忆精准定位最初打开的底层抽屉，并将其复原至初始开度（误差 ≤ 10 mm）。',
        metric: '5 轮连续对话 · ≤10 mm 跨轮精准复原'
      },
      en: {
        title: 'L2 · Restore Initial Drawer State',
        desc: 'After closing the open drawer, appending an instruction to open the top drawer, and closing again across five turns, the user asks to restore the initial state. Episodic memory recalls the original bottom drawer opening and restores it within 10 mm.',
        metric: '5 Spoken Turns · ≤10 mm Precision Restore'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '记录初始抽屉状态', en: 'Observe initial drawer state' },
        { at: 12.99, clock: '00:13.0', zh: '追加打开顶层', en: 'Append: open top drawer' },
        { at: 63.01, clock: '01:03.0', zh: '追问初始状态', en: 'Query initial state' },
        { at: 74.00, clock: '01:14.0', zh: '关上当前开着的抽屉', en: 'Close currently open drawer' },
        { at: 97.01, clock: '01:37.0', zh: '指令：恢复最初状态', en: 'Restore initial layout' },
        { at: 165.92, clock: '02:45.9', zh: '复原并核验底层抽屉', en: 'Restore & verify bottom drawer' }
      ],
      clips: [
        { channel: 'user', at: 5280 / 48000, zh: '把开着的那层抽屉彻底关严。', en: 'Close the open drawer all the way.' },
        { channel: 'user', at: 623316 / 48000, zh: '还有，把最上面的抽屉完全打开。', en: 'And open the top drawer all the way.' },
        { channel: 'user', at: 3024567 / 48000, zh: '一开始打开的是哪一层？', en: 'Which drawer was open at the start?' },
        { channel: 'user', at: 3552160 / 48000, zh: '先把现在开着的抽屉关上。', en: 'First close the drawer that’s open now.' },
        { channel: 'user', at: 4656645 / 48000, zh: '把抽屉恢复到我进来时的样子。', en: 'Put the drawers back the way they were when I came in.' },
        { channel: 'robot', at: 9174531 / 48000, zh: '夹爪目前没有接触物体。', en: 'The gripper isn’t touching anything right now.' }
      ]
    },
    t1: {
      id: 't1',
      theme: 't-emerald',
      platform: 'RoboTwin · SAPIEN 250 Hz · 双臂 Panda',
      poster: 'assets/t1-004.webp',
      video: VIDEO_BASE + 't1/t1.mp4',
      duration: '00:58',
      zh: {
        title: 'T1 · 双臂端锅，暂停后继续',
        desc: '双臂同步靠近两侧锅柄并水平端起锅具（锅底离桌 ≥5 cm）。听到“暂停”指令后，MultiHand 立即冻结双臂位姿并保持夹爪驱动承重悬停（倾角 ≤5°、悬停 ≥1.5 s）；听见“继续，到那儿就端着”后平稳前送并语音回报完成。',
        metric: '≤5° 水平保持 · ≥1.5 s 双臂稳态悬停'
      },
      en: {
        title: 'T1 · Bimanual Pot Lift & Pause',
        desc: 'Dual Panda arms grasp both handles and lift the pot level at least 5 cm off the table. On hearing “Pause,” MultiHand freezes pose with active gripper custody (≤5° tilt, ≥1.5 s hold), then smoothly delivers forward on “Go on. Hold it there.”',
        metric: '≤5° Level Stability · ≥1.5 s Load Hold'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '下达双手端锅指令', en: 'Bimanual pot lift command' },
        { at: 14.00, clock: '00:14.0', zh: '双臂同步靠近锅柄', en: 'Dual arms approach handles' },
        { at: 24.56, clock: '00:24.6', zh: '用户喊“暂停”', en: 'User says “Pause.”' },
        { at: 26.05, clock: '00:26.1', zh: '暂停生效，双臂稳持', en: 'Hold active, pot level' },
        { at: 28.44, clock: '00:28.4', zh: '指令：继续往前送', en: 'User says “Go on.”' },
        { at: 35.28, clock: '00:35.3', zh: '恢复并平稳前送', en: 'Smooth forward resume' },
        { at: 52.59, clock: '00:52.6', zh: 'Astra 完成确认与语音回报', en: 'Astra confirms & reports' }
      ],
      clips: [
        { channel: 'user', at: 2880 / 48000, zh: '用双手慢慢端起锅，保持水平，锅底离桌至少五厘米，往我这边送十厘米。', en: 'Slowly lift the pot with both hands. Keep it level, at least five centimeters off the table, and bring it ten centimeters toward me.' },
        { channel: 'user', at: 1178801 / 48000, zh: '暂停。', en: 'Pause.' },
        { channel: 'user', at: 1365020 / 48000, zh: '继续，到那儿就端着。', en: 'Go on. Hold it there.' },
        { channel: 'robot', at: 2685496 / 48000, zh: '我双手正端着锅。', en: 'I’m holding the pot with both hands.' }
      ]
    },
    t2: {
      id: 't2',
      theme: 't-emerald',
      platform: 'RoboTwin · SAPIEN 250 Hz · 双臂 Panda',
      poster: 'assets/t2-006.webp',
      video: VIDEO_BASE + 't2/t2.mp4',
      duration: '01:11',
      zh: {
        title: 'T2 · 回答中途换手',
        desc: '左手就近拿起麦克风后，用户追问持握的是哪只手。机器人刚吐出“左手…”即在回答过程中接受用户新指令，立即中断语音播报，规划双臂共持交接相位，确认右手稳定接管后才松开左手，并准确回报“现在是右手拿着”。',
        metric: '语音插话打断 · 双臂共持空中交接'
      },
      en: {
        title: 'T2 · Mid-Speech Bimanual Handover',
        desc: 'After picking up the microphone with its left hand, the robot begins answering “Left hand…” and accepts a handover command mid-reply. Speech playback stops immediately, MultiHand orchestrates a dual-contact mid-air transfer, and the robot confirms right-hand custody.',
        metric: 'Spoken Barge-In · Mid-Air Handover'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '用最近的手拿起麦克风', en: 'Pick up with closest hand' },
        { at: 13.09, clock: '00:13.1', zh: '追问哪只手拿着', en: 'Ask which hand holds it' },
        { at: 17.26, clock: '00:17.3', zh: '打断回答，要求换手', en: 'Barge-in: switch hands' },
        { at: 51.73, clock: '00:51.7', zh: '双臂共同支撑交接', en: 'Dual-hand shared custody' },
        { at: 55.81, clock: '00:55.8', zh: '左手释放，交给右手', en: 'Transferred to right hand' },
        { at: 66.97, clock: '01:07.0', zh: '确认完成并语音回报', en: 'Verified & spoken reply' }
      ],
      clips: [
        { channel: 'user', at: 2880 / 48000, zh: '用最近的那只手拿起麦克风。', en: 'Pick up the microphone with the hand closest to it.' },
        { channel: 'user', at: 628210 / 48000, zh: '现在是左手还是右手拿着？', en: 'Which hand is holding it, left or right?' },
        { channel: 'robot', at: 805698 / 48000, zh: '左手…', en: 'Left hand…' },
        { channel: 'user', at: 828686 / 48000, zh: '换到另一只手上，继续举着。', en: 'Switch to the other hand and keep it up.' },
        { channel: 'robot', at: 3342422 / 48000, zh: '现在是右手拿着。', en: 'It’s in my right hand now.' }
      ]
    },
    d1: {
      id: 'd1',
      theme: 't-amber',
      platform: 'RoboDojo · Isaac Sim 5.1 · 双臂 ARX X5',
      poster: 'assets/d1-004.webp',
      video: VIDEO_BASE + 'd1/d1.mp4',
      duration: '01:46',
      zh: {
        title: 'D1 · 外力扰动后对齐积木',
        desc: '双臂 ARX X5 严格遵守“沿桌面推动、不要拿起来”的物理约束，将红色 T 型积木推向灰色轮廓。途中积木遭遇 22 N 外力冲量发生平移与偏转；双源视觉监督立即触发核验与 Astra 重规划，重新调整推力向量并对齐至 7 mm 以内，最终松手回位。',
        metric: '22 N 外力扰动自恢复 · <7 mm 对齐精度'
      },
      en: {
        title: 'D1 · Perturbation Recovery Alignment',
        desc: 'Dual ARX X5 arms push a red T-block along the table into a gray outline without lifting it. Mid-way, a 22 N impulse knocks and rotates the block; dual-source supervision triggers re-verification and Astra redirects pushing vectors to achieve <7 mm alignment before homing.',
        metric: '22 N Impulse Recovery · <7 mm Accuracy'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '沿桌面推，不抓起', en: 'Slide along table, no lift' },
        { at: 33.14, clock: '00:33.1', zh: '长距离精准推行', en: 'Long-range table push' },
        { at: 52.06, clock: '00:52.1', zh: '22 N 外力扰动偏转', en: '22 N external disturbance' },
        { at: 63.04, clock: '01:03.0', zh: '双源视觉再次核验', en: 'Dual-source visual check' },
        { at: 67.82, clock: '01:07.8', zh: '闭环修正推行方向', en: 'Closed-loop corrective push' },
        { at: 86.58, clock: '01:26.6', zh: '对齐完成并双臂回位', en: 'Aligned & arms returned' }
      ],
      clips: [
        { channel: 'user', at: 8640 / 48000, zh: '推红色积木，跟灰色的轮廓对齐。不要拿起来，最后松开双手回到原位。', en: 'Push the red block into the gray outline. Don’t lift it. Then let go and return both hands to their starting positions.' },
        { channel: 'robot', at: 4978085 / 48000, zh: '双手已松开，回到原位。', en: 'Both hands have let go and returned to their starting positions.' }
      ]
    },
    d2: {
      id: 'd2',
      theme: 't-amber',
      platform: 'RoboDojo · Isaac Sim 5.1 · 双臂 ARX X5',
      poster: 'assets/d2-003.webp',
      video: VIDEO_BASE + 'd2/d2.mp4',
      duration: '01:22',
      zh: {
        title: 'D2 · 听到追加要求后复奏',
        desc: '机器人拾起小木锤，按“第 1 片 → 第 3 片 → 第 2 片”顺序以 >0.3 m/s 速度快速有力敲击木琴（实测接触力 6.55 N、5.41 N、4.26 N）。随后听到追加指令“把刚才第一下再敲一遍”，系统依据执行情景记忆精准找回第 1 片落点完成复奏。',
        metric: '>0.3 m/s 敲击 · 4.26–6.55 N · [1,3,2,1]'
      },
      en: {
        title: 'D2 · Replay First Xylophone Note',
        desc: 'The robot grasps a wooden mallet and briskly strikes bars 1, 3, and 2 at >0.3 m/s (measured impacts: 6.55 N, 5.41 N, 4.26 N). Upon receiving the follow-up “Play the first note again,” episodic execution memory recalls the exact bar-1 target for a crisp replay.',
        metric: '>0.3 m/s Strikes · 4.26–6.55 N · [1,3,2,1]'
      },
      points: [
        { at: 0, clock: '00:00.0', zh: '听懂顺序，拾取木锤', en: 'Parse order & grasp mallet' },
        { at: 38.63, clock: '00:38.6', zh: '第 1 下 · 第 1 片 · 6.55 N', en: 'Strike 1 · Bar 1 · 6.55 N' },
        { at: 47.93, clock: '00:47.9', zh: '第 2 下 · 第 3 片 · 5.41 N', en: 'Strike 2 · Bar 3 · 5.41 N' },
        { at: 51.24, clock: '00:51.2', zh: '第 3 下 · 第 2 片 · 4.26 N', en: 'Strike 3 · Bar 2 · 4.26 N' },
        { at: 63.31, clock: '01:03.3', zh: '追加：“把刚才第一下再敲一遍”', en: 'Append: “Play the first note again.”' },
        { at: 72.52, clock: '01:12.5', zh: '凭记忆精准复奏第 1 片', en: 'Replay bar 1 from memory' }
      ],
      clips: [
        { channel: 'user', at: 3360 / 48000, zh: '拿起小木锤，从左往右数，敲第一片，第三片，再敲第二片。每一下都要又快又有力。', en: 'Pick up the wooden mallet. Counting from the left, strike the first bar, then the third, then the second. Make each stroke quick and firm.' },
        { channel: 'user', at: 3038831 / 48000, zh: '把刚才第一下再敲一遍。', en: 'Play the first note again.' }
      ]
    }
  };

  /* --------------------------------------------------------------------------
   * 7. Navigation Bar: Scroll Elevation, Mobile Drawer & Active Section Spy
   * -------------------------------------------------------------------------- */
  const header = $('#masthead');
  const menuBtn = $('.menu');
  const navLinks = $$('#main-nav a');

  function closeMenu() {
    if (!menuBtn || !header) return;
    menuBtn.setAttribute('aria-expanded', 'false');
    header.classList.remove('expanded');
  }

  if (menuBtn) {
    menuBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const open = header.classList.toggle('expanded');
      menuBtn.setAttribute('aria-expanded', String(open));
    });
  }

  navLinks.forEach((link) => {
    link.addEventListener('click', closeMenu);
  });

  document.addEventListener('click', (e) => {
    if (header && !header.contains(e.target)) closeMenu();
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeMenu();
  });

  const navSections = navLinks.map((link) => $(link.getAttribute('href')));

  function updateNavPosition() {
    if (!header) return;
    header.classList.toggle('raised', window.scrollY > 24);
    const threshold = window.innerHeight * 0.42;
    let activeIdx = 0;
    navSections.forEach((sec, i) => {
      if (sec && sec.getBoundingClientRect().top <= threshold) {
        activeIdx = i;
      }
    });
    navLinks.forEach((link, i) => {
      if (i === activeIdx) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }

  window.addEventListener('scroll', updateNavPosition, { passive: true });
  window.addEventListener('resize', updateNavPosition);
  updateNavPosition();

  /* --------------------------------------------------------------------------
   * 8. Spotlight 3-Slide Hero Carousel + Slide 1 Concept/Sim View Toggle
   * -------------------------------------------------------------------------- */
  const slidesWrap = $('.slides');
  const slides = $$('.slide', slidesWrap || document);
  const dotBtns = $$('.dots button');
  const prevBtn = $('#previous');
  const nextBtn = $('#next');
  const heroBgImg = $('#hero-s1-bg');
  const heroViewBtns = $$('.hero-view-toggle [data-hero-view]');
  let slideIndex = 0;
  let swipeStart = null;
  let didSwipe = false;

  function setHeroView(viewKey) {
    const view = HERO_VIEWS[viewKey];
    if (!view) return;
    activeHeroView = viewKey;
    if (heroBgImg) {
      heroBgImg.src = view.src;
      heroBgImg.alt = currentLang === 'en' ? view.enAlt : view.zhAlt;
    }
    heroViewBtns.forEach((btn) => {
      const match = btn.dataset.heroView === viewKey;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-pressed', String(match));
    });
  }

  heroViewBtns.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      setHeroView(btn.dataset.heroView);
    });
  });

  function setSlide(targetIndex) {
    if (!slides.length) return;
    slideIndex = (targetIndex + slides.length) % slides.length;
    slides.forEach((slide, i) => {
      const isCurrent = i === slideIndex;
      const role = isCurrent
        ? 'current'
        : i === (slideIndex + 1) % slides.length
        ? 'following'
        : 'previous';

      if (!isCurrent && !slide.classList.contains('current') && !slide.classList.contains(role)) {
        slide.classList.add('wrap');
        requestAnimationFrame(() => requestAnimationFrame(() => slide.classList.remove('wrap')));
      }
      slide.classList.toggle('current', role === 'current');
      slide.classList.toggle('following', role === 'following');
      slide.classList.toggle('previous', role === 'previous');
      slide.setAttribute('aria-hidden', String(!isCurrent));
      $$('button, a', slide).forEach((el) => {
        el.inert = !isCurrent;
      });
      if (dotBtns[i]) {
        dotBtns[i].setAttribute('aria-pressed', String(isCurrent));
      }
    });
  }

  slides.forEach((slide, i) => {
    slide.addEventListener('click', (e) => {
      if (i !== slideIndex && (!didSwipe || !e.detail)) {
        setSlide(i);
      }
    });
  });

  dotBtns.forEach((btn, i) => {
    btn.addEventListener('click', () => setSlide(i));
  });

  if (prevBtn) prevBtn.addEventListener('click', () => setSlide(slideIndex - 1));
  if (nextBtn) nextBtn.addEventListener('click', () => setSlide(slideIndex + 1));

  if (slidesWrap) {
    slidesWrap.addEventListener('keydown', (e) => {
      if (e.target.closest('button, a') && e.target !== slidesWrap) return;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        setSlide(slideIndex + (e.key === 'ArrowLeft' ? -1 : 1));
      }
    });

    slidesWrap.addEventListener('pointerdown', (e) => {
      if (!e.isPrimary) return;
      didSwipe = false;
      if (e.target.closest('button, a, .hero-view-toggle')) return;
      swipeStart = { x: e.clientX, y: e.clientY, id: e.pointerId };
    });

    slidesWrap.addEventListener('pointerup', (e) => {
      if (!swipeStart || swipeStart.id !== e.pointerId) return;
      const dx = e.clientX - swipeStart.x;
      const dy = e.clientY - swipeStart.y;
      didSwipe = Math.abs(dx) > 52 && Math.abs(dx) > Math.abs(dy) * 1.4;
      if (didSwipe) setSlide(slideIndex + (dx < 0 ? 1 : -1));
      swipeStart = null;
    });

    slidesWrap.addEventListener('pointercancel', () => {
      swipeStart = null;
    });
  }

  setSlide(0);
  setHeroView(activeHeroView);

  /* --------------------------------------------------------------------------
   * 9. Featured Film (#intro-video) & Chapter Chips
   * -------------------------------------------------------------------------- */
  const introVideo = $('#intro-video');
  const filmCover = $('#film-cover');
  const chapterChips = $$('.chapter-chip[data-seek]');
  const watchMainBtn = $('#watch-main-film');

  function playMainFilm(seekTo) {
    if (!introVideo) return;
    if (filmCover) filmCover.hidden = true;
    introVideo.controls = true;

    const startPlayback = () => {
      if (typeof seekTo === 'number' && Number.isFinite(seekTo)) {
        try {
          introVideo.currentTime = seekTo;
        } catch (_) {}
      }
      introVideo.play().catch(() => {
        if (introVideo.paused && !introVideo.currentTime && filmCover) {
          filmCover.hidden = false;
        }
      });
    };

    if (typeof seekTo === 'number' && introVideo.readyState < 1) {
      introVideo.preload = 'auto';
      introVideo.addEventListener('loadedmetadata', startPlayback, { once: true });
      introVideo.load();
    } else {
      startPlayback();
    }
  }

  if (introVideo) {
    introVideo.controls = false;
    introVideo.addEventListener('play', () => {
      if (filmCover) filmCover.hidden = true;
      introVideo.controls = true;
    });
    introVideo.addEventListener('ended', () => {
      introVideo.controls = false;
      if (filmCover) filmCover.hidden = false;
    });
    introVideo.addEventListener('timeupdate', () => {
      const t = introVideo.currentTime;
      let activeIdx = 0;
      chapterChips.forEach((chip, i) => {
        if (t >= Number(chip.dataset.seek) - 0.15) activeIdx = i;
      });
      chapterChips.forEach((chip, i) => {
        const active = i === activeIdx;
        chip.classList.toggle('active', active);
        chip.setAttribute('aria-pressed', String(active));
      });
    });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting && !introVideo.paused) {
          introVideo.pause();
        }
      }).observe(introVideo);
    }
  }

  if (filmCover) {
    filmCover.addEventListener('click', () => playMainFilm());
  }

  chapterChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      const targetTime = Number(chip.dataset.seek);
      chapterChips.forEach((c) => {
        const isMe = c === chip;
        c.classList.toggle('active', isMe);
        c.setAttribute('aria-pressed', String(isMe));
      });
      playMainFilm(targetTime);
    });
  });

  if (watchMainBtn) {
    watchMainBtn.addEventListener('click', (e) => {
      e.preventDefault();
      const target = $('#research');
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setTimeout(() => playMainFilm(0), 260);
    });
  }

  /* --------------------------------------------------------------------------
   * 10. Dual-Track Physical Memory Timeline (#memory-continuity)
   * -------------------------------------------------------------------------- */
  const memoryCard = $('#memory-timeline');
  const memStepBtns = $$('.step-pill[data-mem-step]');
  const intentNodes = $$('[data-intent-node]');
  const railLines = $$('[data-rail-line]');
  const physNodes = $$('[data-phys-node]');
  const replaceBridge = $('#replace-bridge');
  const continuityBrace = $('#continuity-brace');
  const memIntentTitle = $('#mem-intent-title');
  const memIntentDesc = $('#mem-intent-desc');
  const memPhysTitle = $('#mem-phys-title');
  const memPhysDesc = $('#mem-phys-desc');
  const memAutoBtn = $('#memory-autoplay');

  function updateAutoplayButtonLabel() {
    if (!memAutoBtn) return;
    const playing = Boolean(memoryAutoTimer);
    memAutoBtn.classList.toggle('playing', playing);
    memAutoBtn.setAttribute('aria-pressed', String(playing));
    memAutoBtn.textContent = I18N[currentLang][playing ? 'mem.pauseAuto' : 'mem.autoplay'];
  }

  function stopMemoryAutoplay() {
    if (memoryAutoTimer) {
      clearInterval(memoryAutoTimer);
      memoryAutoTimer = null;
    }
    updateAutoplayButtonLabel();
  }

  function renderMemoryStep(stepIdx) {
    const idx = Math.max(0, Math.min(MEMORY_STEPS.length - 1, Number(stepIdx) || 0));
    const data = MEMORY_STEPS[idx];
    const copy = data[currentLang];
    activeMemStep = idx;

    if (memoryCard) memoryCard.dataset.activeStep = String(idx);

    memStepBtns.forEach((btn) => {
      const match = Number(btn.dataset.memStep) === idx;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-selected', String(match));
      btn.setAttribute('aria-pressed', String(match));
    });

    intentNodes.forEach((node) => {
      const nIdx = Number(node.dataset.intentNode);
      node.classList.toggle('active', nIdx === data.intentIdx);
      node.classList.toggle('revoked', nIdx === 0 && data.intentIdx >= 1);
    });

    railLines.forEach((line) => {
      const rIdx = Number(line.dataset.railLine);
      line.classList.toggle('is-switch', rIdx === 0 && data.intentIdx >= 1);
      line.classList.toggle('active', rIdx === 1 && data.intentIdx >= 2);
    });

    physNodes.forEach((node) => {
      const pIdx = Number(node.dataset.physNode);
      node.classList.toggle('active', pIdx === data.physIdx);
      node.classList.toggle('passed', pIdx < data.physIdx);
    });

    if (replaceBridge) {
      replaceBridge.classList.toggle('active', data.bridgeActive);
      replaceBridge.classList.toggle('is-active', data.bridgeActive);
    }
    if (continuityBrace) {
      continuityBrace.classList.toggle('active', data.braceActive);
      continuityBrace.classList.toggle('is-active', data.braceActive);
    }

    if (memIntentTitle) memIntentTitle.textContent = copy.intentTitle;
    if (memIntentDesc) memIntentDesc.textContent = copy.intentDesc;
    if (memPhysTitle) memPhysTitle.textContent = copy.physTitle;
    if (memPhysDesc) memPhysDesc.textContent = copy.physDesc;
  }

  memStepBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      stopMemoryAutoplay();
      renderMemoryStep(Number(btn.dataset.memStep));
    });
  });

  if (memAutoBtn) {
    memAutoBtn.addEventListener('click', () => {
      if (memoryAutoTimer) {
        stopMemoryAutoplay();
        return;
      }
      renderMemoryStep((activeMemStep + 1) % MEMORY_STEPS.length);
      memoryAutoTimer = setInterval(() => {
        renderMemoryStep((activeMemStep + 1) % MEMORY_STEPS.length);
      }, 2600);
      updateAutoplayButtonLabel();
    });
  }

  renderMemoryStep(activeMemStep);
  updateAutoplayButtonLabel();

  /* --------------------------------------------------------------------------
   * 11. Try StreamRUA Interactive Playground (#try-streamrua)
   * -------------------------------------------------------------------------- */
  const tryCmdBtns = $$('.try-cmd-card[data-try]');
  const tryMediaImg = $('#try-media-img');
  const tryMediaVideo = $('#try-media-video');
  const tryOpBadge = $('#try-op-badge');
  const tryCaptionQuote = $('#try-caption-quote');
  const tryCaptionBehavior = $('#try-caption-behavior');
  const tryPlayMp4Btn = $('#try-play-mp4');
  const telUtterance = $('#tel-utterance');
  const telHeld = $('#tel-held');
  const telActive = $('#tel-active');
  const telRevoked = $('#tel-revoked');
  const telNext = $('#tel-next');
  let tryVideoMode = false;

  function exitTryVideoMode() {
    tryVideoMode = false;
    if (tryMediaVideo) {
      tryMediaVideo.pause();
      tryMediaVideo.hidden = true;
    }
    if (tryMediaImg) tryMediaImg.hidden = false;
    if (tryPlayMp4Btn) {
      tryPlayMp4Btn.textContent = I18N[currentLang]['try.playMp4'];
      tryPlayMp4Btn.classList.remove('is-playing');
      tryPlayMp4Btn.setAttribute('aria-pressed', 'false');
    }
  }

  function renderTryState(key) {
    const state = TRY_STATES[key];
    if (!state) return;
    activeTryKey = key;
    const copy = state[currentLang];

    tryCmdBtns.forEach((btn) => {
      const match = btn.dataset.try === key;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-checked', String(match));
      btn.setAttribute('aria-pressed', String(match));
    });

    if (tryMediaImg) {
      tryMediaImg.src = state.img;
      tryMediaImg.alt = copy.alt;
    }
    if (tryOpBadge) {
      tryOpBadge.textContent = copy.badge;
      tryOpBadge.setAttribute('data-op', state.op);
    }
    if (tryCaptionQuote) tryCaptionQuote.textContent = copy.quote;
    if (tryCaptionBehavior) tryCaptionBehavior.textContent = copy.behavior;

    if (telUtterance) telUtterance.textContent = copy.utterance;
    if (telHeld) telHeld.textContent = copy.held;
    if (telActive) telActive.textContent = copy.active;
    if (telRevoked) {
      telRevoked.textContent = copy.revoked;
      telRevoked.classList.toggle('revoked-text', state.op === 'REPLACE' || state.op === 'HOLD');
    }
    if (telNext) telNext.textContent = copy.next;

    if (tryPlayMp4Btn) {
      tryPlayMp4Btn.textContent = I18N[currentLang][tryVideoMode ? 'try.backStill' : 'try.playMp4'];
      tryPlayMp4Btn.classList.toggle('is-playing', tryVideoMode);
    }
  }

  tryCmdBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (tryVideoMode) exitTryVideoMode();
      renderTryState(btn.dataset.try);
    });
  });

  if (tryPlayMp4Btn && tryMediaVideo) {
    tryPlayMp4Btn.addEventListener('click', () => {
      if (tryVideoMode) {
        exitTryVideoMode();
        return;
      }
      const state = TRY_STATES[activeTryKey];
      if (!state) return;
      if (introVideo && !introVideo.paused) introVideo.pause();

      tryVideoMode = true;
      const targetSrc = VIDEO_BASE + state.videoPath;
      tryMediaVideo.poster = state.img;
      if (tryMediaVideo.getAttribute('src') !== targetSrc) {
        tryMediaVideo.src = targetSrc;
      }
      tryMediaVideo.hidden = false;
      if (tryMediaImg) tryMediaImg.hidden = true;
      tryPlayMp4Btn.textContent = I18N[currentLang]['try.backStill'];
      tryPlayMp4Btn.classList.add('is-playing');
      tryPlayMp4Btn.setAttribute('aria-pressed', 'true');

      const seekAndPlay = () => {
        if (typeof state.seekAt === 'number' && state.seekAt > 0) {
          try {
            tryMediaVideo.currentTime = state.seekAt;
          } catch (_) {}
        }
        tryMediaVideo.play().catch(() => {});
      };

      if (tryMediaVideo.readyState < 1) {
        tryMediaVideo.addEventListener('loadedmetadata', seekAndPlay, { once: true });
        tryMediaVideo.load();
      } else {
        seekAndPlay();
      }
    });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting && !tryMediaVideo.paused) {
          tryMediaVideo.pause();
        }
      }).observe(tryMediaVideo);
    }
  }

  renderTryState(activeTryKey);

  /* --------------------------------------------------------------------------
   * 12. Architecture Figure Switcher & Zoom Lightbox (#figure-detail)
   * -------------------------------------------------------------------------- */
  const figTabs = $$('.figure-tab[data-fig]');
  const activeFigImg = $('#active-figure-img');
  const activeFigTag = $('#active-figure-tag');
  const activeFigCaption = $('#active-figure-caption');
  const figureDialog = $('#figure-detail');
  const figureDetailImg = $('#figure-detail-img');

  function selectFigure(key) {
    const fig = FIGURES[key];
    if (!fig) return;
    activeFigKey = key;
    const copy = fig[currentLang];

    figTabs.forEach((tab) => {
      const match = tab.dataset.fig === key;
      tab.classList.toggle('active', match);
      tab.setAttribute('aria-selected', String(match));
      tab.setAttribute('aria-pressed', String(match));
    });

    if (activeFigImg) {
      activeFigImg.src = fig.src;
      activeFigImg.alt = copy.alt;
    }
    if (activeFigTag) activeFigTag.textContent = fig.tag;
    if (activeFigCaption) activeFigCaption.textContent = copy.caption;
  }

  figTabs.forEach((tab) => {
    tab.addEventListener('click', () => selectFigure(tab.dataset.fig));
  });

  function openFigureLightbox(customFig) {
    if (!figureDialog) return;
    const fig = customFig || FIGURES[activeFigKey];
    const copy = fig[currentLang];
    if (figureDetailImg) {
      figureDetailImg.src = fig.src;
      figureDetailImg.alt = copy.alt;
    }
    figureDialog.showModal();
    figureDialog.scrollTop = 0;
  }

  const figZoomTrigger = $('#figure-zoom-trigger');
  const openFigZoomBtn = $('#open-figure-zoom');
  const memZoomTrigger = $('#memory-figure-zoom');
  const openMemZoomBtn = $('#open-memory-zoom');

  if (figZoomTrigger) figZoomTrigger.addEventListener('click', () => openFigureLightbox());
  if (openFigZoomBtn) openFigZoomBtn.addEventListener('click', () => openFigureLightbox());
  if (memZoomTrigger) memZoomTrigger.addEventListener('click', () => openFigureLightbox(MEMORY_CONCEPT_FIGURE));
  if (openMemZoomBtn) openMemZoomBtn.addEventListener('click', () => openFigureLightbox(MEMORY_CONCEPT_FIGURE));

  if (figureDialog) {
    figureDialog.addEventListener('click', (e) => {
      if (e.target === figureDialog || e.target === figureDetailImg) {
        figureDialog.close();
      }
    });
  }

  selectFigure(activeFigKey);

  /* --------------------------------------------------------------------------
   * 13. Six-Scenario Video & Timeline Modal (#scene-modal)
   * -------------------------------------------------------------------------- */
  const sceneModal = $('#scene-modal');
  const sceneCode = $('#scene-code');
  const sceneTitle = $('#scene-title');
  const sceneDesc = $('#scene-desc');
  const sceneVideo = $('#scene-video');
  const sceneMarks = $('#scene-marks');
  const sceneClips = $('#scene-clips');
  const sceneMetric = $('#scene-metric');
  const sceneDownload = $('#scene-download');

  function formatClock(sec) {
    const clamped = Math.max(0, Math.round(sec * 10));
    const mins = Math.floor(clamped / 600);
    const secs = Math.floor((clamped % 600) / 10);
    return String(mins).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
  }

  function seekSceneVideo(timeSeconds) {
    if (!sceneVideo) return;
    const jump = () => {
      try {
        sceneVideo.currentTime = Math.max(0, timeSeconds);
      } catch (_) {}
      sceneVideo.play().catch(() => {});
    };
    if (sceneVideo.readyState < 1) {
      sceneVideo.addEventListener('loadedmetadata', jump, { once: true });
      sceneVideo.load();
    } else {
      jump();
    }
  }

  function highlightSceneMark(currentTime) {
    if (!sceneMarks) return;
    const buttons = $$('.mark-btn', sceneMarks);
    let activeIdx = 0;
    buttons.forEach((btn, i) => {
      if (currentTime >= Number(btn.dataset.at) - 0.65) activeIdx = i;
    });
    buttons.forEach((btn, i) => {
      const isAct = i === activeIdx;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', String(isAct));
    });
  }

  function renderSceneContent(demo) {
    const copy = demo[currentLang];
    const t = I18N[currentLang];

    if (sceneModal) sceneModal.className = demo.theme;
    if (sceneCode) sceneCode.textContent = demo.id.toUpperCase() + '  /  ' + demo.platform + '  ·  ' + demo.duration;
    if (sceneTitle) sceneTitle.textContent = copy.title;
    if (sceneDesc) sceneDesc.textContent = copy.desc;
    if (sceneMetric) sceneMetric.textContent = copy.metric;
    if (sceneDownload) sceneDownload.href = demo.video;

    if (sceneMarks) {
      sceneMarks.innerHTML = '';
      demo.points.forEach((pt, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'mark-btn' + (idx === 0 ? ' active' : '');
        btn.setAttribute('aria-pressed', String(idx === 0));
        btn.dataset.at = String(pt.at);
        btn.textContent = pt.clock + ' · ' + pt[currentLang];
        btn.addEventListener('click', () => {
          seekSceneVideo(Math.max(0, pt.at - 0.6));
          highlightSceneMark(pt.at);
        });
        sceneMarks.append(btn);
      });
    }

    if (sceneClips) {
      sceneClips.innerHTML = '';
      demo.clips.forEach((clip) => {
        const row = document.createElement('button');
        row.type = 'button';
        row.className = 'turn-item';
        row.style.textAlign = 'left';
        row.style.width = '100%';
        const timeCode = document.createElement('code');
        timeCode.textContent = formatClock(clip.at);
        const speaker = document.createElement('strong');
        speaker.textContent = clip.channel === 'user' ? t['modal.user'] : t['modal.robot'];
        const text = document.createElement('span');
        text.textContent = clip[currentLang];
        row.append(timeCode, speaker, text);
        row.addEventListener('click', () => seekSceneVideo(Math.max(0, clip.at - 0.4)));
        sceneClips.append(row);
      });
    }
  }

  function openDemoModal(id) {
    const demo = DEMOS[id];
    if (!demo || !sceneModal || !sceneVideo) return;
    if (introVideo && !introVideo.paused) introVideo.pause();
    if (tryMediaVideo && !tryMediaVideo.paused) tryMediaVideo.pause();

    activeDemoKey = id;
    renderSceneContent(demo);

    sceneVideo.poster = demo.poster;
    sceneVideo.src = demo.video;
    sceneVideo.load();

    sceneModal.showModal();
    sceneModal.scrollTop = 0;
    sceneVideo.play().catch(() => {});
  }

  if (sceneVideo) {
    sceneVideo.addEventListener('timeupdate', () => {
      highlightSceneMark(sceneVideo.currentTime);
    });
  }

  if (sceneModal) {
    sceneModal.addEventListener('click', (e) => {
      if (e.target === sceneModal) sceneModal.close();
    });
    sceneModal.addEventListener('close', () => {
      activeDemoKey = null;
      if (sceneVideo) {
        sceneVideo.pause();
        sceneVideo.removeAttribute('src');
        sceneVideo.load();
      }
    });
  }

  $$('[data-open-demo]').forEach((trigger) => {
    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      openDemoModal(trigger.dataset.openDemo);
    });
  });

  /* --------------------------------------------------------------------------
   * 14. Copy-to-Clipboard Buttons (file:// safe fallback included)
   * -------------------------------------------------------------------------- */
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    return Promise.resolve(fallbackCopy(text));
  }

  function fallbackCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
    } catch (_) {}
    document.body.removeChild(ta);
  }

  $$('.copy-btn[data-copy]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const source = document.getElementById(btn.dataset.copy);
      if (!source) return;
      const text = source.textContent || '';
      copyText(text).then(() => {
        const key = btn.dataset.i18n || 'code.copy';
        btn.classList.add('copied');
        btn.textContent = I18N[currentLang]['code.copied'];
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(() => {
          btn.classList.remove('copied');
          btn.textContent = I18N[currentLang][key] || I18N[currentLang]['code.copy'];
        }, 1800);
      });
    });
  });

  /* --------------------------------------------------------------------------
   * 15. One-Click Bilingual Switcher (zh-CN <-> en)
   * -------------------------------------------------------------------------- */
  const langToggle = $('#lang-toggle');

  function applyLanguage(lang) {
    currentLang = lang === 'en' ? 'en' : 'zh';
    const dict = I18N[currentLang];

    document.documentElement.lang = currentLang === 'zh' ? 'zh-CN' : 'en';
    document.title = dict.pageTitle;

    if (langToggle) {
      langToggle.textContent = currentLang === 'zh' ? 'EN' : '中文';
      langToggle.setAttribute(
        'aria-label',
        currentLang === 'zh' ? 'Switch to English' : '切换为简体中文'
      );
    }

    $$('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (dict[key] !== undefined) {
        el.textContent = dict[key];
      }
    });

    $$('[data-i18n-html]').forEach((el) => {
      const key = el.dataset.i18nHtml;
      if (dict[key] !== undefined) {
        el.innerHTML = dict[key];
      }
    });

    setHeroView(activeHeroView);
    renderMemoryStep(activeMemStep);
    updateAutoplayButtonLabel();
    renderTryState(activeTryKey);
    selectFigure(activeFigKey);

    if (activeDemoKey && sceneModal && sceneModal.open) {
      renderSceneContent(DEMOS[activeDemoKey]);
    }
  }

  if (langToggle) {
    langToggle.addEventListener('click', () => {
      applyLanguage(currentLang === 'zh' ? 'en' : 'zh');
    });
  }

  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true });
  } else {
    boot();
  }
})();
