// Render archived strings as text, including the exact chat template delimiters.
// Used by the three public recordings, local exports and the loopback-only console.
'use strict'
function showRequest(parent,q,src,zh){
  const tr=(en,cn)=>zh?cn:en
  function put(p,tag,value='',style=''){
    const e=document.createElement(tag)
    if(style)e.className=style
    if(value!=='')e.textContent=String(value)
    p.append(e)
    return e
  }
  function pair(p,heading,copy){
    const block=put(p,'div')
    put(block,'h3',heading)
    put(block,'p',copy)
    return block
  }
  function literal(p,value,id){
    const pre=put(p,'pre',value)
    pre.id=id
    pre.tabIndex=0
    return pre
  }
  function details(p,name){
    const box=put(p,'details')
    put(box,'summary',name)
    return box
  }
  const box=document.createDocumentFragment()
  const noun=id=>id==='milk_1'?tr('milk','牛奶'):id==='orange_juice_1'?tr('orange juice','橙汁'):tr('unknown','未确定')
  const header=put(box,'div','','rq-head')
  put(header,'h2','GPU '+q.worker+'   /   '+tr('Camera at step ','取图于第 ')+q.step+tr('',' 步'))
  let disposition=tr('Visual review','视觉复核')
  if(q.kind==='command')disposition=tr('No handover recorded','尚无交接记录')
  if(q.first!=null)disposition=tr('In control from step ','第 ')+q.first+tr('',' 步接手')
  if(q.discard)disposition=tr('Discarded','已丢弃')+' · '+q.discard
  put(header,'span','v'+q.version+'   /   '+tr('Request ','请求 ')+q.seq+'   /   '+disposition)
  if(q.kind==='observe'){
    const a=q.review
    const reading=q.grip_check?tr('Which carton is between the fingers?','夹爪此刻夹着哪盒？'):tr('Which carton does the instruction request?','现在应该拿哪盒？')
    const group=put(box,'div','','rq-review')
    put(group,'h3',reading)
    put(group,'p',tr('This worker sees a fresh image, both crops and the current task. Its answer is checked against ','复核副本收到新画面、两张特写和当前任务。系统把它的答案与')+(q.grip_check?tr('the simulator’s contact record at exposure.','取图那一步的仿真接触记录比对。'):tr('the active target.','正在执行的目标比对。'))+tr(' It cannot write or replace motion commands.','复核副本没有机械臂控制权。'))
    if(a){
      const choice=noun(a.choice.target), expected=noun(a.expected?.target)
      const match=a.conflict?tr('Conflict','不一致'):!a.choice.target?tr('Inconclusive','未能确认'):tr('Match','相符')
      put(group,'p',tr('Model reply ','模型返回 ')+q.selected+'  ('+choice+')   ·   '+(q.grip_check?tr('Contacts ','接触记录 '):tr('Target ','目标 '))+expected+'   ·   '+match+'   ·   '+tr('Checked at step ','核对于第 ')+a.step+tr('',' 步'),'rq-choice')
    }else if(q.discard){
      put(group,'p',tr('This reply arrived too late to be used.','这条结果已失效，未参与核对。'),'rq-choice')
    }
  }
  const top=put(box,'section','','rq-pair')
  const photos=pair(top,tr('Images from simulation','仿真图像'),tr(
    'MuJoCo renders the scene. The program projects the two simulated carton centres, takes 64 × 96 crops and doubles their size. Candidates are numbered left to right. The image labels carry no product names.',
    '全景来自 MuJoCo。程序用仿真中的物体中心投影出 64 × 96 的裁剪框，再放大两倍。候选从左到右编号，图像标签只写编号。'))
  const grids=put(photos,'div','','rq-pictures')
  const captions=[tr('Scene','全景'),tr('Candidate 1','候选 1'),tr('Candidate 2','候选 2')]
  for(let i=0;i<3;i++){
    const f=put(grids,'figure')
    const layer=put(f,'div')
    const pic=put(layer,'img')
    pic.src=src[i]
    pic.alt=captions[i]
    pic.width=i?128:640
    pic.height=i?192:480
    pic.dataset.rgb=q.pixels[i]
    if(!i)for(const [j,[x,y,x1,y1]] of q.boxes.entries()){
      const m=put(layer,'span',1+j,'roi')
      m.style.left=x/6.4+'%'
      m.style.top=y/4.8+'%'
      m.style.width=(x1-x)/6.4+'%'
      m.style.height=(y1-y)/4.8+'%'
    }
    put(f,'figcaption',captions[i]+' · '+(i?'128×192':'640×480'))
  }
  const cropLabel=put(photos,'label','','rq-check')
  const check=put(cropLabel,'input')
  check.type='checkbox'
  check.onchange=()=>grids.classList.toggle('outlined',check.checked)
  put(cropLabel,'span',tr('Show crop boxes on the preview only','在预览上叠加裁剪框，模型看到的是无框原图'))
  const raw=details(photos,tr('RGB hashes, crop pixels and model grids','原始 RGB 校验值、裁剪坐标与图像网格'))
  for(const [i,h] of q.pixels.entries()){
    put(raw,'p',captions[i]+(i?'  ['+q.boxes[i-1].join(', ')+']':'')+'   ·   THW ['+q.grids[i].join(', ')+']')
    put(raw,'code',h)
  }
  const ask=pair(top,tr('Vision prompt','视觉提示词'),q.grip_check?tr(
    'Simulation contacts triggered a visual review of the grasp. This worker returns a number. Its reply does not control the arm.',
    '双指接触与抓取状态触发了手中物品复核。这个副本只返回编号，没有机械臂控制权。'):tr(
    'The instruction is inserted into a fixed choice template. The last task comes from session history. For commands, finger contacts determine whether the gripper holds a carton. No XYZ is in this prompt.',
    '程序把指令拼进选择题，上一条任务来自会话历史。动作请求里的持物状态由仿真接触判断。这段提示词没有给 XYZ。'))
  const legend=put(ask,'div','','rq-key')
  for(const [key,text] of [['user',tr('Instruction','用户指令')],['past',tr('History','会话历史')],['sim',tr('Simulation','仿真状态')],['base',tr('Template','程序模板')]]){
    if(key==='past'&&(!q.previous||!q.vision.includes(q.previous)))continue
    if(key==='sim'&&q.grip_check)continue
    put(legend,'span',text,'source-'+key)
  }
  const prompt=literal(ask,'','visionPrompt')
  // Only highlight text proven to occur at the expected location.
  const fields=[]
  if(q.previous){
    for(const marker of ['上次任务：','原计划是']){
      const pos=q.vision.indexOf(marker+q.previous)
      if(pos>=0)fields.push([pos+marker.length,q.previous,'past'])
    }
  }
  const hold=q.held?'手中夹着候选'+q.held:'手中没有物品'
  const when=q.vision.indexOf(hold)
  if(!q.grip_check&&when>=0)fields.push([when,hold,'sim'])
  for(const marker of ['用户最新指令：“','用户任务：“','最新指令：“']){
    const pos=q.vision.indexOf(marker+q.instruction)
    if(pos>=0){fields.push([pos+marker.length,q.instruction,'user']);break}
  }
  let n=0
  for(const [pos,field,key] of fields.sort((a,b)=>a[0]-b[0])){
    if(pos<n)continue
    prompt.append(document.createTextNode(q.vision.slice(n,pos)))
    put(prompt,'span',field,'source-'+key)
    n=pos+field.length
  }
  prompt.append(document.createTextNode(q.vision.slice(n)))
  put(ask,'p',tr('Selected ','选中 ')+q.selected+'   ·   '+q.choices[q.selected],'rq-choice')
  const ranking=details(ask,tr('Inspect choice scores','查看备选动作与分数'))
  put(ranking,'p',q.visual_tokens+' '+tr('input tokens','个输入词元')+'   ·   '+tr('Unrestricted top ','原始首选 ')+JSON.stringify(q.raw)+'   ·   '+tr('Allowed top ','受限首选 ')+q.allowed)
  put(ranking,'p',tr('Logit gap ','分数差 ')+q.margin+'   ·   '+tr('Minimum ','阈值 ')+q.threshold)
  const table=put(ranking,'table')
  for(const [number,desc] of Object.entries(q.choices)){
    const row=put(table,'tr')
    put(row,'th',number)
    put(row,'td',desc)
    put(row,'td',q.scores[number])
  }
  if(q.motion==null){
    put(box,'p',tr('This request has no motion prompt or program.','此请求没有第二段动作提示词或动作程序。'))
  }else{
    const user=q.motion.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0]
    const goal=user.lastIndexOf('Goal: ')
    const sentence=user.slice(goal+6)
    const lower=put(box,'section','','rq-pair')
    const inputs=pair(lower,tr('Motion prompt · variable part','动作提示词 · 本次输入'),tr(
      'Gripper position and unheld carton XY come from this snapshot. Home XY and basket XY come from the reset scene. Units are millimetres.',
      '夹爪位置与未抓取盒子的 XY 来自取图时的仿真状态。物体原位和篮子的 XY 来自初始场景。单位为毫米。'))
    if(sentence==='Put carton '+q.selected+' in the basket.'){
      put(inputs,'p',tr('The visual model returned ','看图后，模型选了 ')+q.selected+tr('. Code substitutes that number for the blank in the fixed sentence below. The same model receives the sentence and coordinates together.','。代码把编号替换到下面的空格里，将生成的英文句子与位置一起交给同一个模型。'))
      const fill=put(inputs,'div','','rq-fill')
      put(fill,'code','Put carton ___ in the basket.')
      put(fill,'code','→ '+sentence,'filled')
    }else{
      put(inputs,'p',tr('The code selects the return, delivery or swap template using the gripper state and the model’s selection. The result is the Goal line below.','代码根据手中是否有物品和模型选中的编号，选择送达、放回或交换的句式。下方 Goal 是生成的英文目标。'))
    }
    const lines=literal(inputs,'','motionUser')
    put(lines,'span',user.slice(0,goal),'source-sim')
    put(lines,'span',user.slice(goal),'source-goal')
    const key=put(inputs,'div','','rq-key')
    put(key,'span',tr('Simulator ground truth','仿真真值提供的位置和接触状态'),'source-sim')
    put(key,'span',tr('Goal from model choice','由模型选项生成的目标'),'source-goal')
    const reply=pair(lower,tr('Generated lines','模型生成的动作'),tr(
      'G sets an absolute XYZ waypoint in mm. C closes the fingers, O opens them, E ends the program. A generated line can be rejected or replaced before execution.',
      'G 移到绝对坐标 XYZ，C 闭爪，O 开爪，E 结束。这里列出所有生成行，实际执行以控制步记录为准。'))
    literal(reply,q.text,'programText')
    put(reply,'p',q.ids.length+' tokens   ·   '+q.stop)
    const ids=details(reply,tr('Output token IDs','输出词元编号'))
    put(ids,'code',JSON.stringify(q.ids))
    const all=put(box,'section')
    pair(all,tr('Complete motion prompt','完整动作提示词'),tr(
      'The fixed system prompt supplies the grammar, calibrated heights and four examples from a different workspace. The user block is constructed by the program.',
      '系统提示给出语法、固定标定高度和另一组坐标的四个示例。下方 user 段是程序根据第一次选择与仿真读数生成的。'))
    literal(all,q.motion,'motionPrompt')
    put(all,'p',q.prompt_tokens+' '+tr('input tokens','个输入词元'))
  }
  parent.replaceChildren(box)
}
