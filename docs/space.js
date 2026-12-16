// Controller-space replay. The SVG always uses recorded world positions.
'use strict'
function showSpace(parent,episode,row,zh,ended){
  const tr=(en,cn)=>zh?cn:en
  const [step,,version,eef,goal,action,line,phase,fingers]=row
  const q=episode.requests.find(k=>k.kind==='command'&&k.version===version)
  const root=document.createDocumentFragment()
  const add=(host,tag,value='',style='')=>{
    const el=document.createElement(tag)
    if(value!=='')el.textContent=String(value)
    if(style)el.className=style
    host.append(el)
    return el
  }
  const mm=p=>p.map(x=>Math.round(1000*x))
  const program=ended?'E':line
  const op=program[0]
  const space=add(root,'div','','space-pair')
  const chart=add(space,'div')
  const heading=add(chart,'div','','space-title')
  add(heading,'h2',tr('Gripper and target','夹爪与目标点'))
  add(heading,'span','v'+version+'   ·   GPU '+q.worker)
  const xy=document.createElementNS('http://www.w3.org/2000/svg','svg')
  chart.append(xy)
  function svg(tag,attrs,text){
    const n=document.createElementNS(xy.namespaceURI,tag)
    for(const [key,value] of Object.entries(attrs))n.setAttribute(key,value)
    if(text!==undefined)n.textContent=text
    xy.append(n)
  }
  xy.setAttribute('viewBox','0 0 570 424')
  xy.setAttribute('role','img')
  xy.setAttribute('aria-label',tr('Overhead XY and vertical Z, in mm','俯视 XY 与侧面 Z，单位为毫米'))
  const green='#00695e',orange='#b0491f',light='#dbe4e4',slate='#506877'
  const x=u=>223+u*.535, y=u=>205-u*.535,z=u=>369-u*.958
  const txt=(x,y,t,c=slate,anchor='middle',size=14)=>svg('text',{x,y,fill:c,'text-anchor':anchor,'font-size':size},t)
  const segment=(x1,y1,x2,y2,stroke=light,width=1,dash='')=>svg('line',{x1,y1,x2,y2,stroke,'stroke-width':width,'stroke-dasharray':dash})
  svg('rect',{x:0,y:0,width:570,height:424,fill:'#f5f8f8'})
  for(let j=-300;j<=300;j+=100){
    segment(x(j),y(-300),x(j),y(300),j===0?'#b0c1c3':light)
    segment(x(-300),y(j),x(300),y(j),j===0?'#b0c1c3':light)
    if(j%200!==0||j===0){
      txt(x(j),390,j)
      txt(48,y(j)+5,j,slate,'end')
    }
  }
  txt(224,24,'Y  /  mm')
  txt(222,414,'X  /  mm')
  txt(489,24,'Z  /  mm')
  segment(489,z(0),489,z(350),'#bdcbcc',2)
  for(let i=0;i<=300;i+=100){
    segment(479,z(i),500,z(i),'#bdcbcc',2)
    txt(515,z(i)+5,i,slate,'start')
  }
  const [cx,cy,cz]=mm(eef)
  const [tx,ty,tz]=mm(goal)
  const path=episode.steps.slice(0,step-12).map(item=>{
    const e=mm(item[3]);return x(e[0])+','+y(e[1])
  }).join(' ')
  svg('polyline',{points:path,fill:'none',stroke:'#2b8b82','stroke-width':2.7,'stroke-linecap':'round','stroke-linejoin':'round'})
  if(op==='G'){
    segment(x(cx),y(cy),x(tx),y(ty),orange,1.8,'5 4')
    svg('circle',{cx:x(tx),cy:y(ty),r:10,fill:'none',stroke:orange,'stroke-width':2.5})
    segment(469,z(tz),509,z(tz),orange,3)
  }
  svg('circle',{cx:x(cx),cy:y(cy),r:6.5,fill:green,stroke:'#fff','stroke-width':2})
  svg('circle',{cx:489,cy:z(cz),r:6.5,fill:green,stroke:'#fff','stroke-width':2})
  const markers=add(chart,'div','','positions')
  add(markers,'span',tr('Gripper   ','夹爪   ')+mm(eef).join('   '),'actual')
  add(markers,'span',op==='G'?tr('Target   ','目标   ')+mm(goal).join('   '):tr('No new target','没有新坐标'),'desired')
  const code=add(space,'div')
  const title=add(code,'div','','space-title')
  add(title,'h2',tr('Action space','动作空间'))
  add(title,'code',program,'current-command')
  const commands=add(code,'dl')
  for(const [id,label,help] of [
    ['G','G X Y Z',tr('Move to absolute world coordinates in mm','移动到世界坐标系中的绝对位置，单位为毫米')],
    ['C','C',tr('Close the fingers','闭合夹爪')],
    ['O','O',tr('Open the fingers','打开夹爪')],
    ['E','E',tr('End the program after retreat','退离后结束程序')]
  ]){
    const pair=add(commands,'div','',id===op?'current-line':'')
    add(pair,'dt',label);add(pair,'dd',help)
  }
  add(code,'h3',tr('How the coordinates were chosen','坐标从哪里来'))
  if(op==='G'){
    add(code,'p',tr('Simulator XY   ','仿真提供 XY   ')+tx+'  '+ty+tr('    ·    Prompt Z   ','    ·    提示词提供 Z   ')+tz,'current-command')
  }
  add(code,'p',tr('The task-specific interface copies X and Y from the measured object, return point or basket. The system prompt fixes Z in millimetres.','这套动作接口要求模型从物体、原位或篮子的仿真读数复制 X 和 Y。系统提示给出了以下 Z 高度，单位为毫米。'))
  const cal=add(code,'div','','heights')
  for(const [height,en,cn] of [[237,'Approach','接近'],[100,'Grasp','抓取'],[286,'Carry','搬运'],[115,'Basket','放入篮子'],[98,'Table','放回桌面'],[300,'Retreat','抬离']]){
    const mark=add(cal,'span','',op==='G'&&height===tz?'lit':'')
    add(mark,'strong',height)
    add(mark,'span',tr(en,cn))
  }
  const drive=add(root,'div','','drive')
  const top=add(drive,'div','','space-title')
  add(top,'h2',tr('Control sent to MuJoCo','送入仿真的控制量'))
  add(top,'span',ended?tr('Last physical step','最后一个控制步'):'20 Hz  ·  env.step')
  add(drive,'p',tr('The controller converts the waypoint into a normalized 7-vector. The first three entries are translation commands, the next three are rotation commands. +1 closes the gripper and −1 opens it.','控制器逐步把路点转成归一化的七维向量。前三项为平移，接着三项为旋转，最后一项为夹爪开合。+1 闭爪，−1 开爪。'))
  const numbers=add(drive,'div','','controls7')
  for(const [i,k] of ['ΔX','ΔY','ΔZ','Rx','Ry','Rz',tr('Grip','夹爪')].entries()){
    const col=add(numbers,'div')
    add(col,'span',k)
    add(col,'code',action[i].toFixed(4)).title=String(action[i])
    const bar=add(col,'div')
    const fill=add(bar,'i')
    fill.style.left=50+Math.min(0,action[i])*50+'%'
    fill.style.width=Math.abs(action[i])*50+'%'
    fill.style.background=action[i]>=0?green:orange
  }
  const details=add(drive,'details')
  add(details,'summary',tr('Exact step values','展开完整精度'))
  add(details,'pre',JSON.stringify({step,version,phase,waypoint_m:goal,gripper_m:eef,gripper_qpos:fingers,active_line:line,env_step:action},null,2))
  details.open=parent.querySelector('details')?.open||false
  parent.replaceChildren(root)
}
