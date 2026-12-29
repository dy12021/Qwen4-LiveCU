import {mountCapsule} from './vendor/open-skydive/capsule.mjs'

const bridge=window.livecu
const $=id=>document.getElementById(id)
const send=(op,value=null)=>bridge.send(op,value)
const visible=(id,yes)=>{$(id).hidden=!yes}
const paths={
  desktop:'M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2M12 17v4m-4 0h8',
  moon:'M20 15a8.5 8.5 0 0 1-11-11A8.5 8.5 0 1 0 20 15z',
  sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4M17.6 17.6 19 19M19 5l-1.4 1.4M6.4 17.6 5 19M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  close:'M6 6l12 12M18 6 6 18',
  console:'M3 4h18v16H3zM3 9h18m-6 0v11M6 6.5h.4m2.5 0h.4',
  doc:'M6 3h8l4 4v14H6zM14 3v5h4m-9 4h6m-6 4h4',
  window:'M5 7h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2M3 12h18M6 3h12',
  lock:'M6 10h12a1 1 0 0 1 1 1v9H5v-9a1 1 0 0 1 1-1zM8 10V7a4 4 0 0 1 8 0v3m-4 4v2',
  audio:'M3 10v4m4-8v12M11 3v18m4-14v10m4-8v6M22 11v2',
  up:'M12 19V5m-6 6 6-6 6 6',
  back:'M14 5l-7 7 7 7',
  refresh:'M20 11a8 8 0 1 0-2 6M20 4v7h-7',
  collapse:'M9 4v5H4m16 0h-5V4M4 15h5v5m6 0v-5h5',
  play:'M7 4v16l13-8z'
}
function icon(which){
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
  for(const [key,value] of Object.entries({viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':'1.85','stroke-linejoin':'round','stroke-linecap':'round','aria-hidden':'true'}))svg.setAttribute(key,value)
  const p=document.createElementNS(svg.namespaceURI,'path')
  p.setAttribute('d',paths[which]);svg.append(p);return svg
}
document.querySelectorAll('[data-icon]').forEach(el=>el.append(icon(el.dataset.icon)))
const modeNames={smart:'智能中文 · 本地辅助',direct:'中文 · 原生语音',word:'中英 · 短口令',varied:'中文 · 自然说法',free:'中文 · 识别辅助'}
let inputsOpen=false,lastInputs='',editing=false
const phaseTitles={idle:'Qwen4 LiveCU',listening:'正在接收语音',planning:'正在定位',running:'正在核对',review:'待确认',done:'处理结果',error:'已暂停'}
const statusText={idle:'未连接',listening:'正在接收指令',planning:'模型推理中',running:'检查当前窗口'}
let state=null,expanded=true,choosing=false,lastList=-1,reviewId=null,reviewLoaded=false,reviewSent=false,armed=null,lastSamples='',lastModes='',lastCap='',lastMeasure=0,offline=false
let disconnectingForList=false
let theme=matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light'
function measure(){
  const height=Math.ceil($('widget').getBoundingClientRect().height)
  if(height!==lastMeasure){lastMeasure=height;bridge.resize(height)}
}
new ResizeObserver(measure).observe($('widget'))
function stop(){
  if(!state?.failure){send('stop');requestAnimationFrame(measure)}
}
function expand(open){
  expanded=open;choosing=false;disconnectingForList=false
  send('expanded',open)
  if(!open){$('options').replaceChildren();lastList=-1;$('frame').removeAttribute('src')}
  paint()
}
function approve(id){
  const valid=id&&id===reviewId&&id===state?.review?.id&&reviewLoaded&&!reviewSent&&!offline
  if(!valid)return
  reviewSent=true
  elements.allowBtn.disabled=true
  send('approve',id)
}
const capsule=mountCapsule($('mount'),{
  onMicToggle:on=>{if(state?.connected)send('microphone',on);else expand(true)},
  onExpandPanel:()=>{if(state?.review)send('console');else expand(!expanded)},
  onStop:stop,
  onHideToTray:()=>{send('hide');choosing=false},
  onApprove:({id})=>{if(armed===id)approve(id);armed=null},
  onDeny:({id})=>{if(id===reviewId)send('deny',id)},
},{mode:'capsule',size:'large',theme,language:'zh',reducedMotion:matchMedia('(prefers-reduced-motion:reduce)').matches})
const {elements}=capsule
const correctReview=document.createElement('button')
correctReview.id='correctReview'
correctReview.className='link'
correctReview.type='button'
correctReview.textContent='校对原话'
correctReview.title='取消本次点击，停止收音，把听到的原话放入输入框'
correctReview.hidden=true
elements.allowBtn.parentElement.prepend(correctReview)
const expandIcon=elements.expandBtn.firstElementChild.cloneNode(true)
const label=elements.shell.querySelector('.skydive-capsule-state-label')
const sub=elements.shell.querySelector('.skydive-capsule-sub-label')
const tag=elements.bubble.querySelector('.skydive-capsule-bubble-tag')
const zoom=document.createElement('div')
zoom.className='zoom';zoom.hidden=true
elements.approvalBox.before(zoom)
const locator=document.createElement('div')
locator.className='locator';locator.hidden=true
zoom.before(locator)
elements.allowBtn.addEventListener('pointerdown',ev=>{armed=ev.button===0?reviewId:null})
elements.allowBtn.addEventListener('keydown',ev=>{if(!ev.repeat&&['Enter',' '].includes(ev.key))armed=reviewId})
// Accessibility activations have no pointerdown, so bind the keyboard activation to its focused review.
elements.allowBtn.addEventListener('click',ev=>{if(ev.detail===0&&!armed&&elements.allowBtn===document.activeElement)armed=reviewId},true)
function showReview(r){
  if((r?.id??null)===reviewId)return
  reviewId=r?.id??null;reviewLoaded=false;reviewSent=false;armed=null
  locator.hidden=!r?.overview;locator.replaceChildren()
  elements.allowBtn.disabled=true
  zoom.hidden=!r;zoom.replaceChildren()
  if(!r)return
  const img=new Image(),point=document.createElement('i')
  const ready=()=>{
    if(reviewId!==r.id||!zoom.contains(img)||!img.naturalWidth)return
    if(r.overview&&!locator.querySelector('img')?.naturalWidth)return
    reviewLoaded=true;elements.allowBtn.disabled=reviewSent;measure()
  }
  if(r.overview){
    const overview=new Image(),dot=document.createElement('i')
    overview.alt='当前落点在整个桌面中的位置'
    dot.style.left=(100*r.position[0])+'%';dot.style.top=(100*r.position[1])+'%'
    overview.onload=ready
    overview.onerror=()=>{if(r.id===reviewId)send('deny',r.id)}
    locator.append(overview,dot);overview.src=r.overview
  }
  img.alt='模型收到的局部画面，蓝圈标记待确认的点击位置'
  point.style.left=(100*r.px)+'%';point.style.top=(100*r.py)+'%'
  img.onload=ready
  img.onerror=()=>{if(r.id===reviewId)send('deny',r.id)}
  img.src=r.image
  zoom.append(img,point)
}
function renderCap(s){
  const r=s.review
  const phase=s.failure?'error':s.phase
  const suffix=s.loading?(s.openingDesktop?'准备整个桌面':s.detail||'准备中'):s.connected?s.source:(s.loaded?'模型已就绪 · 已断开':'本地运行 · 未连接')
  const compactReply=!expanded||phase==='error'
  const props={capsuleState:phase,stepText:['planning','running'].includes(phase)?'':suffix,language:'zh',theme,
    micOn:Boolean(s.mic),micDisabled:!s.connected||Boolean(s.playing),micLabel:s.mic?'关闭麦克风并停止':s.connected?'开启麦克风':'先连接桌面或窗口',
    canStop:Boolean(s.connected||s.loading||s.playing||s.mic||r),reviewId:r?.id,
    reviewReason:r?(r.monitor?'确认后将移动鼠标并点击。Ctrl + Enter 确认，Esc 取消。':'核对蓝圈内的按钮。按 Ctrl + Enter 确认，Esc 取消。'):'',
    approveLabel:'确认点击',denyLabel:'取消',replyText:r?((r.target||'目标')+'  ·  ('+r.xy.join(', ')+')  ·  '+(r.monitor?'屏幕 '+r.monitor:s.source)):compactReply?(s.failure||s.detail||''):'',
    partialTranscript:!expanded&&phase==='listening'&&s.mic?(s.heard||s.inputHint||''):'',desktopActive:false}
  const key=JSON.stringify([props,r?.seconds,expanded,Boolean(s.tray)])
  if(lastCap!==key){
    lastCap=key
    capsule.update(props)
    showReview(r)
    elements.shell.classList.toggle('desktopLive',Boolean(s.desktop))
    label.textContent=s.loading?'准备模型':phaseTitles[phase]||'Qwen4 LiveCU'
    label.title=label.textContent
    if((!sub.textContent||s.loading)&&phase!=='review'){
      sub.textContent=s.loading?'Qwen4-35B-A3B':s.detail||statusText[phase]||suffix;sub.hidden=false
    }
    if(tag)tag.textContent=phase==='review'?('点击前核对 · 剩余 '+r.seconds+' 秒'):phase==='error'?'已暂停':'LiveCU'
    const action=r?'在经典控制台查看全图':expanded?'收起面板':'展开完整面板'
    elements.expandBtn.title=action;elements.expandBtn.setAttribute('aria-label',action)
    elements.expandBtn.setAttribute('aria-expanded',String(expanded))
    elements.expandBtn.replaceChildren(r?icon('console'):expanded?icon('collapse'):expandIcon.cloneNode(true))
    elements.trayBtn.hidden=!s.tray
    elements.trayBtn.title='隐藏到托盘并停止采集'
    elements.micBtn.setAttribute('aria-label',props.micLabel)
    if(r)elements.allowBtn.disabled=!reviewLoaded||reviewSent||!r.seconds
  }
  correctReview.hidden=!(r&&canEditVoice(s))
  correctReview.disabled=reviewSent||!r?.seconds||!reviewLoaded
}
function renderList(s){
  if(lastList===s.choicesVersion)return
  lastList=s.choicesVersion
  const box=$('options')
  box.replaceChildren()
  for(const item of s.choices||[]){
    const b=document.createElement('button'),title=document.createElement('span')
    title.textContent=item.title;b.title=item.title
    b.append(icon('window'),title);b.onclick=()=>{
      choosing=false;box.replaceChildren();send('connect',item.id);paint()
    }
    box.append(b)
  }
  if(!box.children.length){
    const note=document.createElement('p')
    note.textContent='没有可选窗口。请先打开或还原窗口。'
    box.append(note)
  }
}
function renderCommands(s){
  const controls=$('samples')
  const key=JSON.stringify(s.samples)
  if(key!==lastSamples){
    lastSamples=key;controls.replaceChildren()
    const entries=Object.entries(s.samples||{})
    for(const [id,text] of entries.slice(0,3)){
      const button=document.createElement('button')
      button.dataset.sample=id;button.append(icon('play'),document.createTextNode(text))
      button.title='送入合成语音样例「'+text+'」'
      button.onclick=()=>send('sample',id)
      controls.append(button)
    }
    if(entries.length>3){
      const menu=document.createElement('select')
      menu.setAttribute('aria-label','更多语音样例')
      menu.add(new Option('更多',''))
      for(const [id,text] of entries.slice(3))menu.add(new Option(text,id))
      menu.onchange=()=>{if(menu.value)send('sample',menu.value);menu.selectedIndex=0}
      controls.append(menu)
    }
    if(!entries.length){
      const note=document.createElement('p')
      note.textContent='运行 scripts/make_samples.py 即可添加口令样例。'
      controls.append(note)
    }
  }
  const modes=JSON.stringify(s.modes)
  if(modes!==lastModes){
    lastModes=modes;$('mode').replaceChildren()
    for(const id of s.modes||[])$('mode').add(new Option(modeNames[id]||id,id))
  }
  $('mode').value=s.mode
  $('mode').disabled=Boolean(s.playing||s.mic)
  $('mode').title=s.mode==='smart'?'本机语音识别辅助，可用自然说法。临时字幕会修正，点击需要确认。':modeNames[s.mode]||''
  const names=JSON.stringify(s.inputNames||[])
  if(names!==lastInputs){
    lastInputs=names
    const list=$('inputSource')
    list.replaceChildren(new Option('系统默认麦克风','0'))
    for(const [i,name] of (s.inputNames||[]).entries())list.add(new Option(name,String(i+1)))
  }
  $('inputSource').selectedIndex=s.inputIndex??0
  $('selectInput').disabled=Boolean(s.playing||s.mic)
  $('selectInput').textContent=inputsOpen&&!s.mic&&!s.playing?'收起设备':'选择设备'
  $('selectInput').setAttribute('aria-expanded',String(inputsOpen&&!s.mic&&!s.playing))
  visible('inputBox',inputsOpen&&!s.mic&&!s.playing)
  const heard=s.heard||''
  const caption=s.speechHint||heard
  const hint=s.mic&&s.inputHint?((caption?'  ·  ':'')+s.inputHint):''
  visible('voiceInfo',Boolean(s.mic||caption))
  visible('samples',!s.mic)
  $('liveVoice').textContent=(caption?((s.heardFinal?'听到  ':'暂听  ')+caption)+hint:hint||s.inputName||'正在听')
  $('liveVoice').title=[s.inputName,caption,s.inputHint].filter(Boolean).join('\n')
  visible('editVoice',canEditVoice(s))
  for(const b of controls.querySelectorAll('button,select'))b.disabled=s.playing||s.mic
  $('wav').disabled=Boolean(s.playing||s.mic)
  $('message').disabled=Boolean(s.playing||s.mic)
  $('send').disabled=$('message').disabled||!$('message').value.trim()
  if(editing&&!s.review&&expanded&&!s.mic&&!s.playing){
    editing=false
    $('message').focus()
    $('message').select()
  }
}
function paint(){
  const s=state||{phase:'idle',loading:false}
  const fail=Boolean(s.failure)
  const review=Boolean(s.review)
  if(!s.connected){inputsOpen=false;editing=false;$('liveVoice').textContent='';$('liveVoice').title=''}
  // Keep the original approval visible when the detailed panel is collapsed.
  renderCap(s)
  visible('sheet',expanded&&!review)
  visible('progress',(!state||s.loading)&&!fail)
  visible('fail',fail)
  visible('intro',Boolean(state)&&!s.connected&&!s.loading&&!choosing&&!fail)
  visible('windows',choosing&&!s.connected&&!s.loading&&!fail)
  visible('active',s.connected&&!choosing&&!s.loading&&!fail)
  $('runtime').textContent=!state?'启动中':s.loaded?'双卡就绪':s.loading?'加载中':fail?'未连接':'本地模型'
  document.querySelector('.stamp').classList.toggle('ready',Boolean(s.loaded))
  $('console').disabled=!state||fail
  $('detail').checked=Boolean(s.enlarge)
  $('detail').disabled=Boolean(!state||s.loading||s.connected||s.attached||fail)
  visible('magnification',Boolean(s.scaled))
  visible('cancelLoading',Boolean(s.loading&&s.openingDesktop))
  if(fail)$('failMessage').textContent=s.failure
  if(s.loading){
    $('loadingText').textContent=s.openingDesktop?'正在连接整个桌面':s.detail||'正在加载双卡模型'
    $('loadingNote').textContent=s.openingDesktop?'双卡就绪后开始采集所有屏幕。麦克风未开启。':'首次加载可能需要一些时间。麦克风未开启。'
  }
  if(choosing&&!s.connected)renderList(s)
  if(s.connected&&expanded){
    $('source').textContent=(s.source||'已连接窗口')+(s.desktop?' · 实时':'')
    $('source').title=s.source||''
    const symbol=s.desktop?'desktop':'window'
    if($('targetIcon').dataset.icon!==symbol){
      $('targetIcon').dataset.icon=symbol
      $('targetIcon').replaceChildren(icon(symbol))
    }
    visible('surfaceSize',Boolean(s.desktop&&s.surface))
    $('surfaceSize').textContent=s.desktop&&s.surface?s.surface[2]+' × '+s.surface[3]:''
    $('switchScope').textContent=s.desktop?'选单个窗口':'整个桌面'
    $('frame').alt=s.desktop?'全部屏幕实时预览':'所选窗口实时预览'
    $('message').placeholder=s.desktop?'说出或输入要点击的目标':'输入指令，或按麦克风说话'
    $('counts').textContent='已编码 '+s.encoded+' 帧   ·   联合 '+s.joint+'   ·   点击 '+s.committed
    $('counts').title=s.tokens||''
    $('safety').textContent=s.automatic?'练习自动点击':'逐次确认'
    $('safety').classList.toggle('auto',s.automatic)
    $('status').textContent=s.status||'等待下一条指令'
    if(s.mic&&s.phase==='listening'&&s.inputName){
      $('status').textContent=s.inputName
    }
    if(s.playing&&s.status==='正在按原速读取语音…')$('status').textContent='按原速向模型输入语音，扬声器静音'
    $('status').title=(s.history||[]).map(r=>r.join(' ')).join('\n')
    $('keys').textContent=s.shortcut?'Ctrl + Alt + F8 随时停止    ·    窗口内按 Esc 停止':'悬浮窗获得焦点后按 Esc 停止'
    renderCommands(s)
    visible('meter',s.mic||s.playing)
    $('meter').firstElementChild.style.transform='scaleX('+Math.max(.005,s.level||0)+')'
  }
  if(!s.connected||!expanded||review||!s.image)$('frame').removeAttribute('src')
  if(s.connected&&expanded&&!review&&s.image&&$('frame').getAttribute('src')!==s.image)$('frame').src=s.image
  const loaded=Boolean($('frame').getAttribute('src'))
  visible('frame',loaded);visible('waiting',!loaded)
  requestAnimationFrame(measure)
}
function setTheme(){
  document.documentElement.dataset.theme=theme
  $('theme').replaceChildren(icon(theme==='dark'?'sun':'moon'))
  capsule.setPreferences({theme})
  lastCap=''
}
$('theme').onclick=()=>{theme=theme==='dark'?'light':'dark';setTheme();paint()}
$('quit').onclick=()=>send('close')
$('console').onclick=()=>send('console')
$('desktop').onclick=()=>send('desktop')
$('cancelLoading').onclick=()=>send('disconnect')
$('switchScope').onclick=()=>{
  if(!state?.desktop){send('desktop');return}
  disconnectingForList=true
  send('disconnect');send('list')
}
$('practice').onclick=()=>send('practice')
$('detail').onchange=()=>send('detail',$('detail').checked)
$('choose').onclick=()=>{choosing=true;send('list');paint()}
$('refresh').onclick=()=>send('list')
$('back').onclick=()=>{choosing=false;$('options').replaceChildren();lastList=-1;send('expanded',false);send('expanded',true);paint()}
$('disconnect').onclick=()=>send('disconnect')
$('mode').onchange=()=>send('mode',$('mode').value)
$('selectInput').onclick=()=>{
  inputsOpen=!inputsOpen
  if(inputsOpen)send('inputs')
  paint()
}
$('inputSource').onchange=()=>send('input',$('inputSource').value)
$('reloadInputs').onclick=()=>send('inputs')
function canEditVoice(s){
  return Boolean(s?.connected&&s.heardFinal&&s.heard&&!s.playing&&!$('message').value.trim()&&['free','smart'].includes(s.mode))
}
function editVoice(){
  if(!canEditVoice(state))return
  if(state.review){
    if(reviewSent||!reviewLoaded||reviewId!==state.review.id)return
    armed=null
    reviewSent=true
    elements.allowBtn.disabled=true
  }
  $('message').value=state.heard
  editing=true
  // Editing always revokes the previous turn. Only the user can submit it.
  stop()
  if(!expanded)expand(true)
  else paint()
}
$('editVoice').onclick=editVoice
correctReview.onclick=editVoice
$('wav').onclick=()=>send('wav')
$('clear').onclick=()=>send('clear')
$('retry').onclick=()=>{state=null;paint();send('retry')}
$('message').oninput=()=>{if(state)renderCommands(state)}
$('command').onsubmit=e=>{
  e.preventDefault()
  const field=$('message')
  if(!field.disabled&&field.value.trim()){send('say',field.value.trim());field.value='';$('send').disabled=true}
}
window.addEventListener('keydown',e=>{
  if(e.isComposing||e.repeat)return
  if(e.key==='Escape'){
    e.preventDefault();e.stopImmediatePropagation()
    if(choosing){$('back').click();return}
    if(state?.connected||state?.loading||state?.mic)stop()
    else if(expanded)expand(false)
  }else if(e.key==='Enter'&&e.ctrlKey&&reviewId){
    e.preventDefault();e.stopImmediatePropagation();approve(reviewId)
  }
},true)
setTheme()
paint()
bridge.subscribe(packet=>{
  offline=Boolean(packet.failure)
  if(!packet.connected||!expanded)packet.image=null
  else if(!Object.hasOwn(packet,'image')&&state?.streamId===packet.streamId)packet.image=state.image
  if(packet.failure||packet.loading)disconnectingForList=false
  if(disconnectingForList&&!packet.connected){
    disconnectingForList=false
    choosing=true
  }
  if(packet.failure||packet.loading||packet.connected)choosing=false
  if(packet.failure)expanded=true
  if(!packet.connected)$('message').value=''
  state=packet;paint()
},()=>expand(true))
