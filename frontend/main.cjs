'use strict'
// Electron is a local view. The Python process owns the only model session and the only click permit.
const {app,BrowserWindow,Menu,Tray,nativeImage,globalShortcut,ipcMain,screen,session}=require('electron')
const {spawn}=require('node:child_process')
const {createInterface}=require('node:readline')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL,fileURLToPath}=require('node:url')
const root=path.dirname(__dirname)
const documentPath=path.join(__dirname,'index.html')
const mainURL=pathToFileURL(documentPath).href
const shortcut='Control+Alt+F8'
const ops=new Set(['sync','practice','list','mode','detail','connect','disconnect','microphone','say','sample','wav','stop','clear','approve','deny','console','expanded'])
const displayTitle='LiveCU · Open Skydive'
let win=null, tray=null, child=null, state=null, stopping=false, restarting=false, registered=false, minimized=false
let stream=null, reason='', dimensions={width:474,height:509}
app.setName('Qwen4 LiveCU')
app.disableHardwareAcceleration()
app.commandLine.appendSwitch('disable-background-networking')
app.commandLine.appendSwitch('disable-component-update')
app.commandLine.appendSwitch('disable-http-cache')

function trayArt(){
  const n=40, data=Buffer.alloc(n*n*4)
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const dx=x-19.5,dy=y-19.5
    if(dx*dx+dy*dy>380)continue
    const i=4*(y*n+x),b=[5,10,14,7,10].some((a,j)=>Math.abs(x-8-6*j)<=1.6&&Math.abs(dy)<a)
    data[i]=b?255:235;data[i+1]=b?255:92;data[i+2]=b?255:39;data[i+3]=255
  }
  return nativeImage.createFromBitmap(data,{width:n,height:n})
}
function trusted(e){
  return win&&!win.isDestroyed()&&e.sender===win.webContents&&e.senderFrame===win.webContents.mainFrame&&e.senderFrame.url===mainURL
}
function emit(packet){
  if(win&&!win.isDestroyed()&&!win.webContents.isDestroyed())win.webContents.send('livecu:state',{...packet,shortcut:registered,tray:Boolean(tray)})
}
function send(op,value=null){
  if(child&&child.stdin.writable)child.stdin.write(JSON.stringify({op,value})+'\n')
}
function syncShortcut(on){
  if(on===registered)return
  if(!on){globalShortcut.unregister(shortcut);registered=false;return}
  try{registered=globalShortcut.register(shortcut,()=>send('stop'))}catch{registered=false}
}
function reportError(text){
  reason=text
  state=stream=null
  syncShortcut(false)
  emit({failure:text})
}
function connect(){
  if(child||stopping)return
  reason=''
  const exe=path.join(root,'.venv','Scripts','python.exe')
  if(!fs.existsSync(exe)){reportError('找不到 Python 环境。请按安装说明准备 .venv。');return}
  const worker=spawn(exe,['-B','-u','-X','utf8',path.join(root,'capsule_host.py'),'--stdio',String(process.pid)],
    {cwd:root,stdio:['pipe','pipe','pipe'],windowsHide:true,shell:false})
  child=worker
  worker.stderr.resume()
  worker.stdin.on('error',()=>{})
  const rl=createInterface({input:worker.stdout,crlfDelay:Infinity})
  rl.on('line',line=>{
    if(worker!==child||stopping||line.length>2e6)return
    try{
      const packet=JSON.parse(line)
      if(!packet||typeof packet.phase!=='string')return
      if(Object.hasOwn(packet,'image'))stream=packet.image
      if(!packet.connected||minimized)stream=null
      if(minimized)return
      state=packet
      syncShortcut(Boolean(packet.connected))
      emit(packet)
    }catch{ /* stdout is reserved for complete state packets */ }
  })
  worker.on('error',()=>{if(worker===child&&!stopping)reportError('后端无法启动。请检查 Python 环境。')})
  worker.on('close',()=>{
    if(worker!==child)return
    child=null;rl.close()
    if(stopping){app.quit();return}
    if(restarting){restarting=false;connect();return}
    reportError('本地后端已退出。请检查依赖和模型，再重试。')
  })
}
function park(){
  if(!tray||stopping)return
  minimized=true;stream=state=null
  syncShortcut(false)
  send('park');send('expanded',false)
  win.hide()
}
function show(){
  if(!win||win.isDestroyed())return
  minimized=false
  if(win.isMinimized())win.restore()
  win.show();win.focus()
  win.webContents.send('livecu:show')
  send('sync')
}
function finish(){
  if(stopping)return
  stopping=true;syncShortcut(false)
  if(tray){tray.destroy();tray=null}
  if(child){
    send('quit');child.stdin.end()
    // Closing the pipe also makes the Python side revoke pending commands on parent exit.
    setTimeout(()=>{if(child)child.kill();app.quit()},12000).unref()
  }else app.quit()
}
function relayout(wanted,initial=false){
  if(!win||win.isDestroyed())return
  const b=win.getBounds()
  const {workArea:r}=initial?screen.getPrimaryDisplay():screen.getDisplayMatching(b)
  const width=Math.min(r.width,474)
  const height=Math.min(r.height,Math.max(76,Math.ceil(wanted)))
  const x=Math.max(r.x,Math.min(r.x+r.width-width,initial?r.x+r.width-width-16:b.x))
  const y=Math.max(r.y,Math.min(r.y+r.height-height,initial?r.y+22:b.y))
  dimensions={width,height}
  if(b.x!==x||b.y!==y||b.width!==width||b.height!==height)win.setBounds({x,y,width,height},false)
}
function registerUI(){
  ipcMain.on('livecu:send',(e,op,value)=>{
    if(!trusted(e)||typeof op!=='string'||stopping)return
    if(value!=null&&typeof value!=='boolean'&&(typeof value!=='string'||value.length>600))return
    if(op==='hello'){
      if(state)emit({...state,image:stream})
      else if(reason)emit({failure:reason})
      send('sync');return
    }
    if(op==='close'){finish();return}
    if(op==='hide'){park();return}
    if(op==='retry'){
      if(!child){connect();return}
      if(reason){restarting=true;send('quit')}
      return
    }
    if(minimized||!ops.has(op))return
    if((op==='approve'||op==='deny')&&(!value||state?.review?.id!==value||!win.isVisible()))return
    send(op,value)
  })
  ipcMain.on('livecu:resize',(e,h)=>{if(trusted(e)&&Number.isFinite(h))relayout(Math.max(76,Math.min(h,1600)))})
}
function build(){
  Menu.setApplicationMenu(null)
  const runtime=session.fromPartition('livecu-local')
  runtime.setPermissionCheckHandler(()=>false)
  runtime.setPermissionRequestHandler((_,__,cb)=>cb(false))
  runtime.on('will-download',e=>e.preventDefault())
  runtime.webRequest.onBeforeRequest((info,cb)=>{
    try{
      if(info.url.startsWith('data:image/'))return cb({})
      if(!info.url.startsWith('file:'))return cb({cancel:true})
      const rel=path.relative(__dirname,fileURLToPath(info.url))
      cb({cancel:rel.startsWith('..')||path.isAbsolute(rel)||!/\.(?:html|mjs|css|svg)$/.test(rel)})
    }catch{cb({cancel:true})}
  })
  win=new BrowserWindow({...dimensions,title:displayTitle,show:false,frame:false,transparent:true,
    backgroundColor:'#00000000',hasShadow:false,alwaysOnTop:true,resizable:false,maximizable:false,
    fullscreenable:false,skipTaskbar:false,thickFrame:false,autoHideMenuBar:true,icon:trayArt(),
    webPreferences:{session:runtime,preload:path.join(__dirname,'preload.cjs'),contextIsolation:true,
      nodeIntegration:false,sandbox:true,webSecurity:true,webviewTag:false,devTools:false,spellcheck:false}})
  relayout(dimensions.height,true)
  win.webContents.setWindowOpenHandler(()=>({action:'deny'}))
  win.webContents.on('will-navigate',e=>e.preventDefault())
  win.webContents.on('will-attach-webview',e=>e.preventDefault())
  win.webContents.on('render-process-gone',()=>{send('park');finish()})
  win.webContents.on('unresponsive',()=>send('stop'))
  win.on('close',e=>{if(!stopping){e.preventDefault();finish()}})
  win.on('minimize',()=>{send('park');syncShortcut(false)})
  win.once('ready-to-show',()=>win.show())
  try{
    tray=new Tray(trayArt())
    tray.setToolTip('Qwen4 LiveCU')
    tray.setContextMenu(Menu.buildFromTemplate([
      {label:'显示悬浮窗',click:show},{label:'立即停止',click:()=>send('stop')},
      {type:'separator'},{label:'退出并释放模型',click:finish}]))
    tray.on('click',show)
  }catch{tray=null}
  registerUI()
  win.loadFile(documentPath).catch(()=>finish())
  connect()
  return win
}

async function start(){
  if(!app.requestSingleInstanceLock()){app.quit();return}
  app.on('second-instance',show)
  app.on('before-quit',e=>{if(!stopping){e.preventDefault();finish()}})
  app.on('will-quit',()=>{syncShortcut(false);if(child)child.stdin.end()})
  await app.whenReady()
  return build()
}
module.exports={start}
