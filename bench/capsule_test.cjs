// Isolated Windows QA driver. Only bench/capsule.py starts this process.
// All synthetic input is directed at the test window's webContents.
const {app}=require('electron')
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const [out,root,kind]=process.argv.slice(2)
if(!process.env.Q4_TEST_DESKTOP?.startsWith('Q4LiveTest_')||!out||!root||path.resolve(root)!==path.dirname(__dirname)||path.dirname(path.resolve(out))!==path.join(root,'results'))throw Error('private QA only')
app.setPath('userData',path.join(out,'user'))
const log=(...v)=>fs.appendFileSync(path.join(out,'run.log'),v.join(' ')+'\n')
const {start}=require(path.join(root,'frontend/main.cjs'))
const sleep=t=>new Promise(r=>setTimeout(r,t))
let win,wc,latest={},original,events=[],approved=[],jsErrors=[]
const run=code=>wc.executeJavaScript(code,true)
const quote=s=>JSON.stringify(s)
const visible=sel=>'Boolean(document.querySelector('+quote(sel)+')?.getClientRects().length)'
const record=async label=>{
 await sleep(220)
 const img=await wc.capturePage()
 const size=img.getSize()
 if(size.width<100||size.height<35)throw Error('Blank image')
 fs.writeFileSync(path.join(out,label+'.png'),img.toPNG())
 log('capture',label,size.width,size.height,latest.phase,latest.committed,latest.status||'')
}
async function until(exp,seconds=12){
 const end=Date.now()+seconds*1000
 while(Date.now()<end){
  if(latest.failure)throw Error(String(latest.failure))
  if(typeof exp==='string'?(await run(exp)):exp())return
  await sleep(75)
 }
 throw Error('timeout '+String(exp)+' state '+latest.phase+' '+latest.status)
}
async function click(sel){
 await until(visible(sel))
 await run('document.querySelector('+quote(sel)+').scrollIntoView({block:"nearest",inline:"nearest"})')
 await sleep(95)
 const p=await run('(()=>{const el=document.querySelector('+quote(sel)+');const b=el.getBoundingClientRect(),x=b.x+b.width/2,y=b.y+b.height/2;return [x,y,el.disabled,el.contains(document.elementFromPoint(x,y)),b.width,innerWidth]})()')
 if(sel.startsWith('#options'))log('choice',latest.choices.length,sel,p.join(','))
 if(!p[3])throw Error('button not clickable '+sel+' '+p.join(','))
 if(p[2])throw Error('disabled '+sel)
 const pos={x:Math.round(p[0]),y:Math.round(p[1])}
 win.focus();wc.focus()
 wc.sendInputEvent({type:'mouseMove',...pos})
 wc.sendInputEvent({type:'mouseDown',...pos,button:'left',clickCount:1})
 await sleep(42)
 wc.sendInputEvent({type:'mouseUp',...pos,button:'left',clickCount:1})
 await sleep(110)
}
async function key(code,modifiers=[]){
 win.focus();wc.focus()
 wc.sendInputEvent({type:'keyDown',keyCode:code,modifiers})
 wc.sendInputEvent({type:'keyUp',keyCode:code,modifiers})
 await sleep(110)
}
async function setup(){
 win=await start()
 assert(win)
 wc=win.webContents
 original=wc.send.bind(wc)
 wc.send=(topic,...vals)=>{
  if(topic==='livecu:state'){
   latest=vals[0]
   const row=[latest.phase,latest.connected,latest.mic,latest.committed,latest.review?.xy,latest.detail,latest.turns]
   if(JSON.stringify(row)!==JSON.stringify(events.at(-1))){events.push(row);log('state',JSON.stringify(row))}
   if(latest.mic)throw Error('Unexpected microphone session')
  }
  return original(topic,...vals)
 }
 wc.on('console-message',(e,...args)=>{
  const x=String(e.message||args[1]||'').slice(0,260)
  if(!/Electron Security Warning/.test(x)){log('renderer',x);if(e.level==='error')jsErrors.push(x)}
 })
 wc.on('did-fail-load',(_,n,t)=>log('load error',n,t))
 await until("document.readyState==='complete'&&!!window.livecu&&!!document.querySelector('.skydive-capsule-root')",22)
 await until(()=>latest.phase,25)
 await until(visible('#practice'),10)
 assert.equal(latest.connected,false)
 assert.equal(latest.mic,false)
 assert.equal(latest.choices.length,0)
 assert.equal(latest.streamId,0)
 log('Ready, sandbox',await run('typeof require'),latest.mode,latest.samples?Object.keys(latest.samples).length:'none')
 await record('idle')
}
async function quick(){
 await click('#theme');await record('theme')
 await click('#theme')
 await click('.skydive-capsule-root [aria-label="收起面板"]')
 await until('document.querySelector("#sheet").hidden')
 await record('pill')
 await click('.skydive-capsule-root [aria-label="展开完整面板"]')
 await click('#choose')
 await until(visible('#windows'))
 await record('windows')
 await click('#back')
 await until(visible('#practice'))
 if(latest.tray){
  await click('.skydive-capsule-root [aria-label="隐藏到托盘"]')
  await until(()=>!win.isVisible())
  app.emit('second-instance',{},[],root)
  await until(()=>win.isVisible())
  await until(visible('#practice'))
  log('tray restored')
 }
}
async function sample(id){
 return run("window.livecu.send('sample',"+quote(id)+")")
}
const allowSelector='.skydive-capsule-allow'
async function review(){
 await until(()=>latest.review&&latest.phase==='review',13)
 await until(visible(allowSelector)+'&&!document.querySelector(".skydive-capsule-allow").disabled',5)
 assert(await run('document.querySelector(".zoom img").naturalWidth>0'))
 return latest.review.id
}
async function flow(){
 await click('#practice')
 await until(()=>latest.loading||latest.connected,15)
 await record('loading')
 await until(()=>latest.connected&&latest.practice,185)
 await until('document.querySelector("#frame").naturalWidth>0')
 assert.equal(latest.automatic,false)
 await record('practice')
 await click('[data-sample="find"]')
 const first=await review();await record('review')
 assert.equal(latest.turns,0)
 await run("window.livecu.send('approve','invalid')")
 await sleep(160)
 assert.equal(latest.turns,0)
 await click(allowSelector)
 await until(()=>latest.committed===1)
 await record('first')
 await until(()=>!latest.playing)
 await click('[data-sample="repeat"]')
 const second=await review()
 assert.notEqual(second,first)
 await run("window.livecu.send('approve',"+quote(first)+")");await sleep(135)
 assert.equal(latest.turns,1)
 await key('Enter',['control'])
 await until(()=>latest.committed===2)
 await until(()=>!latest.playing)
 await record('repeat')
 await click('[data-sample="count"]')
 const third=await review()
 await key('Escape')
 await until(()=>!latest.review&&!latest.playing)
 await run("window.livecu.send('approve',"+quote(third)+")")
 await sleep(450)
 assert.equal(latest.turns,2)
 log('escape revoked review, blocked old IDs')
 await sample('stop')
 await until(()=>latest.playing)
 await until(()=>!latest.playing&&latest.phase==='done',12)
 assert.equal(latest.turns,2)
 await record('stopped')
 await until(visible('#command'))
 await run("(()=>{const t=document.getElementById('message');t.value='点击计数';t.dispatchEvent(new Event('input',{bubbles:true}));})()")
 await click('#send')
 await review()
 await record('typed')
 await click('.skydive-capsule-deny')
 await until(()=>!latest.review)
 assert.equal(latest.committed,2)
 await click('#clear')
 await until(()=>latest.committed===0)
 await click('#disconnect')
 await until(()=>!latest.connected&&!latest.attached)
 await record('disconnected')
}
async function external(){
 await click('#choose')
 await until(()=>latest.choices?.some(x=>x.title==='Replace'),8)
 const n=latest.choices.findIndex(x=>x.title==='Replace')
 await click('#options button:nth-child('+(n+1)+')')
 await until(()=>latest.loading||latest.connected,8)
 await until(()=>latest.connected,185)
 assert(!latest.automatic&&!latest.practice)
 await record('external')
 await sample('retract')
 await until(()=>latest.playing)
 await until(()=>!latest.playing&&latest.phase==='done',12)
 assert.equal(latest.turns,0)
 assert(!latest.review)
 await record('external-stop')
 await click('.skydive-capsule-root [aria-label="收起面板"]')
 await until('document.querySelector("#sheet").hidden')
 await sample('all')
 await review()
 await record('external-capsule-review')
 assert.equal(latest.turns,0)
 assert(!latest.automatic)
 await click('.skydive-capsule-deny')
 await until(()=>!latest.review&&!latest.playing)
 assert.equal(latest.turns,0)
 await click('.skydive-capsule-root [aria-label="展开完整面板"]')
 await run("(()=>{const t=document.getElementById('message');t.value='Click the Replace All button';t.dispatchEvent(new Event('input',{bubbles:true}));})()")
 await click('#send')
 await review()
 await record('external-text')
 assert.equal(latest.turns,0)
 await click(allowSelector)
 await until(()=>latest.turns===1)
 await sleep(400)
 await record('external-committed')
 assert.equal(latest.committed,1)
 assert.equal(latest.automatic,false)
 await click('#disconnect')
 await until(()=>!latest.connected)
}
async function controls(){
 await click('#choose')
 await until(()=>latest.choices?.some(x=>x.title==='Replace'),8)
 await record('pick')
 assert(await run('[...document.querySelectorAll("#options button")].every(b=>b.offsetHeight<=54&&b.getBoundingClientRect().right<=innerWidth)'))
 const n=latest.choices.findIndex(x=>x.title==='Replace')
 await click('#options button:nth-child('+(n+1)+')')
 await until(()=>latest.loading||latest.connected,8)
 await until(()=>latest.connected,185)
 assert(!latest.automatic&&!latest.practice)
 async function locate(){
  await until(visible('#message'))
  await run("(()=>{const t=document.getElementById('message');t.value='Click the Replace All button';t.dispatchEvent(new Event('input',{bubbles:true}));})()")
  await click('#send')
  return review()
 }
 const first=await locate()
 await until(()=>latest.review?.seconds===4,12)
 await record('countdown')
 await until(()=>!latest.review&&latest.status.includes('过期'),8)
 await run("window.livecu.send('approve',"+quote(first)+")");await sleep(280)
 assert.equal(latest.turns,0)
 await record('expired')
 const second=await locate()
 assert.notEqual(first,second)
 fs.writeFileSync(path.join(out,'request-move'),'1')
 await until(()=>fs.existsSync(path.join(out,'moved')),8)
 await until(()=>!latest.review&&latest.phase==='error'&&/变化|发生移动|无法读取/.test(latest.status),6)
 await run("window.livecu.send('approve',"+quote(second)+")");await sleep(270)
 await record('blocked')
 assert.equal(latest.turns,0)
 if(!latest.connected){
  assert(!latest.attached)
  await click('#choose')
  await until(()=>latest.choices?.some(x=>x.title==='Replace'),8)
  const idx=latest.choices.findIndex(x=>x.title==='Replace')
  await click('#options button:nth-child('+(idx+1)+')')
  await until(()=>latest.connected,15)
  log('verified reconnect after movement during capture')
 }
 const third=await locate()
 assert(latest.tray)
 await click('.skydive-capsule-root [aria-label="隐藏到托盘"]')
 await until(()=>!win.isVisible())
 await sleep(450)
 app.emit('second-instance',{},[],root)
 await until(()=>win.isVisible()&&!latest.connected&&!latest.attached&&!latest.review)
 await run("window.livecu.send('approve',"+quote(third)+")");await sleep(310)
 assert.equal(latest.turns,0)
 assert(!latest.mic&&!latest.streamId)
 await record('restored')
 log('PASS expiry, window move, hide, stale confirm')
}
async function go(){
 try{
  await setup()
  if(kind==='quick')await quick()
  else if(kind==='flow')await flow()
  else if(kind==='external')await external()
  else if(kind==='controls')await controls()
  else throw Error('unrecognized QA mode')
  assert.deepEqual(jsErrors,[])
  fs.writeFileSync(path.join(out,'ok.json'),JSON.stringify({events,jsErrors,appVersion:process.versions.electron,hotkey:Boolean(latest.shortcut)},null,2))
  log('PASS',kind)
 }catch(e){
  log('FAIL',String(e.stack||e).slice(0,800))
  if(wc&&!wc.isDestroyed()){try{await record('error')}catch{}}
 }finally{
  if(win&&!win.isDestroyed())win.close()
  else app.quit()
 }
}
go().catch(e=>{log(String(e).slice(0,140));app.exit(1)})
setTimeout(()=>{log('desktop QA timeout');app.quit()},295000).unref()
