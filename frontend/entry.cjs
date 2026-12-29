'use strict'
const {app,dialog}=require('electron')
const path=require('node:path')
const fs=require('node:fs')
// A disposable QA desktop must never share the user's single-instance channel or profile.
const testId=process.env.Q4_TEST_DESKTOP
const directory=/^Q4LiveTest_[a-f0-9]{32}$/.test(testId||'')
  ?path.join(app.getPath('temp'),'Qwen4 LiveCU',testId)
  :path.join(app.getPath('appData'),'Qwen4 LiveCU','Capsule')
fs.mkdirSync(directory,{recursive:true})
app.setPath('userData',directory)
require('./main.cjs').start().catch(()=>{
  dialog.showErrorBox('Qwen4 LiveCU','悬浮窗启动失败。可通过 run.cmd 使用经典控制台。')
  app.quit()
})
