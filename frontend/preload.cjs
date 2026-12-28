'use strict'
const {contextBridge,ipcRenderer}=require('electron')
contextBridge.exposeInMainWorld('livecu',Object.freeze({
  send:(op,value)=>ipcRenderer.send('livecu:send',op,value),
  resize:height=>ipcRenderer.send('livecu:resize',height),
  subscribe:(render,show)=>{
    ipcRenderer.on('livecu:state',(_,packet)=>render(packet))
    ipcRenderer.on('livecu:show',()=>show())
    ipcRenderer.send('livecu:send','hello')
  }
}))
