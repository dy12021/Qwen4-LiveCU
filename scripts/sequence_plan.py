"""Canonical CU phrases for direct, ordered embedding regression, not waveform-to-text transcription.
Groups containing a novel pair or a novel voice are marked before synthesis.
"""
from pathlib import Path
import json,random,collections,re
root=Path(__file__).resolve().parents[1]
base=json.loads((root/'data/plan.json').read_text('utf8'))
terms={v:k for k,v in base['vocab'].items()}
terms.update(dict(s.split(' ',1) for s in """下一步 Next
查找下一个 Find Next
查找上一个 Find Previous
替换全部 Replace All
全部替换 Replace All
查找全部 Find All
在当前文档中查找全部 Find All in Current Document
在所有打开的文档中查找 Find All in All Opened Documents
在文件中查找 Find in Files
标记 Mark
全选 Select All
另存为 Save As
全部保存 Save All
关闭窗口 Close
关掉 Close
关掉它 Close
关掉这个窗口 Close
不要保存 Don't Save
不保存 Don't Save
放弃更改 Discard
重新打开 Reopen
重新加载 Reload
刷新页面 Refresh
搜索框 search box
地址栏 address bar
输入框 input field
查找框 Find what
替换框 Replace with
大小写 Match case
区分大小写 Match case
全字匹配 Match whole word only
循环查找 Wrap around
循环 Wrap around
普通 Normal
正则表达式 Regular expression
透明度 Transparency
确认 OK
好的 OK
好 OK
好吧 OK
是的 Yes
不是 No
不同意 Decline
同意 Agree
允许 Allow
拒绝 Deny
稍后 Later
跳过 Skip
结束 End
放弃 Abort
试一次 Retry
重试 Retry
再试一次 Retry
返回 Back
前进 Forward
上一步 Previous
上一个 Previous
下一页 Next page
上一页 Previous page
向下 Down
向上 Up
向左 Left
向右 Right
最小化 Minimize
最大化 Maximize
还原 Restore
设置 Settings
菜单 Menu
开始菜单 Start
打开文件 Open File
新建窗口 New Window
新建标签页 New Tab
新建文档 New
文档 Document
工具栏 Toolbar
新建文件夹 New Folder
文件夹 Folder
图片 Image
视频 Video
音频 Audio
表格 Table
表单 Form
字体 Font
颜色 Color
大小 Size
宽度 Width
高度 Height
放大 Zoom In
缩小 Zoom Out
旋转 Rotate
裁剪 Crop
画笔 Brush
橡皮 Eraser
形状 Shapes
画布 Canvas
对齐 Align
居中 Center
下划线 Underline
字体颜色 Font Color
背景颜色 Background Color
左对齐 Align Left
右对齐 Align Right
边框 Border
更多选项 More Options
布局 Layout
退出全屏 Exit Full Screen
全屏 Full Screen
下载 Download
收藏 Favorites
历史记录 History
主页 Home
书签 Bookmarks
打开方式 Open With
文件名 File name
确定按钮 OK
取消按钮 Cancel
默认 Default
继续播放 Play
播放 Play
静音 Mute
音量 Volume
暂停播放 Pause
重来 Restart
再点一次 same button as last time
再点一下 same button as last time
刚才那个 same button as last time
还是那个 same button as last time
换另一个 the other button
上次那个 same button as last time
同一个 same button as last time
第一个 first button
第二个 second button
第三个 third button
第四个 fourth button
第五个 fifth button
第六个 sixth button
最左边 leftmost button
正中间 middle button
中间 middle button
最右边 rightmost button
右上角 upper right corner
左上角 upper left corner
右下角 lower right corner
左下角 lower left corner
左侧 Left
右侧 Right
上方 Up
下方 Down
选中 Select
十 10""".splitlines()))
# Keep only one label for idioms that should suppress a pending action.
halts=['停','打住','停下','停止','停一下','等一下','等一等','先别点','先别动','等等','先停一下','别动','等会儿','等一会','别点了','停止操作','等下','算了','住手','不要点了','先等等','现在不要点','不对','我改主意了','先不点了','马上停','请停下来','暂停一下','先别按','先等等看','先不动','先不要动','别点','算啦','停手','取消操作','先等一下','停止点击','我没说完','别按了']
other=base['utterances'][-20:]
negatives=[r['text'] for r in other]+['你好','今天天气很好','什么也不用做','我在说话','你能听到吗','哎呀','请描述一下你的屏幕','这是什么','你叫什么名字','我在想明天的事情','这个可以吗','好看吗','这台电脑挺好用','有人吗','这句话是什么意思','他已经出去了','我没有叫你','早上好','下午好','今天是星期几','你应该等我说完再行动','嗯','啊','听得清吗','这里有几个按钮','这里有我想要的内容吗','你觉得应该选哪个','接下来需要做什么','你能不能看看这个','这上面都有什么','这东西怎么用','一二三四五','几点钟了','怎么操作','这个屏幕有点小','这段话有点儿长','让我考虑一下','我记住了','在不在','谢谢你']
patterns=['{}','点{}','点击{}','选择{}','请点{}','按下{}','帮我点{}','麻烦点一下{}','点一下{}','请帮我选择{}','我要{}','按{}','找一下{}','我想点{}','点一下{}吧','帮我选{}','给我按一下{}','{}按钮','{}那个','点击一下{}','选{}','请点击{}','帮我点击{}','点那个{}','我要点{}']
qual={'左边':'left','右边':'right','中间':'middle','上面':'top','下面':'bottom','左侧':'left','右侧':'right','最上面':'topmost','最下面':'bottommost','左上角':'upper left','右上角':'upper right','左下角':'lower left','右下角':'lower right','红色':'red','绿色':'green','蓝色':'blue','黄色':'yellow','最左边':'leftmost','最右边':'rightmost'}
ordered=['first','second','third','fourth','fifth','sixth']
ordinal=list('一二三四五六')
excluded=set(halts)
normal=[k for k,v in terms.items() if len(v.split())<=4 and k not in qual and k not in excluded and 'last time' not in v and 'button' not in v and len(k)>1 and k not in ['不要保存','不保存','同意','不同意','不是','是的']]
items=[];seen=set();identical={}
rng=random.Random(6302)
def add(zh,target,spk,split,group,rate=None):
    k=(zh,spk)
    if k in seen:return
    if zh in identical and identical[zh]!=target:raise ValueError((zh,target,identical[zh]))
    identical[zh]=target;seen.add(k)
    items.append(dict(voice=spk,text=zh,target=target,split=split,group=group,rate=rate if rate is not None else rng.choice([-2,-1,0,0,1,1,2]),file='data/seq/%05d.wav'%len(items)))
voices=['Huihui','Kangkang','Yaoyao']
for v in voices:
    held=v=='Yaoyao'
    sp='test' if held else 'train'
    for zh,en in terms.items():
        if (zh in excluded):continue
        for t in (['你帮我点一下{}','{}'] if held else ['{}','点击{}']+rng.sample(patterns[1:],12)):
            add(t.format(zh),en,v,sp,'basic')
        if not held:add('麻烦按一下'+zh,en,v,'dev','basic')
    for group,examples,target in [('halt',halts,'Stop'),('other',negatives,'Other')]:
        for zh in examples:
            add(zh,target,v,sp,group)
            if not held:add('现在'+zh,target,v,sp,group)
    for i,(s,q) in enumerate(qual.items()):
        for j,k in enumerate(normal):
            import hashlib
            heldpair=int(hashlib.sha256((q+' '+terms[k]).encode()).hexdigest()[:8],16)%13==0
            if not held and heldpair:continue
            if held and not heldpair:continue
            add(rng.choice(['请选一下{}的{}','你点{}那个{}','帮我点一下{}的{}']) .format(s,k) if held else rng.choice(['点{}的{}','选择{}的{}','{}的{}','按{}那个{}','点一下{}的{}','点击{}的{}按钮','我要{}的{}']).format(s,k),q+' '+terms[k],v,sp,'pair')
    for s,q in [('左','left'),('右','right'),('上','top'),('下','bottom')]:
        for j,h in enumerate(ordinal):
            target=ordered[j]+' button from the '+q
            for prefix in (['你帮我选'] if held else ['点击','点','按','请帮我选择','点一下','']):
                for t in ['从{}往{}数第{}个','从{}边数第{}个','{}边第{}个按钮','从{}数第{}个']:
                    if t.count('{}')==3:phrase=t.format(s,dict(左='右',右='左',上='下',下='上')[s],h)
                    else:phrase=t.format(s,h)
                    add(prefix+phrase,target,v,sp,'order')
    for i in range(300 if held else 1650):
        old,k=rng.sample(normal,2)
        if terms[old]==terms[k]:continue
        fmt=rng.choice(['先别选{}，我要点{}','{}，算了，选{}吧'] if held else ['不要点{}，点{}','别按{}，按{}','{}，不对，{}','不要{}，我要{}','不是{}，是{}','不要点{}，请点{}','别点{}，选{}','点{}，不对，点{}','先不选{}，选{}','不选{}，选{}','别选{}，点{}'])
        add(fmt.format(old,k),terms[k],v,sp,'correction')
    for k in normal:
        fmt=rng.choice(['可别按{}啊','现在别去点{}'] if held else ['别选{}','不要点击{}','不要点{}','不要按{}','先不要点{}','不要动{}','别点{}','不能按{}','别按{}'])
        add(fmt.format(k),'Stop',v,sp,'negate')
    for j in range(48 if held else 250):
        k=rng.choice(normal)
        add(rng.choice(['这里有{}吗','这个{}怎么用','你看到{}了吗','{}在什么地方','{}是什么意思','能看见{}吗']).format(k),'Other',v,sp,'question')
# Explicit unseen, hard, non-command and correction set, not used for model selection.
for zh,target in [('请把鼠标点到那个替换全部上面','Replace All'),('别点保存，点取消','Cancel'),('先别点任何东西','Stop'),('这次选右边第二个','second button from the right'),('你先看看这个窗口里写了什么','Other'),('点查找下一个','Find Next'),('不要替换，点关闭','Close'),('请再点一下刚才那个','same button as last time'),('帮我数一数有多少个按钮','Other'),('右边那个蓝色的按钮','right blue button'),('点左边第二个','second button from the left'),('在文件中查找','Find in Files')]:
    add(zh,target,'Yaoyao','extra','challenge')
(root/'data/seq-plan.json').write_text(json.dumps(dict(utterances=items),ensure_ascii=False),'utf8')
print(len(terms),len(items),collections.Counter((r['split'],r['group']) for r in items))
