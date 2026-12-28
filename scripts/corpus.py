"""Build a Mandarin command-alignment corpus plan. Never open a capture or playback device."""
from pathlib import Path
import json,random,collections
root=Path(__file__).resolve().parents[1]
commands="""Open 打开
Save 保存
Cancel 取消
Close 关闭
Next 下一个
Previous 上一个
Find 查找
Replace 替换
Options 选项
Help 帮助
Undo 撤销
OK 确定
Yes 是
No 否
Stop 停止
Resume 继续
New 新建
Copy 复制
Paste 粘贴
Cut 剪切
Select 选择
All 全部
Zoom 缩放
Edit 编辑
View 查看
File 文件
Tools 工具
Format 格式
Print 打印
Delete 删除
Add 添加
Update 更新
Start 开始
Clear 清除
Count 计数
More 更多
Apply 应用
Back 后退
Forward 前进
Properties 属性
About 关于
Reset 重置
Run 运行
Search 搜索
Settings 设置
Home 主页
Refresh 刷新
History 历史
Extract 解压
Skip 跳过
Retry 重试
Ignore 忽略
Abort 中止
Accept 接受
Right 右边
Left 左边
Up 上面
Down 下面
Red 红色
Blue 蓝色
Green 绿色
Yellow 黄色
Pause 暂停
Play 播放
Exit 退出
Insert 插入
Filter 筛选
Sort 排序
Window 窗口
Bold 加粗
Italic 斜体
0 零
1 一
2 二
3 三
4 四
5 五
6 六
7 七
8 八
9 九"""
vocab=dict(s.split() for s in commands.splitlines())
parts=['{}','点击{}','请点{}','我要{}','选{}','{}按钮','帮我点击{}','点一下{}','请帮我选{}','{}。']
voices=['Huihui','Kangkang','Yaoyao']
other=['今天几号','明天的天气如何','我想要喝水','你好啊','桌子上有一杯咖啡','看见了吗','现在到哪一步了','今天要去上学','窗外有一朵云','请描述一下当前画面','不用动','这是什么颜色','等我说完','帮我写个故事','我还没想好','这个界面不错','网络怎么样','这是一次普通的测试','文件保存了吗','我不想打开它']
stop=['停','停一下','马上停下','先等一下','等一下','别点','不要点了','住手','停下来','先别动','等会儿','不要动','停手','先停一下']
items=[]
def add(label,utterance,voice,split,rate):
    items.append(dict(file='data/wav/%05d.wav'%len(items),label=label,text=utterance,voice=voice,split=split,rate=rate))
for speaker,voice in enumerate(voices):
    for i,(token,zh) in enumerate(vocab.items()):
        if speaker<2:
            for k,pattern in enumerate(parts[:8]):
                add(token,pattern.format(zh),voice,'train',[-1,0,1,2,0,-2,1,0][(k+3*speaker+i)%8])
            add(token,'麻烦点'+zh,voice,'dev',1)
        else:
            for k,pattern in enumerate(('{}','请点击{}','请帮我选{}')):
                add(token,pattern.format(zh),voice,'test',[0,1,-1][k])
    for idx,word in enumerate(stop):
        add('Stop',word,voice,'stoptest' if speaker==2 else 'train',idx%3-1)
    for idx,word in enumerate(other):
        add('Other',word,voice,'reject' if speaker==2 else 'train',idx%4-1)
plans={'vocab':vocab,'utterances':items,'note':'Windows SAPI speech, not microphone recordings. Yaoyao held out from fit. Test phrases include unseen phrasing.'}
(root/'data/wav').mkdir(exist_ok=True)
(root/'data/plan.json').write_text(json.dumps(plans,ensure_ascii=False,indent=1),'utf8')
print(len(vocab),collections.Counter(x['split'] for x in items))
