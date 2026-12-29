"""Local Mandarin microphone safety filter. Classifies intent, never supplies coordinates.

Allow a short label or a request with a control verb. Open vocabulary is available
after an imperative. Discussion of actions and ambiguous withdrawals stay inert.
"""
import re


def compact(text):
    return re.sub(r"[\s。？！、：；!,.，?…:;“”‘’「」【】()（）]+", "", text.casefold())


# A standalone 取消 can mean the Cancel control. In live conversation it is
# safer to require an explicit request such as “请点取消按钮”.
_HALT = re.compile(
    r"停一?下|停[停住手吧啊了]|[先请快给我]停|停止|暂停一下|等一?下|等一?会|等等|等一等|先等|"
    r"不要|不用|不想|不需要|(?<!能)不能|(?<!可)不可以|不(?:再|许|行(?!吗)|做|动|弄|操作|按|点|选|碰|翻了)|"
    r"先不|还没|别(?:再|去|帮|给|替|让|忙|急|点|动|按|碰|做|弄|管|选|操作|执行|继续|试|开|关|了|别)|先别|"
    r"算[了啦]|不对|搞错了|搞反了|说错了|说反了|口误|作废|不算|当我没说|改主意|"
    r"没必要|没(?:有)?(?:让|叫|要|说完|讲完)|不妥|禁用|误删|别碰|收手|住手|打住|慢着|先缓缓|取消(?:操作|指令|动作|执行|上一个|刚才|掉|取消)|"
    r"撤(?:回|销)(?:刚才|上次|操作|指令|这次)|作罢|stop|nevermind|pause|don['’]?t|cancelthat"
)
_STOP_WORDS = frozenset('停 等 先等 等下 停止 暂停 不 取消 撤回 算了 算啦 别 慢 住手 wait cancel'.split())
# Do not treat "停止" inside a command as permission. The user can type
# an explicit label or use a different phrasing if this conservative gate fires.
_REVISE = re.compile(r'不对|口误|说错了|改主意|说反了|搞错了|搞反了|作废|算了|不算|取消掉|当我没说')
_RESTART = re.compile(r'(?:改成|改为|换成|改点|改按|改选|(?:还是|重新|我要|现在要|麻烦|请|应该|帮我)(?:点|按|选)(?:一下|中)?|我要的是|应该是|^了?(?:点|按|选))(.+)')
_QUESTION = re.compile(
    r"什么|哪[里个儿边一]|在哪|怎么|为啥|为什么|多少|几个|[几哪]点|是[否不]|有没有|能看|看得|"
    r"看见|知道|用处|能做|干嘛|有什么功能|区别|介绍|解释|意思|颜色是|描述|告诉我|聊聊|"
    r"what|where|howmany|howdo|when|which"
)
_REPORTED = re.compile(
    # In reported speech, the speaker is the recipient of a request. The
    # subject can be a person, an on-screen prompt or a misheard noun.
    r"(?:让|叫|催|要求|通知|提醒|提示|建议|请|劝|指示|教|指导|要|命令)(?:我们?|咱们?).{0,10}"
    r"(?:点|按|选|击|操作|打开|关掉|关闭|执行|发送|提交|确认|把)|"
    r"(?:别人|人家|对方|有人|同事|朋友|老师|[他她它]们?)(?:都|才|刚刚?|以前|也|会)?(?:说|讲|要求|让|叫|建议|提到|问)|"
    r"念(?:一下|出|一遍|给我)|读(?:出来|一遍|给我)|复述|转述|引用|原话|造句|跟我说|听(?:见|到).{0,3}(?:说|按|点)|"
    r"明天|后天|下星期|下周|下次|回头再|一会再|待会儿?再|以后再|稍后再|晚点再|有空再|等.+(?:后|了|时)再|下回|说完再"
)
_NARRATION = re.compile(
    r"刚才|刚刚|已经|昨天|之前|曾经|上次|有一次|看起来|听说|好像|感觉|觉得|同事|"
    r"好奇|想知道|想问|我看到|我发现|说过|提到|如果|假如|要是|等于|然后|以后|被我|比别的|会变成|才敢|比其他|"
    r"点了|按了|按过|点过|点错|按错|按不了|点不了|点下去[会就]|按下去[会就]|"
    r"之后|的时候|好用|结果|经常|试过|没按|没点|图标.{0,3}像|[你我]在[点按]|"
    r"比如|举个例子|举例|说的是|说一遍|写的是|教我|说说|练习|演示一下怎么|读一下|朗读|"
    r"不喜欢|没让|并没|(?<!能)不能|不该|天气|谢谢你刚|[么吗嘛]$"
)
_VERB = re.compile(
    r"点击|单击|左击|选中|按下|按一按|点一点|点开|按一下|点一下|帮我点|帮我按|帮忙点|帮忙按|"
    r"操作一下|请选择|帮我操作|执行|触发|帮我选|帮忙选|(?:请你|麻烦你?|劳驾|替我)(?:选|按(?!钮)|点)|切换到|"
    r"^(?:请|麻烦|接着|先|再|就|去|把|快|快点|现在|帮我|帮忙|帮我去|给我|替我|我要|我想让你|我想请你|我想|我需要你|请你|麻烦你|你|一下|那个|能否|可不可以|能不能|能|可以|劳驾|帮个忙|现在就|马上|直接|赶紧|好|啊|嗯|来|能帮我|可否|请帮我|帮忙给我|我想请你|可以请你)*+(?:点|按(?!钮)|选|操作|找|打开|换成|改成|改按|改选)|"
    r"^(?:please)?(?:click|press|select|tap)"
)
# Don't take a politeness prefix for the name of a control. A pause
# between the request verb and its object is common in spontaneous speech.
_BARE_ACTION = re.compile(
    r"(?:可不可以|能不能|能否|可否|可以|能|麻烦|请|劳驾|拜托|帮个忙|帮忙|帮我|给我|替我|我想让|"
    r"我希望|我想|我需要|我要|我|您|你|现在|先|再|就|快点|快|直接|马上|去|来|嗯|啊|好)*+"
    r"(?:点|按|选|点击|单击|左击|按下|点开|选中|选择|操作|打开|切换到|触发|执行|找一下|点一点|按一按)"
    r"(?:一下子?|一遍|一次|下)?(?:这个|那个|这一个|那一个|这里的|那里的)?(?:按钮|按键|键|选项|图标)?|"
    r"(?:please)?(?:click|press|tap|select)(?:on)?(?:the|a|this|that)?(?:button|option|icon)?"
)
_OPEN_MODIFIER = re.compile(
    r"(?:窗口|弹窗|提示框|菜单|工具栏|页面|列表|面板|对话框|文档|标签页|选项卡|文件夹)(?:里|上|中|内|右侧|左侧)?的$|"
    r"(?:里面的|旁边的|写着|写有|标有|名字是|名称为|名叫|叫做)$"
)
_LABELS = frozenset((
    "查找 查找下一个 查找上一个 查找全部 上一个 下一个 计数 全部替换 替换全部 替换 重置 关闭 搜索 "
    "确定 确认 打开 新建 保存 另存为 全部保存 退出 返回 后退 前进 下一页 上一页 开始 停止 "
    "允许 拒绝 同意 不同意 是 否 是的 好的 忽略 接受 应用 继续 运行 收藏 删除 更新 还原 放弃 "
    "播放 静音 放大 缩小 复制 粘贴 剪切 全选 撤销 清除 清空 发送 提交 设置 帮助 菜单 文件 编辑 "
    "视图 工具 选项 确定按钮 红色 蓝色 绿色 黄色 左边 右边 中间 上面 下面 左上角 右上角 左下角 右下角 "
    "全部 关于 历史 主页 属性 图片 视频 音频 画布 画笔 形状 橡皮 裁剪 大小 布局 循环 旋转 普通 格式 窗口 选择 "
    "透明度 颜色 高度 宽度 文字 字体 字体颜色 背景颜色 刷新 缩放 查看 打印 添加 解压 跳过 重试 插入 "
    "筛选 排序 加粗 斜体 下划线 对齐 居中 左对齐 右对齐 地址栏 输入框 搜索框 工具栏 查找框 替换框 "
    "区分大小写 全字匹配 正则表达式 循环查找 最小化 最大化 全屏 退出全屏 更多选项 默认 重新加载 重新打开 "
    "文档 新建文档 新建窗口 新建文件夹 新建标签页 文件夹 打开文件 表格 表单 书签 历史记录 "
    "一 二 三 四 五 六 七 八 九 十 零 1 2 3 4 5 6 7 8 9 0 "
    "yes no ok find findnext count open close replace replaceall save reset next back"
).split())
_REPEAT = re.compile(
    r'^(?:请|麻烦|帮我|请你|你|再|重新|还是|就|刚才|上次|之前|和刚才|同样的|继续|给我)*'
    r'(?:点一下|再点|点|按|按一下|来|重复|选|点击|重复一下)?'
    r'(?:上一次|一次|一遍|一下|同一个|刚才的?|上次的?|之前的?|刚刚的?|原来那|同样的)?'
    r'(?:那个|上次那个|刚才那个|相同的|一样的|这个|一下|一遍|一次)(?:按钮|动作|操作|吧|好吗|谢谢)?$'
)


def is_repeat(text):
    m = compact(text)
    return m in ('再来', '再按一次', '再点一次', '再点一下', '同一个', '还是那个', '再来一遍',
                 '重复一遍', '重复上一步', '重复上一个操作', '再做一次', '再执行一次',
                 '再按一下', '再来一次', '再按一遍', '再点一遍', 'again') or (
        bool(_REPEAT.fullmatch(m)) and any(w in m for w in ('刚才', '刚刚', '上次', '再', '重复', '还是', '同一个', '之前'))
    )


def halted(text):
    m = compact(text)
    return m in _STOP_WORDS or bool(_HALT.search(m)) or m.endswith(('快停', '先停', '别了', '别执行'))


def corrected(text):
    """Only an explicit *new* request following a self-correction may survive.
    A hard stop anywhere or a second veto in the new request always wins.
    """
    m = compact(text)
    markers = list(_REVISE.finditer(m))
    if not markers or re.search(r'停|别|不要|不许|不用|住手|打住|慢着|等下|等会|stop|pause|cancel', m):
        return False
    tail = m[markers[-1].end():]
    change = _RESTART.search(tail)
    if not change or halted(tail) or _QUESTION.search(tail) or _NARRATION.search(tail):
        return False
    label = re.sub(r'^(一下|中)|(?:谢谢|吧|那个|按钮|才对)$', '', change[1])
    return bool(label and label not in ('了', '吧', '下', '一下', '这个', '那个', '一次', '好', '操作', '吗'))


def classify_live(text):
    m = compact(text)
    if not m:
        return 'uncertain'
    if _REPORTED.search(m):
        return 'stop' if halted(m) else 'other'
    m = re.sub(r'^(?:咱们|咱俩|我们|呃|嗯|唔|那个|呃那个|呃我想)++(?=先|再|点|选|按|请|麻烦|帮|把)', '', m)
    if halted(m):
        return 'target' if corrected(m) else 'stop'
    if is_repeat(m) or m in _LABELS:
        return 'target'
    # A referential question may be followed by an explicit request.
    # Keep questions without that request inert.
    if (not _NARRATION.search(m) and
            re.fullmatch(r'(?:你?看到.{1,16}了吗|.{1,16}(?:按钮|那个键)在哪儿?)(?:请|帮我|麻烦你)?(?:点|按)(?:一下|下|它|一下它)', m)):
        return 'target'
    if _QUESTION.search(m) and not re.search(r"^(?:可不可以|能不能|是否可以)(?:帮我|麻烦|请)?(?:点击?|按|选|打开)", m):
        return 'other'
    polite = re.match(r'^(?:能不能|能否|是否可以|可否|可不可以|麻烦|你能|能帮|可以|帮我|请|劳驾|能请教|能请|你可以)', m)
    m = re.sub(r'(?:好不好|好吗|行吗|可以吗|可以么|谢谢你?|好吧|拜托了?|好嘛|吧|呀|一下子)$', '', m)
    if polite:
        m = re.sub(r'[吗么嘛]$', '', m)
    if re.fullmatch(r'(?:请|帮我)?把(?:光标|鼠标)移到[^然后]{1,24}(?:上|上面)然后(?:点它|点击|点一下)', m):
        return 'target'
    if _NARRATION.search(m):
        return 'other'
    # “打开方式” and “选择范围” may be label names, not imperative verbs.
    # Quoting a label only counts when the request itself is explicit.
    if '写着' in m and not re.search(
            r'点击|单击|点开|点一下|按一下|选中|按下|(?:打开|点|选|按)(?:那个|这个|上面)?$',
            m.split('写着',1)[0]):
        return 'other'
    if _BARE_ACTION.fullmatch(m) or (_OPEN_MODIFIER.search(m) and _VERB.search(m)):
        return 'incomplete'
    # A trailing object is required unless the request names a label first.
    if m in ('按', '点', '选', '点击', '按下', '选择', '操作', '点一下', '按一下', '帮我点一下', '帮我按一下'):
        return 'incomplete'
    if m in _LABELS:
        return 'target'
    if re.fullmatch(r'(?:请|帮我|给我|麻烦|能不能|把|你|可不可以|可以|先|现在)*+把?.+(?:窗口|页面|弹窗|提示框|对话框|面板|菜单|标签页|页面)(?:关掉|关上|关闭|打开|收起)', m):
        return 'target'
    # "把 … 按一下" and named controls followed by a verb.
    if (re.search(r'(?:把.+|.+(?:按钮|那个键|选项|图标|这项|那个|那个按钮))(?:给我|帮我)?(?:按|点|选|点击|单击)(?:一下|一遍|一次|下|中)?$', m)
            or re.fullmatch(r'.{1,16}(?:快点|帮我|请你)(?:按|点|选)(?:一下|下)?', m)):
        return 'target'
    verb = _VERB.search(m)
    if verb:
        obj = re.sub(r'^(?:那个|这个|一下|这里的|那一个|一遍|一次|下|一下子|一按|一点|按钮|下去|键)+', '', m[verb.end():])
        if obj in ('', '吗', '么', '了', '它', '他', '她', '的', '啊', '个', '一个', '你', '操作'):
            return 'incomplete'
        return 'target'
    if re.fullmatch(r'(?:请|麻烦|能不能|可以|帮我|帮忙|现在|你|给我|把|我想|想要|让你|帮我去)++', m):
        return 'incomplete'
    return 'other'


_ACOUSTIC_STOP = (
    '别动', '别点', '别按', '不许', '不用', '不要', '别选', '住手',
    '停下', '停止', '停一下', '暂停', '等会', '等下', '等一下', '等等',
    '算了', '先别', '先停', '慢着', '撤回', '打住',
)


def veto_readings(lattice, *, revision=False, whole=False):
    """Look for a plausible *negative* clause among local CTC alternatives.

    The cost is the sum of logit gaps along a short span. At most two
    substitutions can contribute. Never construct or return a new request.
    """
    choices=[]
    for label,alts in lattice:
        best=compact(label)
        if len(best)!=1:
            choices.extend({s:0.} for s in best)
            continue
        bucket={best:0.}
        for word,cost in alts:
            letter=compact(word)
            if len(letter)==1 and 0<=cost<=2.4:
                bucket[letter]=min(cost,bucket.get(letter,10.))
        choices.append(bucket)
    for j,symbols in enumerate(choices):
        for phrase in _ACOUSTIC_STOP:
            if whole and (j or len(phrase)!=len(choices)):continue
            if phrase[0] not in symbols or j+len(phrase)>len(choices):continue
            costs=[choices[j+k].get(ch,100.) for k,ch in enumerate(phrase)]
            # A literal 算了 followed by an explicit revised request was
            # already parsed by corrected(). Never waive a divergent path.
            if revision and phrase=='算了' and not any(costs):
                continue
            if sum(costs)<=3.2 and sum(c>0 for c in costs)<=2:
                yield phrase


def possible_veto(lattice, *, revision=False):
    return next(veto_readings(lattice,revision=revision),None) is not None


def acoustic_intent(text, lattice):
    """Return the decision and a visible ambiguity hint, never a new prompt."""
    m=compact(text)
    decision=classify_live(m)
    hint=''
    # A highly competitive verb may be a homophone. Only use this evidence
    # after an explicit request, not with standalone nouns such as 单机版.
    if decision=='other' and re.search(r'(?:请你?|帮我|麻烦你?|替我|给我)单机(?!版|游戏|模式|软件).+',m):
        for i,(symbol,alts) in enumerate(lattice):
            if symbol!='机' or not i or lattice[i-1][0]!='单':
                continue
            if not any(word=='击' and 0<=cost<=1.2 for word,cost in alts):
                continue
            candidate=compact(''.join(s if j!=i else '击' for j,(s,_) in enumerate(lattice)))
            if candidate==m.replace('单机','单击',1) and classify_live(candidate)=='target':
                decision,hint='target','单击'
                break
    if decision=='target' and possible_veto(lattice,revision=corrected(m)):
        return 'uncertain',''
    return decision,hint
