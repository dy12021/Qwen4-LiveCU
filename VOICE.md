# LiveCU 中文语音输入

**双击 [test-voice.cmd](test-voice.cmd) 先看一行字幕。** 单独试音不用启动双卡模型。下载仓库后，双击 [voice.html](voice.html) 可以离线对照原句、字幕、目标、预测位置和应用结果。网页只读随附的测试数据。

[安装和试音](#install)　·　[输入与断句](#method)　·　[结果和失败记录](#results)　·　[复测](#checks)

<a id="install"></a>

## 安装和试音

### 在 Windows 上只试收音

使用 64 位 Python 3.11，安装时保留 Tcl/Tk。在新解压的源码目录里用 PowerShell 运行下面几行。已有本项目的 `.venv` 时跳过第一行。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-mic.txt
& $py scripts\resources.py sense tokens vad
& $py scripts\make_samples.py
.\test-voice.cmd
```

首次准备会下载语音识别、词表和语音检测文件。[资源脚本](scripts/resources.py)固定了来源、版本和文件校验值。准备好后可离线试音。内置样例依赖系统简体中文合成语音，默认 Yaoyao。也可以给样例脚本加 `--speaker Huihui` 或 `--speaker Kangkang`。缺少中文语音包时可跳过生成样例，直接试麦克风。

1. 依次点「轻声指令」「停顿后续说」「中途喊停」。样例按原速送入，不从扬声器播放。第二句在句中插入 380 毫秒静音，第三句在“全部替换”后停 520 毫秒再说“停一下”。
2. 点「查看设备」，选择输入，再点「开启试音」。试着说“麻烦你点一下查找下一个”。看电平、临时字幕、定稿和是否被当成请求。声音太轻、底噪太大或有削波时，先调整麦克风距离和输入电平。
3. 按 Esc 停止。试音窗口不连接桌面模型，不读取屏幕，不点击，也不把麦克风原音或字幕写入文件。窗口里的首字时间从软件检测到人声算，实际开口一般更早。

![本地试音的定稿、电平和输入开关](results/voice-check.png)

### 开启完整桌面模式

按[完整环境](REPRODUCE.md#engine)准备运行程序、Strata Qwen4、视觉资源、冻结 AuT 和 direct 适配器。已安装完整环境的用户可只复核以下资源。后验表由本机 GGUF 生成，切换模型文件或分词器后要重建。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-asr.txt
& $py scripts\resources.py sense tokens vad
& $py scripts\posterior_bank.py
& $py scripts\setup_capsule.py
.\run-capsule.cmd
```

[悬浮窗](CAPSULE.md)和[控制台](run.cmd)默认读取所有显示器的可见区域，麦克风默认关闭。想在临时文档里练习时用 [run-window.cmd](run-window.cmd)。安装齐全并重启后，智能中文排在第一位。加载时会用本地生成的静音提前初始化声学编码器，此时不开麦、不读屏，也没有点击提议。如果只能看到原生模式，核对 `models/posterior.npz`、SenseVoice、Silero、direct 权重与当前环境中的可选依赖。

| 使用时 | 应该看到什么 |
|---|---|
| 点「选择设备」，选好后点麦克风 | 电平随说话变化。没反应时核对所选设备和 Windows 麦克风权限 |
| 说“帮我点一下预览大图” | 先看到暂听字幕，再显示定稿。只有找到目标才有待确认位置 |
| 说“等一下”，按停止或在有焦点的窗口中按 Esc | 撤销尚未执行的提议。全局停止键 Ctrl + Alt + F8 仅在注册成功时可用 |
| 听错同音字 | 点「校对原话」，原提议作废，收音关闭。编辑后手动发送，重新核对位置 |
| 完成操作 | 检查总览、放大区和蓝圈，确认或按 Ctrl + Enter 才点击。提议在 12 秒后过期 |

| 说话时查看临时字幕 | 核对目标或校对原话 |
|---|---|
| ![模拟输入设备的收音状态](results/voice-hearing.png) | ![待确认位置和校对入口](results/voice-review.png) |

收起面板会继续采集，断开、最小化或隐藏到托盘会停止采集。撤回不能撤销已经发出的点击。涉及付款、删除、发送等操作，请自行完成。周围的人和外放语音都可能触发识别，当前没有声纹验证和系统级回声消除。

<a id="method"></a>

## 从声音到落点

[Qwen3-Omni](https://arxiv.org/html/2509.17765v1) 描述了音视频分块预填充。[MiniCPM-o 双工接口](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/main/docs/en/api/duplex.md)在输出期间继续接收声音并允许打断。[Qwen3-ASR 流式实现](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py)会保留可修改的末尾。LiveCU 借鉴了这三点。当前实现仍在短话段内重算最新前缀，具有本地字幕、撤回和点击能力，尚未实现通用双工对话或语音回复。

1. **送入声音。** [采集线程](livecu/speech.py)把设备回调交给有界队列。连续重采样到 16 kHz，每次处理 20 毫秒。支持 8 到 192 kHz 的单声道和双声道输入。左右声道反相抵消或一路失效时改用有信号的声道。过载、丢帧或设备断开会撤销当前请求，丢帧前后的声音不拼接。
2. **估计底噪。** [检测器](livecu/listening.py)在 CPU 运行 [Silero VAD](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py)，使用与 [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/vad.py)配套的模型。每个流独立保存状态、64 个历史采样点和约 320 毫秒开头缓冲。对持续占主导的 50 或 60 Hz 嗡声渐入 115 Hz 高通滤波，按滤后剩余能量重新估计底噪。人声接近底噪时，结合神经网络概率和语音频带的谱峰保留轻声音节。对整句话统一增益。若连续 5 秒没听到人声，检测到能量上升时会另取开头缓冲复听。两次检测共用同一个模型，各自保存历史。只有同时满足人声频带和检测概率的条件，才会用短历史接管。
3. **分清停顿与句末。** 约 120 毫秒安静后尝试提前理解，完整请求通常等待至少 660 毫秒，不完整或带撤回的长句通常等 1,080 毫秒。明确的短停止词可在约 280 毫秒定稿。重新检测到话音可提前撤销旧提议，撤回不必等定稿。说到“请帮我点一下”或“右边窗口里的”时会多等一会儿。一次请只说一个动作，尽量在 7 秒内说完，过长的单段会被拒绝。
4. **保留原话和疑点。** 智能中文结合本机 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 的 CTC 声学输出、Qwen3-Omni AuT 和 LiveCU 适配器。[语义检查](livecu/intent.py)拦截明显的否定、转述和疑问。单说“取消”默认撤回，想点按钮请说“请点击取消按钮”。第一遍没听准短词且候选包含完整停止词时，再用 60 毫秒帧移内的其他起点复听。至少两次结果一致并达到置信度要求，才把字幕改为该停止词。复听只能撤回。
5. **把声音送给 Qwen4。** 识别和原生分支对整句判断一致时，可直接用原生向量。其他请求经[本地分词与向量混合](livecu/token_audio.py)保留方位和限定词。对显式控件名，可在原始音频上切两个以上重叠片段再次编码。单字歧义只能采用声学候选里已有的读法，冲突时拒绝。界面显示实际识别文本，点击路径不会把字幕直接当作输入框中的命令执行。
6. **边听边看。** [会话控制](livecu/controller.py)在听到第一句时预读屏幕，在较长的话段中尝试预填充。只有画面、会话版本和语音向量仍相同时才能复用。临时字幕和暂定位置都没有点击许可。全屏下用[局部复核](livecu/focus.py)重新读取小窗口，歧义按钮名还须经过独立的局部定位。两个小窗口并排时，如果说清了窗口方向，而全屏与并排放大的结果冲突，程序会排除与方位相反的窗口。在保留的窗口里，还需两个新视图指向同一目标。左右提示本身不能生成落点。模型看像素和输入。确认时重新检查真实窗口、目标和可见性，确认只能使用一次。

这一版改动集中在推理、语音处理和操作确认。原生三种模式仍可单独使用。智能中文依赖本地识别辅助，**没有新训练或重新发布 Qwen4、AuT 或 LiveCU 权重**。模型、数据与第三方许可见 [MODEL.md](MODEL.md)、[来源说明](REPRODUCE.md#sources)和 [NOTICE](NOTICE)。

<a id="results"></a>

## 实测与局限

**字幕一致**按忽略空格、标点和大小写后的整句比对。**转交**表示声音触发了定位请求，可能听错词。**点击生效**还要求预测点落在正确的真实控件内，应用给出预期反馈。转交和点击的数字不能混算。

先看与桌面操作直接相关的结果。36 条合成口语请求中，智能中文有 35 条在应用里生效，原生组合指令有 17 条。相似的弹框选项更难，另测 36 条仅完成 28 条。测试用的是独立桌面、模拟收音和脚本确认。真人数据只覆盖一个人的短词录音。

### 小声、停顿和闲聊

在 CPU 上给各模式送入完全相同的 16 kHz PCM。每 20 毫秒处理一次，每条输入独立，按采样位置推进。旧版为 v1.1.0，其中原生组合指令为 direct，自由语音为 free。表中分母是音频条数。1,019 条包括从同一原音派生的不同音量版本。

| 检查项 | 旧原生 | 旧自由 | 智能中文 |
|---|---:|---:|---:|
| 衰减后的声音有定稿 | 2/39 | 2/39 | 39/39 |
| 不完整请求停顿后续说，被拆开 | 3/15 | 3/15 | 0/15 |
| 已说出请求又撤回，曾误送 | 0/12 | 12/12 | 0/12 |
| 只有噪声，产生了话段 | 10/40 | 10/40 | 0/40 |
| 另拟的口语请求，转交 | 116/228 | 168/228 | 171/228 |
| 另拟的撤回与讨论，曾误送 | 4/312 | 184/312 | 0/312 |
| 真人短词请求，转交 | 73/76 | 76/76 | 72/76 |
| 其余真人短词，曾误送 | 2/187 | 171/187 | 1/187 |

轻声组把 13 条样例分别衰减 32 dB、40 dB，或衰减 32 dB 再加随机噪声。智能中文转交了其中 30 条请求，拦下 9 条停止。纯噪声包括静音、白噪声、模拟风扇声和按键声。续说停顿为 140 到 780 毫秒，撤回停顿为 140 到 620 毫秒。[全部记录](results/voice-acoustic.csv)还列出标准音量、完整请求、否定和闲聊。

有 57 条口语请求没转交，包括“先别动橡皮，只点字体颜色”这类带否定、多个目标或连续改口的句子。真人负例中的“贰”被听成按钮“二”。需要操作时，建议先停止，稍等后单独说新目标。

### 按原速连续输入

[116.48 秒回放](voice.html#continuous)一次送完 5,824 个 20 毫秒包，模拟 48 kHz 反相双声道，叠加稳态噪声和几段瞬态声。没有在句间重置设备或检测器，也没有传入标签。轻量试音和完整 CPU 语音前端都给出 24 个话段。完整前端 24 条里字幕一致 22 条，12 条请求全部转交，6 条停止和 6 条闲聊没有误送。另有 4 段只有背景声，都没有形成话段。

一条“同事让我点击发送给全部人”被听成“同时让我点击发送给全部人”，[修复前](results/voice-continuous-before.csv)被当成请求。加入转述检查后，字幕仍有同音错误，[修复后](results/voice-continuous.csv)没有转交。完整前端从输入波形起声到第一条非空字幕的中位数为 159.62 毫秒，P95 为 226.88 毫秒。从波形结束到定稿中位数为 735.7 毫秒，P95 为 1145.04 毫秒。不包括声卡缓冲或窗口绘制。没有连接显卡和桌面。

[10 分钟连续回放](results/voice-idle.csv)让同一套录音播放两遍，中间穿插较长的静音、风扇、打字、底噪变化和电源嗡声。模拟设备连续送入 30,000 个包，最晚一次回调比计划晚 20 毫秒。48 句都只定稿一次，整句一致 44 句。24 条请求都转交，12 条撤回和 12 条闲聊都没有转交。请求从句末到定稿中位数为 701 毫秒，P95 为 744 毫秒。“麻烦帮我按一下重新连接”曾漏掉开头的“麻烦”，这次两遍都完整，首字分别在起声后 166 和 164 毫秒出现。仍会将“他说的是请点击确认”听成“他说的事情点击确认”。

### 安静一会儿再开口

[对照回放](results/voice-wake.csv)先让检测器听 45.88 秒环境声，再从同一份检测状态分别接入 24 句合成语音。8 段背景中有两段相同的静音。对照组只关闭长时间安静后的复听与保护逻辑，保留其余处理。下表用采样时钟计算，检出时间从参考波形起声算，不计识别、桌面操作和设备时间。

| 192 次开口 | 关闭 | 开启 |
|---|---:|---:|
| 整句字幕一致 | 135 | 173 |
| 请求转交 | 93/96 | 96/96 |
| 明确识别为停止 | 39/48 | 48/48 |
| 停止或闲聊误送 | 0/96 | 0/96 |
| 检出人声中位数 | 180 ms | 63 ms |
| 检出人声 P95 | 678 ms | 140 ms |

- 换入 512 段纯噪声，出现早期活动信号的次数从 14 降到 0，其中判为开口的次数从 2 降到 0。再将切换时间[前后错开](results/voice-wake-shift.csv)，每 20 毫秒一档，共 4,096 次，未产生早期活动或话段。这些合成背景不包括外放的人声。
- [真人短词](results/voice-wake-words.csv)采用相同房间效果下的 263 条音频，每条只配一种背景。字幕一致从 120 条变为 223 条，未检测到人声从 101 条降到 4 条。76 个请求从转交 35 个变为 69 个，其他 187 个短词从误送 0 个变为 1 个。“贰”被听成了“二”。这组只检查语音处理。
- [输入格式](results/voice-devices.csv)覆盖三条试音样例、8 至 192 kHz 的六种采样率、单声道、普通双声道、左右各一路无声及反相双声道。模拟回调长短不一，90 次都得到预期的转交或停止判断，同一句在各配置下的字幕相同。

### 短暂停顿和环境声

- [句子没说完](results/voice-fragments.csv)。三种声音分别念六个开头，例如“麻烦帮我按一下”。分为只说开头、停 820 毫秒后补目标、停 820 毫秒后撤回三种情况。修复前 36 个两段音频全被拆开。修改后 18 条续说都只转交一次，另 36 条没有转交。
- [同一识别器开关环境处理](results/voice-rooms.csv)。同一人读的 263 个短词衰减 18 到 36 dB，加入不同强度的反射、接近 50 或 60 Hz 的嗡声及底噪。开关同时控制低频过滤和轻声音节检查。字幕一致从 202 条变为 222 条，无字幕从 15 条变为 2 条。其中完全没形成话段的从 7 条变为 1 条。76 条请求中单次完整转交从 61 条变为 68 条，187 条其他短词误送从 3 条变为 1 条。
- [模拟房间对照](voice.html#room)。相同 24 句叠加四种录音条件，每组另含 4 段背景声。低频干扰下，未过滤时“点保存草稿……先别点了”曾被拆句，前半句被送去定位。过滤后整句撤回。强宽频底噪下仍有 2 条请求没能完整转交，分别涉及“对比视图”和“改点保存副本”。没有覆盖同时说话的多人或扬声器回声。
- [另外 288 条对话](results/voice-dialogue.csv)。48 句由三种声音朗读，各做干净和加噪两版。相对开发初版，96 条请求转交从 84 条变为 96 条。192 条否定、转述和闲聊的误送从 23 条变为 0 条。仍有 3 条被拆成两段，均为“停，等我说完再点”。

以上语句和若干应用布局用于调试。真人样本只有一名普通话说话人。这些结果无法代表真人自由交谈、其他口音或物理声卡延时。

### 把话说给正在看桌面的 Qwen4

在两张 20 GB RTX 3080 上，Strata 按层分担同一个 Qwen4-35B-A3B 会话。Windows 独立桌面里运行真实的 Notepad++、系统弹框和仅计数的测试按钮。测试程序按实际位置合成客户区画面，模拟单屏和双屏。语音按原速送入，测试脚本只能确认或拒绝，不能替模型挪动落点。点中后还要核对真实子窗口、选区变化、文档长度、弹框返回值或按钮计数。测试使用窗口消息，没有在个人桌面移动鼠标。

| 用同一份语音比较 | 原生组合指令 | 智能中文 | 智能中文整句字幕一致 |
|---|---:|---:|---:|
| [12 句自然说法，每句三种条件](results/voice-scene.csv) | 17/36 | 35/36 | 28/36 |
| [指令集外的新按钮](results/voice-scene.csv) | 0/12 | 12/12 | 11/12 |
| [一名说话人的普通话短词](results/voice-human.csv) | 70/76 | 72/76 | 76/76 |

前两列是确认后应用效果正确的次数。自然说法组的三种条件为慧慧原音、康康衰减 32 dB 加噪、瑶瑶衰减 15 dB 加噪。音色、音量、噪声和屏幕布局一起变化，不能单独归因于某一项。按顺序原生完成 8、0、9 次，智能中文完成 11、12、12 次。原生模式在自然说法组提议了 1 个错误位置，在新按钮组提议了 2 个，测试脚本均拒绝。智能中文两组没有提出目标外位置，仍会漏掉请求。

- “麻烦帮忙选中右边对话框里的是”被听成“麻烦帮忙选中又干对话框里的事”，没有提议。另一次把“左边”听成“昨边”，原生音频分支仍找到了正确位置。36 次均启用了本地识别，其中 23 次最终使用原生向量，4 次混用原生与分词向量，9 次使用分词向量。
- 真人短词对应原样命名的测试按钮。其中“不是”“取消”“好”“结束”四个词有正确字幕，语义检查仍然拦下了它们。其他 72 个按钮均收到点击。真人数据仅覆盖一位普通话说话人的录音，未覆盖自由长句。
- [另测弹框](results/voice-contrast.csv)，36 个选择请求有 28 个成功，其中“是”7/12、“否”9/12、“取消按钮”12/12。8 次没有给出提议，包含把“选是”听成“显示”或“宣誓”、把“否”听成“狗”，还有两次字幕完全正确仍未定位到“是”。另 36 句停止、否定与讨论没有产生提议。对相似选项请说出按钮全名，核对后再确认。

### 说完后要等多久

[自然说法组](voice.html)按输入流计时。首条非空字幕从开始送入音频算，其余三项从参考波形的末尾算。每项只统计确实产生该事件的样本。各行起点与分母不同，不可相加。

| 智能中文 | 条数 | 中位数 | P95 |
|---|---:|---:|---:|
| 首条非空字幕 | 36 | 311 ms | 331 ms |
| 定稿 | 36 | 748 ms | 998 ms |
| 出现正确提议 | 35 | 1,345 ms | 1,786 ms |
| 应用处理完鼠标抬起消息，且结果正确 | 35 | 1,838 ms | 2,291 ms |

只比两种模式都成功的 17 条，原生从句末到应用返回的中位数为 1,498 ms，智能中文为 1,756 ms。按未舍入数字，两者中位数相差 257 ms。智能中文在这组里成功更多，也需要更久的判断和复核。计时包含脚本确认和位置复核，不含人看图、按确认键、硬件收音或物理鼠标的延迟。另一个[画面变化实验](DESKTOP.md)预先给出语音向量，24 次全部生效，中位数 1,175 ms，P95 为 1,475 ms，不能与上述数字相加。

[连续使用](results/voice-session.csv)在大屏和双屏布局各运行一个会话。22 次语音操作和 8 次文字操作全部得到预期反馈，另两次主动撤回后旧确认都被拒绝。[犹豫后续说](results/voice-hesitation.csv)单独把 20 条声学测试重放给完整模型，6 条续说都点对了，14 条不完整、撤回或停止都没有产生提议。启动阶段预热后，6 条续说从句末到生效的 P95 从 4,207 ms 降至 1,823 ms。样本很少，预热本身也需要时间。

### 还没有确认时打断

[待确认位置出现后再说话](results/voice-interrupt.csv)，输入设备为模拟的 48 kHz 反相双声道。常规、轻声、更轻和电源嗡声四个条件各播放 6 段撤回语音和 2 段非语音。24 次都在第二段语音起声后撤销了旧提议，旧的确认全部被拒绝，没有新提议或点击。起声到撤销的中位数为 61 ms，P95 为 180 ms。纯环境声没有撤销提议。**检测到下一次说话就可以撤销，程序此时还不知道整句话。** [修复前](results/voice-interrupt-before.csv)有两次在第二句话真正开始前就误撤销，因此不能把提前量记作负延时。

[等一会儿再喊停](results/voice-wait.csv)使用相同的 32 份测试输入。第一个命令结束后送入 6.58 至 7.70 秒的背景声，从观测到待确认位置到送入测试片段实际相隔 3.32 至 6.66 秒。24 次都在起声后撤销，撤销中位数 71 ms，P95 为 181 ms。另 8 段背景声没有误撤销。两轮测试都只在提议失效后尝试确认。已经发出的点击无法撤回。

另做[相位变化回放](results/voice-offsets.csv)，将嗡声衔接时机每次错开 20 ms，重复 480 组。修复前有 7 次提前触发、4 次纯噪声触发，修复后均为 0。360 段人声都能检出，其中 300 段检出时间没变，60 段晚了 20 ms。[再改频率、相位和音量](results/voice-mains.csv)测 384 组和另外 960 组，最终版本没有漏掉人声或在起声前误触发。这两组测的是检测回调，未启动字幕识别或桌面模型。

### 保留失败和早期实验

可查看[小规模方案对照](results/voice-pilot.csv)和[开发期间的逐条结果](results/voice-development.csv)。其中试过先预读画面、保留声学候选及重复定位等办法。各轮的输入量不同，部分只重跑了失败项，不能合并为准确率。另一次弹框测试在第一条记录前因窗口移动而中断，没有发出点击，也没有可计分的行。修正后重新运行整组。这里的语句和界面均用于开发，报告不代表对未见应用、口音或多人对话的泛化精度。

<a id="checks"></a>

## 如何复测

### 从保存的逐条记录复算

Python 3.11 标准库即可。不要使用 `-O`。先看 [voice.html](voice.html)，再核对生成它的 [CSV 统计脚本](scripts/check_voice.py)。检查包括输入散列、两模式配对、提议与撤销次数、落点与控件边界、窗口返回值和文档状态。仓库不附语音原件。

```powershell
python -B -X utf8 scripts\check_voice.py
python -B -X utf8 scripts\voice_report.py
```

### 不开麦克风，模拟一个连续设备

在轻量试音环境执行。生成整套测试需要三种 WinRT 中文音色，单独试麦克风不要求。先执行 `--prepare` 生成本地输入。下面每个输出路径都要是新文件。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -X utf8 bench\voice_continuous.py --prepare
& $py -B -X utf8 bench\voice_continuous.py --out results\continuous-check-local.csv
```

在完整桌面环境中再运行以下命令。以下测试使用 CPU，仍不启动视觉模型。请先准备试音样例和连续输入样例。加上 `--idle` 的测试会按原速运行 10 分钟。离线的声学审计只走采样时钟，不用来测耗时。

```powershell
& $py -B -X utf8 bench\voice_continuous.py --full --out results\continuous-smart-local.csv
& $py -B -X utf8 bench\voice_continuous.py --full --idle --out results\long-local.csv
& $py -B -X utf8 bench\voice_devices.py --out results\devices-local.csv
& $py -B -X utf8 bench\voice_wake.py --out results\wake-local.csv
& $py -B -X utf8 bench\voice_wake.py --shift-noise --out results\shift-local.csv
& $py scripts\voice_samples.py
& $py scripts\voice_samples.py --contrast
& $py scripts\voice_dialogue.py
& $py -B -X utf8 bench\voice_fragments.py --prepare --out results\voice-fragments-local.csv
& $py -B -X utf8 bench\voice_checks.py
& $py -B -X utf8 bench\voice_audit.py smart --out results\voice-small-local.csv
& $py -B -X utf8 bench\voice_audit.py smart --dialogue --out results\voice-dialogue-local.csv
& $py -B -X utf8 bench\voice_offsets.py --out results\offsets-local.csv
& $py -B -X utf8 bench\voice_offsets.py --series mains --out results\mains-local.csv
& $py -B -X utf8 bench\voice_offsets.py --series extended --out results\extended-local.csv
```

只运行基础审计可得到 216 条。要复现 1,019 条，还需 [Audio-CMN](https://github.com/hugolpz/audio-cmn/tree/3b48e380c5eb5d23c1d3d815d52c182a812c81c8) 的 263 条语音和仓库提供的 540 句合成计划。`--from-plan` 接受文本计划，可以跳过原生适配器的训练和训练音频生成。首次准备会通过 Git 和 HTTPS 读取公开语料。Audio-CMN 由 Yue Tan、Nicolas Vion、Hugo Pierre Lopez 于 2015 年提供，采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，本地解码、重采样并裁去首尾静音。

```powershell
& $py scripts\corpus.py
& $py scripts\sequence_plan.py
& $py scripts\mandarin.py --from-plan
& $py scripts\guard_plan.py --from-plan
& $py scripts\guard_plan.py --challenge
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\independent-plan.json -Folder independent
& $py -B -X utf8 bench\voice_audit.py smart --extended --out results\voice-full-local.csv
& $py -B -X utf8 bench\voice_room.py --out results\voice-room-local.csv
& $py -B -X utf8 bench\voice_wake.py --recorded-root . --out results\wake-words-local.csv
```

环境声测试使用完整环境的 SciPy，需要先准备连续语音的样例和真人录音。只测嗡声可以加 `--case hum`，无需真人语料。两种条件只切换环境声处理。句中停顿测试的 A 行来自开发中的旧规则，B 行是修复后复测的结果。

旧版对照使用 [v1.1.0](https://github.com/dy12021/Qwen4-LiveCU/tree/v1.1.0) 的原生组合指令与自由语音前端。准备独立、可信的旧版代码和对应的模型资源，仍然从新版目录调用 `bench/voice_audit.py`，把 `smart` 改为 `direct` 或 `free`，加上 `--legacy-root ..\v1.1.0` 并更换输出路径。这个选项会执行本地旧版代码。声学审计中的“转交”只检查有没有最终请求，不能替代[历史语义逐词命中率](REPORT.md)。

### 独立 Windows 桌面

按[完整环境](REPRODUCE.md#engine)准备 Notepad++、语音样例和模型。先检查显卡空闲。每条命令在新建的独立桌面运行，使用不重复的测试名。点击只在临时程序里投递窗口消息，不切换个人桌面。前两项试音 UI 和第三项几何测试不需要大模型，之后的任务请逐个执行。

```powershell
& $py -B -X utf8 bench\isolated.py meterOne voice_launcher
& $py -B -X utf8 bench\isolated.py meterTwo voice_test_window
& $py -B -X utf8 bench\isolated.py guardOne desktop_checks
& $py -B -X utf8 bench\isolated.py speechOne voice_scene clean quiet novel pause
& $py -B -X utf8 bench\isolated.py speechTwo voice_scene reject smart
& $py -B -X utf8 bench\isolated.py speechThree voice_new_controls
& $py -B -X utf8 bench\isolated.py speechFour voice_scene contrast smart
& $py -B -X utf8 bench\isolated.py speechFive desktop_session smart
& $py -B -X utf8 bench\isolated.py speechSix voice_human
& $py -B -X utf8 bench\isolated.py speechSeven voice_scene fragments smart
& $py -B -X utf8 bench\isolated.py speechEight voice_interrupt
& $py -B -X utf8 bench\isolated.py speechNine voice_interrupt --after-idle
& $py -B -X utf8 bench\isolated.py uiOne capsule voice
& $py -B -X utf8 bench\isolated.py uiTwo capsule flow
& $py -B -X utf8 bench\isolated.py uiThree capsule dual
```

窗口和音频状态日志在本地 `logs`、`results/<测试名>`。实时界面测试使用仿真设备，分别检查选麦、反相双声道、低音量、停顿续说、打断、丢帧恢复、拔出、校对、过期确认、双屏和断开。操作前后会复核实际 Win32 控件和应用状态。系统渲染、驱动、声卡、键鼠操作、语音包或负载不同都会影响结果。请保留失败行。
