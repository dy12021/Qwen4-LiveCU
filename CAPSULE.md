# 桌面悬浮窗

[返回项目](README.md)　·　[完整安装](REPRODUCE.md#engine)　·　[原组件和许可](frontend/vendor/open-skydive/ORIGIN.md)

双击 [run-capsule.cmd](run-capsule.cmd) 后，右上角会出现可以拖动的悬浮窗。**双卡模型加载完毕即开始读取所有显示器的可见画面。** 麦克风保持关闭。想先选窗口或练习，请改用 [run-window.cmd](run-window.cmd)。它会停在连接页，不自动读屏。

| 默认全屏 | 复核落点 | 限定范围 |
|---|---|---|
| ![所有显示器实时预览](results/desktop_screen.png) | ![总览、原始局部和确认](results/desktop_review.png) | ![只选择单个窗口的启动页](results/desktop_choose.png) |

## 第一次运行

先完成 [Python 依赖、适配器、音频塔和本机 CUDA 引擎](REPRODUCE.md#engine) 的准备，使用项目根目录里的 `.venv`。如果原来的 [经典控制台](run.cmd) 能用，只需在项目目录执行下面的命令。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts\setup_capsule.py
& $py scripts\setup_capsule.py --verify
.\run-capsule.cmd
```

安装脚本优先复用本机通过哈希校验的官方 Electron 45.5.0 缓存。缺少缓存时，从 [GitHub Release](https://github.com/electron/electron/releases/tag/v45.5.0) 下载 Windows x64 运行时，约 158.5 MB。可以把下载好的官方 `electron-v45.5.0-win32-x64.zip` 通过 `--archive` 传给脚本。安装器核对文件大小、SHA-256 和解压文件清单。无需 npm。

若没有样例按钮，安装简体中文语音后运行 `& $py scripts\make_samples.py`，再重启。也可以直接输入文字，或导入 20 毫秒至 7 秒的 16 kHz 单声道 16 位 PCM WAV。语音样例以原速输入模型，扬声器不播放。麦克风只在手动开启后工作。

## 语音输入

先用 [test-voice.cmd](test-voice.cmd) 检查音量、字幕和断句，不会连接桌面。安装了[可选组件](VOICE.md#install)并重新启动后，智能中文会列在第一位。展开悬浮窗，在麦克风关闭时点「选择设备」，再从列表中选择输入设备。系统有耳机、虚拟声卡或多个同名设备时，可以按音频接口区分。

- 点麦克风才开始听。音量条显示输入电平，提示会区分静音、声音过轻、嘈杂和过载。
- 「暂听」会跟着语音更新，继续说会撤回旧的暂定位置。等「听到」显示完整句子，再检查蓝圈。若同音字识别错了，可以在待确认气泡里点「校对原话」编辑文字。校对会撤销原提议并停止收音，修改后由你手动发送。
- 如果输入断续，先停下来等提示消失，再从头说。设备拔出后必须重新连接。说“停一下”能取消待确认动作。已经发出的点击无法撤回。

[逐句结果与限制](VOICE.md#results)包含自然请求、轻声、停顿、临时撤回和非指令。智能中文的桌面动作需要逐次确认，练习窗口也不自动点击。

## 跨窗口操作

1. 先把要操作的窗口放到看得见的位置。输入“点击查找下一个”，或手动开启麦克风再说话。
2. 看总览小圆点在哪块屏幕，再看蓝圈内的按钮。**确认点击**或 Ctrl + Enter 会让系统鼠标移动到该位置并发送一次左键点击。12 秒内未确认就作废。
3. 在另一款可见应用里继续下指令，不需要重新连接。想把范围缩小，点「选单个窗口」。改回桌面时点「整个桌面」。切换范围会关闭麦克风、作废待确认动作并重置当前上下文。
4. 点「断开」停止采集。若模型还在加载，可点「取消连接」。详见[操作范围、隐私和复测](DESKTOP.md)。

## 小窗口放大

若只想让模型看到一个窗口，先用 [run-window.cmd](run-window.cmd) 启动，在连接前打开「小窗口放大 1.25 倍」，再选单个窗口。最长边不超过 1024 像素时，模型会收到放大后的当前帧，窗口名旁显示 1.25×。实际窗口和最终坐标不变。桌面模式独立判断是否需要局部复核。

| 连接前打开 | 放大已生效 |
|---|---|
| ![放大开关](results/capsule_toggle.png) | ![窗口旁的放大标识](results/capsule_detail.png) |

同一编辑器的 60 对[小窗口实验](REPORT.md#scale)中，原尺寸完成 53 次，放大后完成 59 次。首帧计算更重，也没有跨应用验证。这个开关默认关闭。外部窗口始终逐次审批。

## 试一次连续操作

1. 用单窗口入口启动，或在悬浮窗点「断开」。点「练习文档」，等到模型就绪，确认下方显示的是练习窗口。
2. 点「查找下一个」。核对蓝圈标出的**具体按钮**，按 Ctrl + Enter 或点「确认点击」。选区应移到第一处。
3. 点「再点一次」，核对后确认。文档应显示第 2 / 3 处。点击计数只表示应用收到了鼠标事件，任务结果还要看文档。
4. 点「更多」中的「查找前叫停」。等提示结束，核对点击次数有没有变化。也可以在下一次落点出现时按 Esc 或点「取消」。
5. 点「断开」结束当前会话。退出程序会释放模型。切到经典控制台可以查看同一会话的完整画面和日志，无需再启动一个后端。

## 为什么要看蓝圈

这两张图来自**同一次**隔离桌面测试里的 Notepad++ 临时文档。左图输入的是中文合成语音，右图是随后发出的英文文字。两次要求都是全部替换。

| 取消这次提议 | 核对后确认 |
|---|---|
| ![蓝圈实际落在相邻的 Replace](results/capsule_miss.png) | ![蓝圈实际落在 Replace All](results/capsule_hit.png) |
| 顶部提示是 Replace All，但圈住的按钮是 Replace。测试取消了这次操作。 | 圈住 Replace All 后，测试确认了这次点击，四处 blue 变为 indigo，文档由 121 增至 129 字节。 |

标签提示代表输入意图。它不能验证落点。放大图取自模型实际观察的帧，蓝点是拟点击的像素。鼠标移到图片上可淡化蓝圈。窗口移动、画面改变或目标失效时，原提议可能会被拦下。外部窗口始终需要逐次确认。详细数字见[停顿实验](REPORT.md#pause)。

## 如何停止

- 悬浮窗获得焦点时按 Esc。注册成功后，面板还会显示全局停止键 Ctrl + Alt + F8。若被别的程序占用，就用悬浮窗的停止按钮。
- 待确认操作从生成开始最多保留 12 秒。下一条声音可能先使它失效。每次确认只对应当前连接、当前提议和这张预览图。停下不能撤回已经发出的点击。
- 收起面板会保留当前会话、屏幕采集和麦克风状态。断开、最小化悬浮窗或隐藏到托盘会停止采集并撤销待确认动作。单击托盘图标恢复，右键可退出。
- 「清空上下文」清除当前操作历史。桌面模式下直接给下一窗口发指令即可。不要拿支付、删除、发信或含敏感数据的界面试验模型。

## 前端与模型怎样相连

悬浮条、波形、操作按钮、消息气泡和确认区域直接使用 [Valen Team 的 Open Skydive 组件](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7)。原文件和许可逐字节保留。LiveCU 自行实现了展开面板、窗口选择、截帧放大、托盘和本地进程通信。上游的云服务、代理执行器和语音后端均未接入。

[Electron 主进程](frontend/main.cjs) 只加载本地文件，渲染页启用沙箱和上下文隔离。它通过子进程的标准输入输出与 [Python 桥接层](capsule_host.py) 通信，不开 HTTP 或 WebSocket 监听端口。窗口标题仅在请求列表时枚举。前端只能提交窗口选择标识、输入、操作意图及确认标识，不能提交任意点击坐标。Python 端继续使用原有的会话、模型、窗口检查和点击许可。原始界面可单独通过 `run.cmd` 启动，请避免两个实例同时加载模型。

## 自己复测

测试在独立桌面里运行，不切换当前屏幕。每次改用新的标签以保留前一次结果。前四项只验证启动、桌面隔离与界面。其余需要双卡与样例，最后两项还需要便携版 Notepad++。脚本只在一次性文档上确认操作，不能用来测试个人窗口。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 bench\isolated.py PillDefault capsule default
& $py -B -X utf8 bench\isolated.py PillVoice capsule voice
& $py -B -X utf8 bench\isolated.py PillGuard capsule guarded
& $py -B -X utf8 bench\isolated.py Pill01 capsule launcher
& $py -B -X utf8 bench\isolated.py Pill02 capsule quick
& $py -B -X utf8 bench\isolated.py Pill03 capsule flow
& $py -B -X utf8 bench\isolated.py PillZoom capsule detail
& $py scripts\resources.py npp
& $py -B -X utf8 bench\isolated.py Pill04 capsule controls
& $py -B -X utf8 bench\isolated.py Pill05 capsule external
```

`voice` 检查模拟的双声道麦克风、实时字幕、噪声、丢帧和拔出。`default` 和 `launcher` 分别验证两个实际批处理入口，`guarded` 检查非交互桌面会禁止系统桌面采集，`quick` 检查主题、折叠与托盘，`flow` 跑连续操作、重放旧确认、停止与断开，`detail` 在放大模式重跑练习，`controls` 检查过期、移动窗口和托盘断开，`external` 检查取消和确认后的文档效果。全屏跨进程和多屏验证见[桌面实验](DESKTOP.md#checks)。结果保存在 `logs/<标签>.txt` 和 `results/<标签>/`。
