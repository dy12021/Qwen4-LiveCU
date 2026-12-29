# Qwen4 LiveCU

**双击 [run-capsule.cmd](run-capsule.cmd)，模型就绪后直接连接整个桌面。** 想把范围限定在一个窗口时，请用 [run-window.cmd](run-window.cmd)，这个入口会等待你选择。

LiveCU 在本地持续读取全部显示器的可见画面。说“查找下一个”，再说“再点一次”，或切到另一款应用输入下一条指令。Qwen4 会保留同一桌面会话内已经执行的操作。麦克风默认关闭，每次桌面点击都要确认。当前支持单次左键点击和有限的语音指令。

[Hugging Face 权重](https://huggingface.co/dy12021/Qwen4-LiveCU)　·　[魔搭权重](https://modelscope.cn/models/dy12021/Qwen4-LiveCU)　·　[试音与语音实测](VOICE.md)　·　[逐句回放](voice.html)　·　[离线全屏回放](desktop.html)　·　[模型原理](MODEL.md)　·　[实测与失败样例](REPORT.md)　·　[训练和构建](REPRODUCE.md)　·　[English](README.en.md)

## 先试一句

只想检查收音时，双击 [test-voice.cmd](test-voice.cmd)。点「轻声指令」「停顿后续说」或「中途喊停」，不用打开麦克风。选择输入设备、点「开启试音」后才收音。这个窗口不读屏、不执行动作，只用 CPU。

[安装语音组件](VOICE.md#install)后，悬浮窗会优先选择 **智能中文 · 本地辅助**，控制台显示为「智能中文 · 本地识别辅助」。可以说“麻烦你帮我点一下预览大图”，也可以中间停一下再接着说。先检查听到的原话和待点击位置，错了就按停止或校对文字。原生模式仍可手动选择。没有安装识别组件时，完整的原生组合指令仍可独立运行。

在[独立桌面实测](VOICE.md#results)中，12 句口语请求各用三种条件播放，原生组合指令完成 17/36，智能中文完成 35/36，其中字幕完全一致 28/36。智能中文从句末到正确提议的中位数为 1.35 秒。两种模式都成功的 17 条里，智能中文从句末到应用响应的中位数多了约 0.26 秒。另测真人录音只覆盖一位说话人的 76 个短词。以上测试使用模拟音频输入和脚本确认，不含现场收音和人的反应时间。

## 全屏操作与悬浮窗

悬浮窗使用 [Valen Team 的 Open Skydive 组件](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7)。核对总览中的位置和蓝圈内的实际按钮。按 Ctrl + Enter 后，程序会移动系统鼠标并点击。悬浮窗有焦点时，Esc 可以撤销还没执行的动作。下图来自[独立桌面的跨窗口测试](DESKTOP.md)。

| 整个桌面的实时预览 | 核对另一个进程的弹框 |
|---|---|
| ![整个桌面和本地语音样例](results/desktop_screen.png) | ![确认框中的总览和蓝圈落点](results/desktop_review.png) |

已有完整运行环境时，先执行 `.\.venv\Scripts\python.exe scripts\setup_capsule.py`。初次使用见[安装与操作说明](CAPSULE.md)。[经典控制台](run.cmd) 也默认连接整个桌面。只启动一个入口即可，从悬浮窗打开控制台能共用现有会话。

全屏模式会根据目标大小自动复核。只选一个窗口时，可以在连接前开启 **小窗口放大 1.25 倍**。Notepad++ 的[60 对对照实验](REPORT.md#scale)里，原尺寸完成 53 次，放大后完成 59 次。这个单窗口开关默认关闭。

## 先试哪一部分

- **直接看结果**　下载源码并在浏览器打开 [report.html](report.html)，无需安装模型。可以逐条看 335 次实验的窗口截图、落点、音频活动和时序。也可以查看 [CSV](results/trials.csv)。
- **试收音**　[轻量安装](VOICE.md#install)只需 Windows、Python 3.11 和 CPU。运行 [test-voice.cmd](test-voice.cmd) 可显示实时字幕和断句时间。
- **导出原生语音向量**　先下载适配器和冻结音频塔，再把一条语音导出为连续向量。CPU 即可。
- **运行完整控制台**　需要 Windows、匹配的 Strata Qwen4 资源和自编译的 CUDA 引擎。实测环境是 2 张 20 GB RTX 3080。请按[安装与构建](REPRODUCE.md#engine)完成准备。

### 语音向量

```bash
git clone https://github.com/dy12021/Qwen4-LiveCU.git
cd Qwen4-LiveCU
python -m pip install -r requirements-audio.txt
python scripts/fetch.py --hub hf --tower
python predict.py --device cpu --wav your-command.wav --vectors command.npy
```

选择魔搭时把 `--hub hf` 换成 `--hub ms`。若只想加载原生组合指令，在下载命令后加 `--mode direct`。三个模式合计 99.59 MB，冻结音频塔另约 1.30 GB。下载器会核对每个最终文件的 SHA-256。运行 `python scripts/fetch.py --verify --tower` 可在离线状态复核全套文件。

把 `your-command.wav` 换成 16 kHz、单声道、16 位 PCM 的 WAV（20 毫秒至 7 秒），例如说“计数”。Windows 安装了简体中文语音后，可以先运行 `python scripts/make_samples.py`，再用 `samples/count.wav`。向量文件名须未被占用。模型可能会拒绝未知声音。输出的 diagnostic 是近邻意图提示，不是原话转写。这个入口不会读取桌面、打开麦克风或执行点击。

### 五个可复现实例

| 实例 | 语音输入 | 核对什么 |
|---|---|---|
| 接着上次做 | 查找下一个 → 再点一次 → 替换 → 计数 → 全部替换 → 重置 | 首次确认后切到练习自动点击，选区从第一处移至第二处，最后恢复原文 |
| 续说叫停 | 你帮我点一下查找下一个……停一下 | 出现暂定位置，动作失效，点击数为零 |
| 窗口切换 | 你帮我点一下全部替换 | 测试脚本在说话时切至 Replace，模型从新画面找到 Replace All，文档四处改变 |
| 说到一半改口 | 查找下一个，算了，选计数吧 | 只点 Count，Notepad++ 报告四处匹配 |
| 替换前叫停 | 你帮我点一下替换全部……停一下 | 保留原文，完全没有点击 |

样例使用本机 WinRT 合成语音，两个叫停输入各拼接了 560 毫秒静音。重现五次录制见[隔离桌面演示](REPRODUCE.md#demos)。录制脚本按原速推入 20 毫秒 PCM 帧，记录模型事件与真实窗口像素。声轨来自同一份输入。图像中的圆圈是落点标记。测试模式只在独立桌面里的临时文档上允许自动操作。

### 经典控制台

完成[准备](REPRODUCE.md#engine)后，双击 [run.cmd](run.cmd)，等待“双卡就绪”。此时已连接全部显示器。想单独练习，可以改点“打开练习文档”，再试“查找下一个”。琥珀色虚圈是暂定位置，绿色实圈出现后按 Ctrl + Enter 确认。只有内置练习文档支持可选的自动点击。

![Qwen4 LiveCU 经典控制台等待确认](results/ui_pending.png)

**范围与隐私**　默认读取的像素可能包含其他应用和通知的内容。点击「断开」或把悬浮窗隐藏到托盘可停止读屏。收起面板仍会读屏。语音叫停和 Esc 都不能撤回已经发出的点击。避免在支付、删除、发信或含敏感数据的画面中试用。

## 怎么实现

16 kHz PCM → 冻结 Qwen3-Omni AuT → 可训练投影器和拒绝器 → 1 至 10 个有序的 2048 维向量。输入向量与窗口视觉 token 一起进入 Qwen4。视觉部分按需读取前后两帧，并保留当前帧的位置细节。两张卡按层分担一个 Qwen4 会话。只有完成点击的轮次才提交到历史。三个原生模式均不调用语音识别。智能中文和自由语音另外使用本地 SenseVoiceSmall，详情见[输入与断句](VOICE.md#method)。

| 模式 | 使用范围 | 权重 |
|---|---|---|
| smart | 自然中文、逐段字幕、改口与停顿续说 | direct + SenseVoiceSmall + 本地词表 + Silero VAD |
| free | 较早的逐字声学后验方案 | SenseVoiceSmall + 本地词表 |
| direct | 中文常用命令、指代、纠正和停止 | bridge-dialog + domain-balanced |
| varied | 口语化中文，可能误解闲聊，始终需要确认 | bridge-varied + domain-varied |
| word | 简短的中英文口令 | bridge-local |

这是自定义 PyTorch 适配器。不能作为独立的 Transformers 模型或 PEFT LoRA 加载。Qwen4 和音频塔保持冻结。音频在话段内重算有界前缀，原生样例通常等 660 毫秒静音。智能中文按话语是否完整调整等待时间。项目未实现通用语音对话、语音回复、任意目标识别、拖动和持续自主规划。

## 单窗口历史实测

以下数字只适用于单窗口实验。全屏定位、确认与点击的计时单独列在[桌面测试](DESKTOP.md#checks)里。

| 条件 | 验证成功 | 成功时的中位延迟 |
|---|---:|---:|
| 模型预热且口令已准备好，从窗口出现到应用处理完点击 | 177 / 180 | 162.8 ms |
| 持续观察标签切换，只用当前帧 | 20 / 20 | 313.7 ms |
| 相同场景，双帧加当前帧 | 20 / 20 | 348.1 ms |
| 一名真人的普通话短词录音，从语音结束到应用处理完点击 | 12 / 12 | 768.7 ms |

计时均来自隔离 Windows 桌面上的窗口消息与应用效果检查，未计人工审批、物理显示链路和实体鼠标。独立的 540 条合成口语挑战更难，原生组合指令在 228 条正例上答对 86 条，312 条负例中误提议 4 条。自然说法模式对应 154 条和 25 条。选择模式前请先读[完整报告](REPORT.md)。

**留意相邻按钮。** 另一次[60 条停顿实验](REPORT.md#pause)里，发出点击的 35 次只有 20 次完成四处替换。其余 13 次只改了一个词，2 次文档长度没变。这个场景不能套用上面 177 / 180 的成绩。可以对照[同一段操作里的正确和错误落点](CAPSULE.md)。

### 从公开仓库复测

从 GitHub 匿名下载代码，重新编译语言和视觉程序，再用 Hugging Face 下载件重复 180 次窗口实验。177 次点击通过效果检查，3 次拒绝与原实验相同。两轮的窗口采集方式略有不同。见[分项对比](REPORT.md#replay)和[逐条记录](results/hub-replay.csv)。在源码目录用 `python scripts/recheck.py` 即可离线核对两轮结果。

## 许可

原始代码和适配器采用 [Apache-2.0](LICENSE)。Strata 补丁保留 [MIT 许可](patches/LICENSE-Strata)。详见 [NOTICE](NOTICE) 和 [来源](REPRODUCE.md#sources)。本项目为独立实验。
