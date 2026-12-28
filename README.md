# Qwen4 LiveCU

**说“查找下一个”，再说“再点一次”。试试在操作发出前补一句“停一下”，看提议能否被及时撤销。**

LiveCU 是一个本地运行的桌面语音控制实验。它持续读取一个选定窗口，把声音直接投影成向量，让 Qwen4 结合当前画面和已完成的操作提出单次左键点击。默认不录音，外部窗口每次都要确认。当前只覆盖受限的操作词和短句。

[Hugging Face 权重](https://huggingface.co/dy12021/Qwen4-LiveCU)　·　[魔搭权重](https://modelscope.cn/models/dy12021/Qwen4-LiveCU)　·　[模型原理](MODEL.md)　·　[实测与失败样例](REPORT.md)　·　[训练和构建](REPRODUCE.md)　·　[English](README.en.md)

## 新的悬浮窗

用 [Valen Team 的 Open Skydive 悬浮组件](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7) 操作本机 Qwen4。看蓝圈实际圈住哪个按钮，再决定是否执行。下面是双卡实测截图。

| 在练习窗口发指令 | 确认模型的落点 |
|---|---|
| ![练习文档和语音样例](results/capsule_practice.png) | ![确认查找下一个](results/capsule_review.png) |

已有完整运行环境时，先执行 `.\.venv\Scripts\python.exe scripts\setup_capsule.py`，再双击 [run-capsule.cmd](run-capsule.cmd)。初次使用见[安装与操作说明](CAPSULE.md)。[经典控制台](run.cmd) 仍然可用。两个界面共用同一个本地推理后端。

在相邻按钮容易混淆的小对话框里，可以在连接前开启 **小窗口放大 1.25 倍**。Notepad++ 的[60 对对照实验](REPORT.md#scale)里，原尺寸完成 53 次，放大后完成 59 次。首帧编码开销上升，默认关闭。

## 先试哪一部分

- **直接看结果**　下载源码并在浏览器打开 [report.html](report.html)，无需安装模型。可以逐条看 335 次实验的窗口截图、落点、音频活动和时序。也可以查看 [CSV](results/trials.csv)。
- **只试语音**　Python 3.11 和 CPU 即可。先下载适配器和冻结音频塔，再把一条语音导出为连续向量。
- **运行完整控制台**　需要 Windows、匹配的 Strata Qwen4 资源和自编译的 CUDA 引擎。实测环境是 2 张 20 GB RTX 3080。请按[安装与构建](REPRODUCE.md#engine)完成准备。

### 语音向量

```bash
git clone https://github.com/dy12021/Qwen4-LiveCU.git
cd Qwen4-LiveCU
python -m pip install -r requirements-audio.txt
python scripts/fetch.py --hub hf --tower
python predict.py --device cpu --wav your-command.wav --vectors command.npy
```

选择魔搭时把 `--hub hf` 换成 `--hub ms`。若只想加载默认模式，在下载命令后加 `--mode direct`。三个模式合计 99.59 MB，冻结音频塔另约 1.30 GB。下载器会核对每个最终文件的 SHA-256。运行 `python scripts/fetch.py --verify --tower` 可在离线状态复核全套文件。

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

完成[准备](REPRODUCE.md#engine)后，双击 [run.cmd](run.cmd)。选择“打开练习文档”，等待“双卡就绪”。试“查找下一个”。琥珀色虚圈是暂定位置，绿色实圈出现后按 Ctrl + Enter 确认。想连续试用时，勾选“练习窗口自动点击”。切换窗口、语音模式或按停止键时会撤销待执行动作。

![Qwen4 LiveCU 经典控制台等待确认](results/ui_pending.png)

**安全边界**　默认只预览。程序按需枚举可见窗口标题，收音需要手动开启。其他窗口不允许自动点击。不要在支付、删除、发信等可能带来损失的界面测试。语音叫停和 Esc 都不能撤回已经发出的点击。建议先用一次性文档，避免暴露敏感内容。

## 怎么实现

16 kHz PCM → 冻结 Qwen3-Omni AuT → 可训练投影器和拒绝器 → 1 至 10 个有序的 2048 维向量。输入向量与窗口视觉 token 一起进入 Qwen4。视觉部分按需读取前后两帧，并保留当前帧的位置细节。两张卡按层分担一个 Qwen4 会话。只有完成点击的轮次才提交到历史。默认路径不调用 ASR。

| 模式 | 使用范围 | 权重 |
|---|---|---|
| direct | 中文常用命令、指代、纠正和停止 | bridge-dialog + domain-balanced |
| varied | 口语化中文，可能误解闲聊，始终需要确认 | bridge-varied + domain-varied |
| word | 简短的中英文口令 | bridge-local |

这是自定义 PyTorch 适配器。不能作为独立的 Transformers 模型或 PEFT LoRA 加载。Qwen4 和音频塔保持冻结。音频在话段内重算有界前缀，语音结束默认等待约 660 毫秒静音。项目未实现通用语音对话、语音回复、任意目标识别、拖动和持续自主规划。

## 实际表现

| 条件 | 验证成功 | 成功时的中位延迟 |
|---|---:|---:|
| 模型预热且口令已准备好，从窗口出现到应用处理完点击 | 177 / 180 | 162.8 ms |
| 持续观察标签切换，只用当前帧 | 20 / 20 | 313.7 ms |
| 相同场景，双帧加当前帧 | 20 / 20 | 348.1 ms |
| 一名真人的普通话短词录音，从语音结束到应用处理完点击 | 12 / 12 | 768.7 ms |

计时均来自隔离 Windows 桌面上的窗口消息与应用效果检查，未计人工审批、物理显示链路和实体鼠标。独立的 540 条合成口语挑战更难，默认模式在 228 条正例上答对 86 条，312 条负例中误提议 4 条。自然说法模式对应 154 条和 25 条。选择模式前请先读[完整报告](REPORT.md)。

**留意相邻按钮。** 另一次[60 条停顿实验](REPORT.md#pause)里，发出点击的 35 次只有 20 次完成四处替换。其余 13 次只改了一个词，2 次文档长度没变。这个场景不能套用上面 177 / 180 的成绩。可以对照[同一段操作里的正确和错误落点](CAPSULE.md)。

### 从公开仓库复测

从 GitHub 匿名下载代码，重新编译语言和视觉程序，再用 Hugging Face 下载件重复 180 次窗口实验。177 次点击通过效果检查，3 次拒绝与原实验相同。两轮的窗口采集方式略有不同。见[分项对比](REPORT.md#replay)和[逐条记录](results/hub-replay.csv)。在源码目录用 `python scripts/recheck.py` 即可离线核对两轮结果。

## 许可

原始代码和适配器采用 [Apache-2.0](LICENSE)。Strata 补丁保留 [MIT 许可](patches/LICENSE-Strata)。详见 [NOTICE](NOTICE) 和 [来源](REPRODUCE.md#sources)。本项目为独立实验。
