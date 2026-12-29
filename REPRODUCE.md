# 构建、实测与训练

[项目入口](README.md)　·　[模型接口](MODEL.md)　·　[实验结果](REPORT.md)　·　[开源权重清单](livecu_config.json)

## 1　按需安装

仅导出语音向量可按 [README](README.md) 用 CPU 运行。下文针对 Windows x64 的完整桌面实验，命令从源码根目录启动，不要使用关闭断言的 Python 优化选项。请给模型、构建和运行目录留足空间。预装 CUDA 版 PyTorch 后，常规 pip 安装会复用该版本。

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
& $py -m pip install -r requirements.txt
& $py scripts\fetch.py --hub hf --tower
& $py scripts\fetch.py --verify --tower
& $py scripts\make_samples.py
& $py -B -X utf8 bench\selfcheck.py
```

魔搭用户改用 `--hub ms`。默认下载器可断点续传，仅取 Qwen3-Omni 首分片中音频塔的字节区间。每次会核对数据区和重建后的完整 safetensors 两个散列。首次准备约需 4 GB 临时空间。已有官方首分片可用 `python scripts/fetch.py --shard <文件>`，此路径会先核对完整 4,997,899,632 字节分片的散列。模型卡中的七项权重和目标表必须与本仓库的 [livecu_config.json](livecu_config.json) 一致。脚本拒绝覆盖内容不同的已有权重。

只跑五个演示时，下载和校验两条命令均可加 `--mode direct`。控制台只会加载本地文件齐全的模式。添加其他模式后，重启控制台。下载中断时重跑同一命令可续传。默认每次请求最多 2 MiB，连接反复中断可加 `--range-mib 1`，稳定网络可使用 `--range-mib 16`。并发连接数由 `--workers` 控制，默认值为 4。

样例脚本使用系统 Windows PowerShell 5.1 和中文 WinRT 语音，首选 Microsoft Yaoyao。没有此音色时可指定 `--speaker Huihui` 或 `--speaker Kangkang`。语音包和版本差异会改变输入，评测与训练需使用原音色分组。无需打开麦克风。语音设备测试需自行开启，环境噪声或其他人说话也可能触发模型。

<a id="engine"></a>
### Qwen4、视觉塔和 CUDA 引擎

1. 从 [Strata](https://github.com/Niko1221/Strata/releases) 安装 Windows 版。用其模型管理功能准备 [Qwen4-35B-A3B](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) 的 **UD-Q4_K_M** 配置，包含 trunk40、专家包、PLE、视觉投影器。控制程序会读取 `%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-ud-q4_k_m.json`，并从 `%LOCALAPPDATA%\Programs\Strata\control\tools` 加载分词器。缺少配置时先检查本机 Strata 安装路径和模型版本。本仓库不会改动已安装的程序。
2. 安装 Git、Visual Studio C++ 开发工具、Windows SDK、CMake、Ninja 和 CUDA 13 工具包。验证环境为 Visual Studio 18 Community、CUDA 13.3、SM 86、64 GiB 系统内存、两张各 20 GiB 的 RTX 3080。启动检查要求每卡至少 14,700 MiB 可用显存、至少 13 GiB 可用系统内存。其他架构未验证。
3. 从根目录运行构建脚本。脚本通过 GitHub 获取[固定版本源码](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c)，校验两个源目录和五个补丁的输出，使用独立的 runtime 目录。也可以从[此版本 ZIP](https://codeload.github.com/Niko1221/Strata/zip/464a7bde8c67caf98a65a971fa8bc9856720941c) 准备本地压缩包，随后传入 `-Archive '路径'`。验证机器上的 MSVC 与 nvcc 组合使用了 `-AllowUnsupportedCompiler`，只有遇到此版本兼容问题时才需要这个开关。可另传 `-VS`、`-Toolkit`、`-SM` 与 `-Jobs`。

```powershell
.\build.ps1 -Toolkit $env:CUDA_PATH
& $py -B -X utf8 predict.py --device cuda:0 --wav samples\count.wav --image results\watchRelease_002.png --previous results\watchRelease_002_previous.png
# 启动后将自动读取所有显示器。需要手动选择时运行 & $py app.py --choose
.\run.cmd
```

示例输出为 JSON，关键字段是窗口坐标 point、视觉 token 数 image_tokens 和双帧 token 数 temporal_tokens。测试图片的 Count 按钮位于窗口右上侧。预测命令不会发出点击。完整控制台请参考 [README](README.md)。默认使用单一上下文分层执行，原始实验里双副本交替读写的额外代价较高。早期实验的状态交接代码仍保留在补丁内，常规启动不设置对应的总线变量。

### 可选的 Open Skydive 悬浮窗

完成以上准备后，关闭独立运行的经典控制台。下方最后一行会默认连接整个桌面。若只需要一个窗口，改用 `.\run-window.cmd`。Electron 单独安装，前端不调用上游云服务。适配器仍为 1.0.0 版本。参见[悬浮窗操作和检查](CAPSULE.md)及[全屏实验复测](DESKTOP.md#checks)。

```powershell
& $py scripts\setup_capsule.py
& $py scripts\setup_capsule.py --verify
.\run-capsule.cmd
```

<a id="demos"></a>
### 在隔离桌面重现五个演示

先生成上述样例并安装 FFmpeg，然后运行以下命令。默认标签可自行换成未使用的字母、数字和下划线组合。避免两个模型任务同时占用双卡。

```powershell
& $py scripts\resources.py npp
& $py -B -X utf8 bench\isolated.py Take01 film_take
& $py -B -X utf8 scripts\render_demos.py Take01
```

每条保留原始窗口图、逐帧时刻、输入音频和 manifest.json，位置为 `film/takes/Take01/`。脚本只在专用桌面运行，外部编辑器使用临时副本。录像里的 Find → Replace 切换由测试脚本触发，按钮落点来自模型。练习文档的第一条通过程序触发 Ctrl + Enter，后续开启练习自动点击。MP4 输出到 `film/demos/Take01/`，叠加的说明取自实测事件，渲染器会检查关键结果。未通过时请先检查原始 manifest。只测试练习文档可在录制命令末尾加 `--practice`，随后在渲染命令末尾加 `context stop`。

<a id="pause"></a>
### 复测叫停和相邻按钮

只看[原始记录](results/pause.csv)时，运行 `python scripts/check_pause.py` 即可，Python 3.11 标准库足够。重新采集需要与上述演示相同的环境、默认 Yaoyao 语音和便携版 Notepad++。入口只允许在独立测试桌面里的临时编辑器运行。最后的 5 表示做五个随机区组，每组 12 次。每次都记录，保留失败样本。

```powershell
& $py -B -X utf8 bench\isolated.py Pause01 pause_sweep 5
& $py -B -X utf8 scripts\check_pause.py Pause01 --write results\Pause01.csv
```

选新的标签，保留 `results/Pause01.json`、`film/takes/Pause01` 和日志。采集器检查首段加 560 ms 静音和停止指令能否逐采样点还原 `samples/retract.wav`。核算器验证每次的 WAV、时间线、首帧及计划顺序。脚本不要求新机器跑出与[这次实验](REPORT.md#pause)相同的成绩。延迟从首段音频裁切点算起，上一节的 180 条实验从窗口出现算起。

<a id="scale"></a>
### 复测小窗口放大

只需复核[120 条已发布记录](results/scale-windows.json)时，运行 `python scripts/check_scale.py`。重新测量需要准备相同语音和便携版 Notepad++，使用相同 Windows 缩放和窗口尺寸。两个条件逐对运行，第二轮反转先后顺序，界面会在独立桌面里的临时文档上实际点击。命令中的 2 表示两轮。用新标签保留旧记录。

```powershell
& $py -B -X utf8 bench\isolated.py Scale01 scale_windows 2
& $py -B -X utf8 scripts\check_scale.py results\Scale01.json
```

核算器检查同一对的 WAV 散列、按钮矩形、试次顺序、命中范围和结果。不同机器的窗口尺寸不一致时，不宜把两次实验的延迟直接合并。详见[指标与局限](REPORT.md#scale)。

### 可选的识别辅助模式

自由语音与智能中文共用 SenseVoiceSmall。智能中文还需 direct 和本机语音检测器，验证资源并重启后会排在首位。只做本地试音不需要显卡或 Qwen4。生成后验表和运行智能中文需要 Strata 安装目录中的 gguf-py 或兼容的 Python gguf 包。原生模式不依赖这些组件。

```powershell
& $py -m pip install -r requirements-asr.txt
& $py scripts\resources.py sense tokens vad
& $py scripts\posterior_bank.py
.\test-voice.cmd
```

[实时语音实测](VOICE.md#checks)给出了 20 毫秒输入、轻声、改口、否定句、连续桌面操作和模拟驱动测试的复测流程。现成结果只需 Python 3.11 标准库即可复算。

## 2　回归测试

下面的历史基准依赖第 3 节生成的语料、测试资源与早期对照检查点。可直接阅读仓库中保存的历史结果，也可用独立副本重建。完整流程中的 free 组需准备上述识别辅助模式。只想验证发布权重时，运行前面的五个演示即可。


[isolated.py](bench/isolated.py) 创建不切换显示的独立 Windows 桌面。测试程序只操作该桌面的临时窗口。Notepad++ 以 `-multiInst` 运行，使用单独的临时便携目录和文档，不覆盖用户配置。进入测试前会验证当前线程的桌面名。命令中的标签同时用于输出文件。用新标签可保留原始结果。

```powershell
& $py -B -X utf8 -u bench\isolated.py clickLocal actual 10 --settle
& $py -B -X utf8 -u bench\isolated.py watchLocal continuous 5
& $py -B -X utf8 -u bench\isolated.py speechLocal voice_zh
& $py -B -X utf8 -u bench\isolated.py flowLocal live_run --full
& $py -B -X utf8 -u bench\isolated.py retractLocal retract
& $py -B -X utf8 -u bench\isolated.py rollingLocal rollover 31
& $py -B -X utf8 -u bench\isolated.py ablationLocal practice_model
& $py -B -X utf8 -u bench\isolated.py uiLocal ui --full
& $py -B -X utf8 -u bench\isolated.py entryLocal entry
```

也可以用 [run-suite.ps1](bench/run-suite.ps1) 按顺序执行。界面测试会更新 `results/ui_*.png` 和 `results/launcher.png`。原始数据在 `results/<标签>.json`，日志在 `logs/<标签>.txt`。引擎和视觉塔有各自的日志。保留 `Release` 标签用于已交付的记录。

| 脚本 | 输入与预期输出 |
|---|---|
| actual | 每轮 18 个真实窗口，10 轮共 180 次。语音先准备好，首个可见画面开始计时。`--settle` 要求两次相近的有效画面 |
| continuous | 同一真实编辑器随机时相切换标签，15 Hz 连续采集。每种条件 20 次，使用成对的宽度、任务和语音 |
| voice_zh | 一位真人 12 个普通话短词，原速送帧，记录暂定落点、句末后点击及应用效果 |
| live_run | 60 个原速输入、换页、连续指代、打断和过期预览事件。原生、短词和识别辅助分组 |
| retract | 在指令与“停一下”之间插入 180、400、560 毫秒静音。按语音采样点裁切，单独报告拼接语料 |
| rollover | 同一会话连续使用 31 条口令，不缩小默认历史预算 |
| practice_model | 固定画面，替换、打乱、清零声音向量，检查模型坐标。此项不发送点击 |
| ui、entry | 真实界面流程与双击入口。没有打开实体麦克风 |

[report.py](scripts/report.py) 校验时间顺序、原始时间差、控件区域、应用效果以及引用 PNG 的完整性。用原始 `*Release.json` 和截图生成 [离线报告](report.html)、[汇总](results/summary.json) 和 [CSV](results/trials.csv)。[viewer.py](bench/viewer.py) 用临时无头浏览器从 `file://` 打开，检查切换、筛选、图层、窄屏和外部请求。需要另装 Playwright 与 Chromium。

```powershell
& $py -B -X utf8 scripts\report.py
& $py -B -X utf8 bench\viewer.py
```


## 3　语料与训练

**在新的工作副本中复现实验。** 训练脚本会写入同名检查点。准备与上面相同的完整模型环境和 AuT。需要 NumPy、SciPy、兼容的 gguf-py 和 Git。以下历史路径依赖训练时的三种中文语音包。下列命令会访问公共语料。重新训练后权重可能与发布哈希不同，此时请保留为独立实验。


中文合成使用 Windows 自带 WinRT 的 Huihui、Kangkang 训练，Yaoyao 留出。请使用 `powershell.exe` 的 Windows PowerShell 5.1 运行合成脚本。旧的 `speak.ps1` 仅用于诊断 SAPI 语音重复，不参与训练。每一步从本地 WAV 提取声学特征。特征包是中间产物，重建时需预留约 13 GiB 空间。若改动生成脚本应在新目录生成 WAV 和缓存，以免命中旧文件。

```powershell
& $py scripts\resources.py mini npp
& $py scripts\corpus.py
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\plan.json -Folder winrt
& $py scripts\check_audio.py
# 可选，需要另装兼容的 Transformers
# & $py scripts\verify_audio.py
& $py scripts\features.py
& $py scripts\human.py
& $py scripts\train.py
& $py scripts\train.py --joint

& $py scripts\sequence_plan.py
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\seq-plan.json -Folder seq
& $py scripts\sequence_features.py
& $py scripts\train_sequence.py
& $py scripts\samples.py

& $py scripts\mandarin.py
& $py scripts\guard_plan.py
& $py scripts\guard_plan.py --challenge
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\guard-plan.json -Folder avoid
& $py scripts\guard_features.py
& $py scripts\train_guard.py
& $py scripts\train_guard.py --balanced
& $py scripts\train_sequence.py --open

& $py scripts\conversation_plan.py
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\conversation-plan.json -Folder conversation
& $py scripts\conversation_features.py
& $py scripts\train_sequence.py --dialog
& $py scripts\train_guard.py --dialog

& $py scripts\varied_plan.py
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\varied-plan.json -Folder varied
& $py scripts\varied_features.py
& $py scripts\train_sequence.py --varied
& $py scripts\train_guard.py --varied
```

独立比对曾使用 Transformers 5.23.0。它不参与运行时推理。训练采用固定种子，但系统语音包版本、并行计算和驱动变化仍可能改变产物。语料生成脚本和独立挑战题目已公开，未包含原始录音。

## 4　单条输入与泛化

`v1` 是首轮有序投影器，`v2` 加入纠正和撤回，`v3` 扩展自然说法。`g1` 是提高短口令权重的拒绝器，`g2` 增加撤回训练，`g3` 改成预测是否属于操作话题。开发排序分为正确请求数减去两倍的错误提议数，错误包括目标错误和非指令触发。报告同时给出通过、拒绝、误提议和错目标的绝对数。`v2g1` 是控制台的默认组合。`v3g3` 用于需要逐次确认的自然说法模式。

```powershell
& $py bench\dialog_audit.py dev 660
& $py bench\dialog_audit.py test 660
& $py bench\dialog_audit.py blind 660
& $py bench\dialog_audit.py dev 660 --varied
& $py bench\dialog_audit.py test 660 --varied
& $py bench\dialog_audit.py blind 660 --varied
& $py scripts\independent_plan.py
powershell.exe -NoProfile -File scripts\winrt.ps1 -Manifest data\independent-plan.json -Folder independent
& $py bench\dialog_audit.py independent 660 --varied
```

单条审计按控制台端点规则逐个编码。一个输入被切成多段时，统计所有通过门控的最终动作，额外提议也算错误。开发集与测试集、故意挑战集分开。600 条最初留出的新句式在扩充训练前已经看过结果，只能作为后续回归测试。540 条独立样本用 [Qwen4 原始输出](data/author-output.json) 复现。它们由没有加载声学适配器的本地 Qwen4 写出，经语义审核和去重后，再用 Yaoyao 合成。[author.py](scripts/author.py) 负责重新生成原始句式，重跑会改变输入，复现本轮请使用保留的输出。

<a id="sources"></a>
## 5　来源与许可

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 与 [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695)。基座、投影和衍生权重依各上游许可使用。
- [Strata 的本地 MIT 许可](patches/LICENSE-Strata)。引擎起始提交 `464a7bde8c67caf98a65a971fa8bc9856720941c`。验证使用 [Notepad++ 8.9.9.1 官方便携版本](https://github.com/notepad-plus-plus/notepad-plus-plus/releases/tag/v8.9.9.1)，下载后在 runtime/npp/license.txt 保留上游 GPL 许可。
- **[Audio-CMN](https://github.com/hugolpz/audio-cmn) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), 2015), Yue Tan, Nicolas Vion, Hugo Pierre Lopez.** 使用 HSK 词语录音进行评估，按需解码、重采样和裁剪首尾静音。索引提交为 `3b48e380c5eb5d23c1d3d815d52c182a812c81c8`。索引中的词也用于生成合成干扰语句。真实录音未参与拟合。
- 英文使用 Pete Warden 的 [Speech Commands](https://arxiv.org/abs/1804.03209) 数据中的 [TensorFlow mini 子集](https://www.tensorflow.org/tutorials/audio/simple_audio)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。按音频内容去重、按说话人分组，部分录音裁剪静音。
- 辅助识别模式使用 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 和 [sherpa-onnx 转换版本](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17)，适用 FunASR 模型许可。训练和运行原生语音路径不依赖这套识别头。
