# Qwen4 LiveCU

[中文](README.md) · [Hugging Face](https://huggingface.co/dy12021/Qwen4-LiveCU) · [ModelScope](https://modelscope.cn/models/dy12021/Qwen4-LiveCU) · [Full desktop replay](desktop.html) · [335 recorded trials](report.html)

LiveCU now opens the **entire visible Windows desktop** by default, including additional monitors. Say "查找下一个" (Find Next) and then "再点一次" (do that again). You can also type a short instruction about a different visible window without starting over. Only a confirmed click is added to the conversation.

## Desktop capsule for Windows

LiveCU 1.2.0 embeds [Valen Team’s Open Skydive capsule](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7) with the local Qwen4 model and existing 1.0.0 adapters. After [building the Windows backend](REPRODUCE.md#engine), run `.\.venv\Scripts\python.exe scripts\setup_capsule.py` once. [run-capsule.cmd](run-capsule.cmd) and [the classic console](run.cmd) automatically load the model and start reading all screens. Use [run-window.cmd](run-window.cmd) to start disconnected and choose a single window instead.

![A separate process is targeted from the desktop view](results/desktop_review.png)

The microphone starts off. Check both the desktop overview and the magnified blue ring before pressing Ctrl + Enter. Each desktop approval moves the system pointer and sends one left click. Esc cancels a pending action in the focused capsule. Disconnect or hide to the tray to stop screen capture. Collapsing the panel keeps the session active. Start with a disposable document. The [guide](CAPSULE.md) covers the controls and [desktop tests](DESKTOP.md#checks) distinguish location accuracy, private window events and physical mouse delivery. See [provenance](frontend/vendor/open-skydive/ORIGIN.md).

In a [separate 60-trial stop experiment](REPORT.md#pause) the editor received 35 clicks. Only 20 replaced all four occurrences. Thirteen changed one word and two left the document length unchanged. A spoken stop cannot undo a click. Always verify the target and stick to disposable documents.

Optional 1.25× scaling for small windows is off by default. It increased verified task completions from 53/60 to 59/60 in [one paired Notepad++ experiment](REPORT.md#scale). The first image took longer to encode. This experiment used six synthetic utterances in one voice and five client widths. Other applications and voices remain untested for this setting.

## Try the audio adapter

Use Python 3.11. A CPU is sufficient to produce vectors. Supply your own 16 kHz mono PCM16 WAV, 20 ms to 7 seconds long.

```bash
python -m pip install -r requirements-audio.txt
python scripts/fetch.py --hub hf --tower
python predict.py --device cpu --wav command.wav --vectors new.npy
```

Use `--hub ms` for ModelScope. The downloader checks SHA-256 against [the local manifest](livecu_config.json). It downloads 99.59 MB of adapter assets plus about 1.30 GB for the frozen audio encoder. The default Chinese command adapter maps Qwen3-Omni audio representations to up to ten vectors of dimension 2048. It uses prototype diagnostics and a rejection network. There is no ASR text in the native input path.

## Live Mandarin input

Install the [optional speech components](VOICE.md#install) to enable **智能中文** (Smart Mandarin). It becomes the preferred desktop mode when the direct adapter, local SenseVoiceSmall, the posterior table and Silero VAD are available. The three native modes still work independently. This release changes runtime inference and input handling. It uses the existing adapter weights.

[test-voice.cmd](test-voice.cmd) opens a CPU-only input check. It has three built-in examples, an input selector, a level meter, live captions and endpoint timing. It starts with the microphone off and cannot see or operate the desktop. In the main app, read the caption and check the highlighted location before confirming. A correction cancels any pending proposal. It cannot undo an action that already ran.

Across 12 conversational requests replayed in three conditions, the native direct mode produced 17/36 verified application effects and Smart Mandarin produced 35/36. Smart Mandarin transcribed 28 of those 36 inputs exactly after normalization. On the 17 shared successes, its median time from speech end to application acknowledgement was 257 ms longer. In a separate popup test, it completed 28 of 36 choices, with no proposals on 36 negative examples.

Run `python scripts/check_voice.py` to recompute the [speech results](VOICE.md#results). The acoustic benchmark measures the decision to forward speech. The [offline viewer](voice.html) compares caption, proposal and application outcomes. Tests use synthesized Mandarin and single-speaker Audio-CMN recordings in isolated Windows applications. A reviewer script checks the exact target before sending a private window message. It excludes real microphone capture, human review time and physical mouse input.

## Desktop runtime

For just the five demos, add `--mode direct` to both the download and verification commands. The desktop client loads only complete local modes. Restart it after adding more weights. Rerun the downloader to resume an interrupted transfer. Use `--range-mib 1` for shorter HTTP requests or `--range-mib 16` on a fast connection.

See [Windows setup](REPRODUCE.md#engine) for the full build. The tested system runs the Strata Qwen4-35B-A3B UD-Q4_K_M pack with the language layers split across two 20 GB RTX 3080 GPUs. The included patches extend a pinned MIT-licensed engine and vision reader. The optional ASR-assisted mode requires separate dependencies.

The desktop app starts with the microphone off. Run the sample generator on Windows with Mandarin voices installed, launch `run.cmd`, open the practice document and try "查找下一个". The orange position is provisional. The green one can be approved with Ctrl+Enter. Automatic clicking is limited to the in-memory practice document in supported modes. External windows always need confirmation. Stop/Esc is scoped to the focused console.

For a reproducible test, see [private desktop demos](REPRODUCE.md#demos). The test scripts open a separate non-interactive desktop and a disposable copy of Notepad++. A script drives the tab change and measures effects. The model sees window pixels and audio-derived features. Control rectangles are reserved for scoring.

## Single-window measurements and limits

The historical numbers below use single-window captures and private window messages. They exclude human review and physical input.

- Warm, command ready before window appearance. The correct window effect was observed on 177 of 180 trials. Median latency on successes was 162.8 ms from first visible content to handled mouse release.
- At 15 Hz, both current-only and paired-plus-current inputs passed 20 of 20 tab changes. Medians were 313.7 ms and 348.1 ms respectively.
- Twelve short Mandarin recordings by one speaker yielded 12 successful actions. Median time from speech end to window acknowledgement was 768.7 ms.
- In a separate synthetic challenge, the direct adapter correctly accepted 86 of 228 positives and proposed actions on 4 of 312 negatives. The broader adapter reached 154 positives and 25 false proposals.

This is a constrained pointing prototype. It does not support general dialogue, speech output, arbitrary command names or autonomous desktop workflows. Never use it for consequential actions. Test only in disposable windows.

An anonymous GitHub checkout, a clean engine build and weights downloaded from Hugging Face reproduced 177 successful clicks in 180 trials, with identical abstentions. The observer used its fallback capture path on 27 trials. Compare [the measurements](REPORT.md#replay) and [per-trial data](results/hub-replay.csv) offline with `python scripts/recheck.py`.

Original work is Apache-2.0. See [NOTICE](NOTICE) and [Strata MIT license](patches/LICENSE-Strata).
