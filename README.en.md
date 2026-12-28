# Qwen4 LiveCU

[中文](README.md) · [Hugging Face](https://huggingface.co/dy12021/Qwen4-LiveCU) · [ModelScope](https://modelscope.cn/models/dy12021/Qwen4-LiveCU) · [335 recorded trials](report.html)

Say "查找下一个" (Find Next) and follow up with "再点一次" (do that again). LiveCU streams a selected window and short voice instructions into a Qwen4 session. Continuing a phrase can invalidate a pending action. A physical click already sent to a window cannot be undone by an interruption.

## Desktop capsule for Windows

LiveCU 1.1.0 embeds [Valen Team's Open Skydive capsule](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7) with the same local Qwen4 model and 1.0.0 adapters. After [building the Windows backend](REPRODUCE.md#engine), run `.\.venv\Scripts\python.exe scripts\setup_capsule.py` once and launch [run-capsule.cmd](run-capsule.cmd). The standalone [classic console](run.cmd) remains available.

![Capsule review with an actual crop of the selected window](results/capsule_review.png)

The microphone starts off. Start with the practice document. Check the actual pixel marked by the blue ring before pressing Ctrl + Enter. Esc cancels in the focused window. Hiding to the tray disconnects. The capsule uses a private pipe to the local controller. The [guide](CAPSULE.md) includes examples of a wrong proposal, a correct proposal and isolated UI tests. See [provenance](frontend/vendor/open-skydive/ORIGIN.md).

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

## Desktop runtime

For just the five demos, add `--mode direct` to both the download and verification commands. The desktop client loads only complete local modes. Restart it after adding more weights. Rerun the downloader to resume an interrupted transfer. Use `--range-mib 1` for shorter HTTP requests or `--range-mib 16` on a fast connection.

See [Windows setup](REPRODUCE.md#engine) for the full build. The tested system runs the Strata Qwen4-35B-A3B UD-Q4_K_M pack with the language layers split across two 20 GB RTX 3080 GPUs. The included patches extend a pinned MIT-licensed engine and vision reader. The optional ASR-assisted mode requires separate dependencies.

The desktop app starts with the microphone off. Run the sample generator on Windows with Mandarin voices installed, launch `run.cmd`, open the practice document and try "查找下一个". The orange position is provisional. The green one can be approved with Ctrl+Enter. Automatic clicking is limited to the in-memory practice document in supported modes. External windows always need confirmation. Stop/Esc is scoped to the focused console.

For a reproducible test, see [private desktop demos](REPRODUCE.md#demos). The test scripts open a separate non-interactive desktop and a disposable copy of Notepad++. A script drives the tab change and measures effects. The model sees window pixels and audio-derived features. Control rectangles are reserved for scoring.

## Evidence and limits

- Warm, command ready before window appearance. The correct window effect was observed on 177 of 180 trials. Median latency on successes was 162.8 ms from first visible content to handled mouse release.
- At 15 Hz, both current-only and paired-plus-current inputs passed 20 of 20 tab changes. Medians were 313.7 ms and 348.1 ms respectively.
- Twelve short Mandarin recordings by one speaker yielded 12 successful actions. Median time from speech end to window acknowledgement was 768.7 ms.
- In a separate synthetic challenge, the default adapter correctly accepted 86 of 228 positives and proposed actions on 4 of 312 negatives. The broader adapter reached 154 positives and 25 false proposals.

This is a constrained pointing prototype. It does not support general dialogue, speech output, arbitrary command names or autonomous desktop workflows. Never use it for consequential actions. Test only in disposable windows.

An anonymous GitHub checkout, a clean engine build and weights downloaded from Hugging Face reproduced 177 successful clicks in 180 trials, with identical abstentions. The observer used its fallback capture path on 27 trials. Compare [the measurements](REPORT.md#replay) and [per-trial data](results/hub-replay.csv) offline with `python scripts/recheck.py`.

Original work is Apache-2.0. See [NOTICE](NOTICE) and [Strata MIT license](patches/LICENSE-Strata).
