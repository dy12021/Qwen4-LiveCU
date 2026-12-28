# Open Skydive capsule

The desktop shell uses the original capsule, wave indicator, control buttons, reply bubble and inline approval widget from [Valen Team's Open Skydive](https://github.com/Valen-Team/open-skydive/tree/1d0b1dcfae805d15455a5d074bd3715d33749aa7). The following files are preserved byte for byte under the upstream Apache License, Version 2.0.

| File at upstream commit | SHA-256 |
|---|---|
| [ui/capsule.mjs](https://github.com/Valen-Team/open-skydive/blob/1d0b1dcfae805d15455a5d074bd3715d33749aa7/ui/capsule.mjs) | `00457fa2e5c7e6661df904808415e024fd716a16ac915a2ced18439d311935ca` |
| [ui/capsule.css](https://github.com/Valen-Team/open-skydive/blob/1d0b1dcfae805d15455a5d074bd3715d33749aa7/ui/capsule.css) | `6ff2a32306980b6151f5d49668de8183c9fc18de37f4cf639e69e448e721a359` |
| [LICENSE](https://github.com/Valen-Team/open-skydive/blob/1d0b1dcfae805d15455a5d074bd3715d33749aa7/LICENSE) | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |

LiveCU provides a separate Electron host, local Qwen4 state adapter, window picker, model controls, styles and a crop of the model's observation for review. The host supplies labels and adds controls at runtime through the mounted widget. The upstream agent, desktop automation, speech backend and cloud integrations are not bundled. This is an independent integration. See the LiveCU repository's NOTICE and CAPSULE.md.
