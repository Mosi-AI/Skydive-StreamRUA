# 普通话语音指令

九条音频均由 hexgrad 的 Kokoro-82M-v1.1-zh 离线合成，使用 sherpa-onnx 2.0.4 的 kokoro-multi-lang-v1_1 包和 3 号音色。原始合成采样率为 24 kHz，交付格式统一为 16 kHz、单声道、16 位有符号 PCM WAV。模型包附有 Apache-2.0 许可。沿用项目 THIRD_PARTY.md 的说明，音色与输出的公开再分发权另行核查。

All nine Mandarin clips were synthesized offline using hexgrad's Kokoro-82M-v1.1-zh, speaker index 3 in the sherpa-onnx kokoro-multi-lang-v1_1 package, with sherpa-onnx 2.0.4. The model package carries the Apache-2.0 license. The project tracks voice and output redistribution rights separately.

## 识别清单

| 文件 | Voice.play 最终识别原文 | 时长（毫秒） |
| --- | --- | ---: |
| [juice.wav](juice.wav) | 把橙汁放进篮子里 | 1691.125 |
| [milk.wav](milk.wav) | 换成牛奶 | 1048.875 |
| [milk-first.wav](milk-first.wav) | 把牛奶放进篮子里 | 1674.4375 |
| [juice-edit.wav](juice-edit.wav) | 改成橙汁 | 1035.75 |
| [juice-again.wav](juice-again.wav) | 还是要橙汁 | 1064.3125 |
| [green.wav](green.wav) | 拿起绿色方块 | 1613.8125 |
| [red.wav](red.wav) | 换成红色方块 | 1073.6875 |
| [bottle.wav](bottle.wav) | 拿起洗发水瓶 | 1664.75 |
| [car.wav](car.wav) | 换成玩具车 | 1064.5 |

本机 CPU 上用 StreamRUA 的 streamrua/asr.py 做了两次独立检查。第一次按 20 毫秒分帧输入 PCM。第二次通过 streamrua.voice.Voice.play 实时播放，每次读取 1600 帧。两次均由中文流式 Zipformer 直接识别，未向识别器传入文字。每条音频的最终识别都与表中原文一致。car.wav 在“换成”后加入自然停顿，避免本次测试中出现的“换乘”同音误识。

[清单](manifest.json) 记录每条音频的采样帧数、时长、SHA-256、合成参数及识别结果。Voice.play 的 expected 参数取对应条目的 sha256。本次检查到语音识别为止，后续模型动作和物理回合由集成运行验证。
