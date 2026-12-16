# Four replicas · 四路输入与切换

[Real time](../../docs/media/four-D02.mp4) · [逐点暂停](http://127.0.0.1:8080/four.html?lang=zh&pause=1#D02/cue/6) · [English](http://127.0.0.1:8080/four.html?lang=en)

The silent films use the actual camera frames and timestamps from three simulator-assisted runs. The guided D02 cut stretches time at 18 decisions. It does not measure latency. The real-time cuts use the original clock. Playback inspection includes complete visual and motion prompts. The independent audit checks all 185 requests against public traces and repeats the RGB crops.

无声片使用三个真值辅助回合的相机画面和实测时钟。D02 慢放延长了 18 个决策点的停留时间，不能用它测延迟。实速版保留实际时钟。可在网页查看完整提示词，审计会按公开轨迹核对所有 185 条请求并从全景重裁特写。

```bash
./run.sh four-data --verify docs/data
# To rebuild from a matching private run, use a new output location.
./run.sh four "$RAW_D02" "$OUT_REAL"
./run.sh four "$RAW_D02" "$OUT_GUIDED" --guided
```

# Inside a handover · 改口后的 471 毫秒

[Narrated film · 中文讲解片](../../docs/media/inside.mp4) · [Chapters in English](http://127.0.0.1:8080/inside.html?lang=en) · [中文章节与模型输入](http://127.0.0.1:8080/inside.html?lang=zh) · [Shot timings](../../docs/data/inside.json) · [Bilingual script](narration.txt)

The opening plays a complete D05 at its recorded pace. The arm returns the juice it is holding, then grasps and delivers the milk. The rest breaks down one change, the overlapping D08 requests and the D07 audio fixture. Slowed passages and changes of episode are labeled. The narration is synthetic. Only the D07 quotation went through speech recognition.

开场按实测时间播放一次完整的 D05。机械臂先放回夹着的橙汁，再抓牛奶送入篮子。随后逐段讲解交接、D08 的连续改口和 D07 的语音输入。慢放与换回合都在片中标出。旁白为合成语音，只有 D07 引用的那句话送入语音识别。

| Time | What to inspect · 看点 |
| --- | --- |
| [00:23](http://127.0.0.1:8080/inside.html?lang=zh#b) | Actual camera, two numbered crops and context · 原始相机、两张编号特写与任务上下文 |
| [00:50](http://127.0.0.1:8080/inside.html?lang=zh#c) | Six tracks from worker and simulator clocks · 请求、相机、观察、改口推理、校验和控制 |
| [01:42](http://127.0.0.1:8080/inside.html?lang=zh#e) | Goal, measured XY, calibrated heights and four demonstrations · 目标、实测平面坐标、标定高度与四个示例 |
| [02:33](http://127.0.0.1:8080/inside.html?lang=zh#f) | The 471 ms transition at 1/40× · 放慢四十倍看交接前的九个控制步 |
| [02:53](http://127.0.0.1:8080/inside.html?lang=zh#g) | First complete line and step 140 · 首条完整路点与第 140 步 |
| [03:43](http://127.0.0.1:8080/inside.html?lang=zh#i) | Deliberately delayed v2 reply, v1 to v3 handover · 故意迟交第二版，第一版直接交给第三版 |
| [04:14](http://127.0.0.1:8080/inside.html?lang=zh#j) | Final transcript and spoken correction · 语音改口与文本定稿 |

## Inspect an instant · 逐步查看

[First line](http://127.0.0.1:8080/inside.html?lang=en#time/D05/448543) · [交接](http://127.0.0.1:8080/inside.html?lang=zh#time/D05/471153) · [Late reply](http://127.0.0.1:8080/inside.html?lang=en#time/D08/664311) · [语音](http://127.0.0.1:8080/inside.html?lang=zh#time/D07/509867)

Use ← and → on the time slider to jump between adjacent control steps. Hold Shift to move by 1 ms. The final value in a link is the signed number of microseconds since the second request. Each of the seven model requests can be inspected independently. The arm panel reports the step last submitted. The frame number reports the newest image whose render had finished at the cursor, which may lag behind the current step.

选中滑杆，用左右键逐个控制步跳转，按住 Shift 每次移动 1 毫秒。链接最后的数字为相对第二次请求的微秒数，可正可负。七条模型请求都可以单独展开。机械臂面板显示最近提交的一步，相机取当时已渲染完成的最新画面，二者可能有几步之差。

`python3 -B -m tools.inside.lanes` checks the packed [timeline](../../docs/data/handover.json) against the original trace events, recorded commands and model token IDs. To rebuild it from the original selected runs, pass `--runs "$STREAMRUA_RUNS" --output runs/timeline.json` from the repository root.

用 `python3 -B -m tools.inside.lanes` 对照原始事件、控制指令和模型词元核验[时钟记录](../../docs/data/handover.json)。如持有对应的原始运行目录，可在项目根目录给命令加上 `--runs "$STREAMRUA_RUNS" --output runs/timeline.json` 重新导出。

## Rebuild from the checkout · 本地重建

Use the repository root and an unused output path. Install DejaVu Sans Mono and the simulation dependencies from the [setup guide](../../README.md). The renderer reads the verified D05, D08 and D07 camera replays and logs. It draws a new frame at every scheduled timestamp, and copies only the audio track from the existing MP4. No policy or GPU is required. The sample count, codec output and font rasterization may depend on the installed tools.

在仓库根目录执行，输出路径须尚未存在。先按[安装说明](../../README.zh-CN.md)准备仿真依赖和 DejaVu Sans Mono 字体。程序从三段已核验的仿真重放与日志逐帧绘制，原讲解片只提供音轨。无需模型和显卡。编码和字体渲染会受安装版本影响。

```bash
./run.sh inside runs/explanation
./run.sh playback
python3 -B tools/check_release.py
```

`runs/explanation` includes a new 1080p MP4 with eleven chapters, two WebVTT files, the cover image, six stills and their timing record. The last two commands verify the **distributed** media. They check frame times, acoustic alignment, camera and prompt digests, worker assignments, token deadlines and the version active at each control step. [The raw token clock](../../docs/data/inside-motion.json) is relative to motion generation. In the six tracks, time zero is the receipt of the revised instruction.

输出目录含带十一章的 1080p 影片、两份字幕、封面、六张静帧和时序记录。后两条命令核验**随仓库提供的影片**，覆盖帧时刻、音频对齐、画面与提示词摘要、任务分配、动作词元时钟和控制步归属。[词元记录](../../docs/data/inside-motion.json)以动作生成开始为零点，六条并行轨道则以收到改口为零点。

## Optional speech synthesis · 重新合成旁白

Supply an extracted [Kokoro multilingual v1.1 package](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html) in `KOKORO_DIR`. The archive used here has SHA-256 `b78e1ac42b852e839cceaafbe88f66806bf5860992d1d7b9a3f2ad1198427aed`. It is excluded from the repository. Use a separate environment with the pinned voice dependencies.

将已解压的 Kokoro 目录设为 `KOKORO_DIR`，上方给出所用压缩包的校验值。仓库不含合成模型。在独立的语音环境中执行以下命令。

```bash
python3 -m venv .local/narration
.local/narration/bin/python -m pip install -r requirements/voice.txt
.local/narration/bin/python tools/inside/narrate.py "$KOKORO_DIR" runs/narration
./run.sh inside runs/fresh-film runs/narration
```

The 61 narration clips use speaker 3 and speed 1.12. The separate [D07 utterance](../../assets/zh-correction-01.wav) keeps its own sample clock. Regenerating speech can shift chapter boundaries slightly. For fixed timing use the original soundtrack.

旁白共 61 段，使用 3 号合成音色，语速 1.12。[D07 语音](../../assets/zh-correction-01.wav)单独插入。重新合成可能使章节边界略有变化，需要固定时序时可沿用原音轨。
