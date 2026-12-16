# StreamRUA Bench 证据回放 · Offline evidence viewer

v0.3 直接运行 `./run.sh bench view "$episode" --single-file new.html` 可查看已验证的数值动作回合。交互式输入不会导出。下文涉及标签和分阶段技能的例子属于旧版。三场实测的[同步回放](showcase/StreamRUA-Sync.html?raw=1)可直接下载。

用 [bench_view.py](../../tools/bench_view.py) 对照仿真录像、模型输入、规划输出和实际动作。查看器默认用中文，右上角可切换到 English。只需 Python 3.10+ 标准库和能播放录制视频的浏览器。回放时无需模型、仿真器、GPU 或网络服务。

## 本机预览

在包含 `tools/` 的源码目录运行。把每个参数换成一个完整的回合目录，顺序就是页面上的展示顺序。可只传一个回合。

```bash
python3 tools/bench_view.py "$episode1" "$episode2" --port 0
```

在本机浏览器打开终端打印的地址。服务只绑定 `127.0.0.1`，端口 0 表示自动选空闲端口。按 Ctrl+C 退出。服务只向浏览器提供内存中生成的页面、字体样式和已选媒体，支持视频字节范围请求。脚本不会扫描相邻目录或回写记录。若有 `hashes.json`，会核对读取文件的摘要。

## 导出一个离线 HTML

在记录目录之外选择一个新的 `.html` 文件名。下面的命令将两个回合按参数顺序合并，也可以只传一个回合或继续添加回合。

```bash
python3 tools/bench_view.py "$episode1" "$episode2" --single-file replay.html
```

用 Chromium 直接打开 `replay.html`，复制时只需要这一个文件。页面内含脚本、样式、字体及其许可、计时数据、相机视频和模型输入图。内容安全策略（CSP）按 SHA-256 校验页面脚本及样式，禁止网络连接。浏览器只为当前回合创建视频 Blob 地址，切换回合时释放上一个地址。嵌入的二进制媒体经 Base64 编码，体积约增加三分之一。大量长视频可选用下方的目录导出。

## 导出静态图库目录

选择一个尚不存在且位于记录目录之外的目标目录。更新查看器后，要重新导出才能在图库中看到新版页面。

```bash
python3 tools/bench_view.py "$episode1" "$episode2" --export "$new_gallery"
```

复制整个输出目录，直接用 Chromium 打开其中的 `index.html`。保留同级的 `fonts.css` 与 `media/`。源码中的 [viewer.html](viewer.html) 是模板，脚本在生成时填入数据和本地字体链接。

两种导出都拒绝覆盖已有目标。`--single-file`、`--export` 和 `--port` 每次只能指定一种。导出仅保留展示所需的摘要、计时、逐段执行信息、受限动作文本、录像和模型输入图。脚本请求保留与场景匹配的指令和预定义回指。网页输入仅保留与内置任务短句完全一致的原文，其余自由文本隐藏。原始日志、运行目录、会话标识和模型路径不会被复制。请使用可信的记录，分享前检查任务描述、指令和画面中的内容。媒体中的可见文字不会被遮盖。

## 对照一次改口

1. 点“跳到改口”或选择指令版本。模型输入随请求送达切换。中文界面默认展示原文，已收录的指令可点“看译文”或“看英文”。英文界面下，已翻译的中文指令可点 **Original** 查看原文。预期字母缺失时显示横线。“标签互换”表示记录启用了 `swap_labels`。
2. 比较“请求”和“控制”色带。改口发生在标注步完成后，该步的画面仍对应刚执行的动作。点击色带或按左右方向键逐步检查。对照“原始输出”和实际执行步数，可以找出被取消的计划、保持步与接管时刻。
3. 点击响应时间表中的数值定位画面。视频倍速按仿真步频计算，墙钟毫秒从各次请求送达起算。横线表示没有观测到对应事件。旧记录按当前口径补算计时，保留原评分。

| 指标 | 如何读取 |
| --- | --- |
| 首段、首行 | 规划输出第一段增量和第一条有效动作行的接收时刻。画面定位到处理事件时最近完成的步。 |
| 接管 | 新版本实际拥有控制权的第一步开始。 |
| 首次接近 | 该版本执行 `APPROACH` 时，到所选目标的距离首次比上一步缩短超过 0.1 毫米，计至该步结束。 |
| 确认转向 | 目标变更后，连续两步均符合上述接近条件，且每一步的旧目标距离平方减去新目标距离平方都增大。计至第二步结束。 |
| 接管前移动 | 规划推理期间、接管前完整执行的接近步中，末端位移超过 0.01 毫米的步数。 |

## 两段动作与复核

查看器自动读取 `config.json` 的布尔字段 `staged`。在“两段动作”回合里，第一段只返回 `APPROACH` 和 `END`。接管后再次取图，第二段复核目标并返回该场景余下的动作，例如 `GRASP`、`LIFT` 和 `END`。每个 `END` 只结束本段输出。两段分别列出原始动作、丢弃状态和实际执行步数。旧记录沿用整段规划，复核时的 `CHECK` 可在“原始输出”中查看。

在响应时间表中点“复核取图”回到第二次观测，再点“复核首行”查看收到后续首条动作时的画面。点具体动作行可以跳到首次执行该动作的步。复核首行接收时间和推理结束时间均从该版本指令送达起算。复核期间移动只计算完整落在第二段推理窗口内、请求与控制版本均匹配、末端位移超过 0.01 毫米的接近步。该窗口持续到推理结束，可能晚于首行接收时刻。

## 模型与环境

页面优先读取工作进程记录的模型，再查回合摘要和配置。仅展示可识别的公开名称。例如 `internvl3_5-2b-hf` 对应 InternVL3_5-2B-HF，`qwen3-vl-2b` 对应 Qwen3-VL-2B-Instruct，`qwen3.5-0.8b` 和 `qwen-0.8b` 均对应 Qwen3.5-0.8B。Fast-RUA 的 27B-RL、27B-SFT、27B-Real 和 Qwen4-35B-A3B-SFT 分开展示。仅有 `27b` 时保留尺寸，训练版本留空。

环境类型取自记录中的 `native`。RoboDojo 原生 Isaac Sim 与 MuJoCo 移植版分别标注。请在页面底部核对任务范围、脚本辅助、真值使用和评分说明。原生版若调整了奖励目标，成功标志对应调整后的目标。原生环境在首次成功抬升时提前结束的记录无法证明额外保持时长。自定义改口结果仅适用于该回合。

## English quick guide

Run the preview command above from the source root with one or more completed episode directories. Open the printed loopback address and select **English**. Use `--single-file replay.html` to create one self-contained file you can open directly in Chromium. For `--export`, keep the whole folder together and open its `index.html`. Both modes require a fresh destination. Review text and visible camera content before sharing.

Select **Go to edit** and compare the request and owner tracks with the plan and executed steps. Playback follows simulation time. Timing cells show wall time since request receipt and seek to the corresponding frame. Read the scope and assistance notes before interpreting a result. A native simulation can use a custom goal and reward condition.

In **Staged actions**, the model first issues an approach, then uses a new image to review the target and issue the remaining actions. Compare **Follow-up line** with the executed range of the grasp. The moving step count covers the entire follow-up inference window, including any steps after the first line arrived.
