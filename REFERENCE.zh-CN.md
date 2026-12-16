# Skydive StreamRUA

[English](REFERENCE.md) · [四卡交接慢放](docs/media/camera-decisions.mp4) · [39 秒实速全程](docs/media/camera-fleet.mp4) · [RGB-D 运行指南](docs/CAMERA.zh-CN.md) · [49 秒无声决策慢放](docs/media/decisions.mp4) · [14 秒实速](docs/media/four-D02.mp4) · [本地运行指南](docs/guide.html) · [测量方法](docs/MEASUREMENTS.zh-CN.md) · [逐次记录](docs/data/attempts.md)

**机械臂已经举起橙汁，你忽然想喝牛奶。** Fast-RUA 一边控制机械臂运动，一边写出放回、松爪、再抓取和送入篮子的动作。上一次改口还在推理时，你还可以再改。

[![实速回放，机械臂放回橙汁后去拿牛奶](docs/media/handoff.webp)](docs/media/streamrua.mp4)

**v0.1 本地候选** · LIBERO 和 MuJoCo 中的一张桌子、一台 Panda 机械臂和两盒饮料。固定 Fast-RUA-4B-SFT，免训练。参考模式在四张 RTX 4090 上各运行一个副本。支持多轮中文文字和可选本地语音转写。[9B 与 35B 适配实验](experiments/models/README.md) 单独列出。

## 目标位置怎么来的？

| 运行方式 | Fast-RUA 做什么 | 系统提供什么 |
| --- | --- | --- |
| [RGB-D 相机实验](docs/CAMERA.zh-CN.md) | 从对话和图像选出物品与目的地，生成移动和开合爪指令，用新画面复核目标。 | 标定相机、初始深度图分区、夹持估计和工具示例。控制器由深度计算 XY，跟踪每条动作。物体位姿和接触真值留到独立重放评分。 |
| [v0.1 参考实验](docs/PROTOCOL.md) | 看图选盒，写笛卡尔路点和夹爪命令，复核新画面。 | 用真值定位的特写、物体坐标、接触状态、任务模板和标定高度。 |

两组都使用真实 MuJoCo 轨迹、20 Hz 控制循环和原始模型权重。十个参考演示共用固定布局，定位实验另测了不同的初始摆位。结果只反映这张仿真桌上的自定义目标，未测试实体硬件或完整 LIBERO 基准。

**想看模型究竟读到了什么？** [52 秒无声慢放](docs/media/camera-decisions.mp4)把仿真放在左边，四个副本的输入输出放在右边。底部上行跟踪最新要求，下行显示实际执行的动作。32.5 秒时，GPU 7 收到的计划是 `BACK D, SEND G A`，它已经写出 `MOVE D 270`。到 36.2 秒，机械臂才从蓝色 v2 切到绿色 v4。两个画面对应的实测间隔约 2.4 毫秒。末段搬运为 4 倍速。

**四张卡，一只机械臂。** [四轮对话实录](docs/media/camera-fleet.mp4)里，两张卡在复核牛奶的目标，第三张在处理“放回原处”，第四张已收到“最开始要的那盒”。每张卡独立运行一个 Fast-RUA 9B。[第 413 步](http://127.0.0.1:8080/camera.html?lang=zh#relay/peak)落在四路推理重叠的 53.68 毫秒内，机械臂仍执行 v2。最后一次改口 902 毫秒后，[v4 在第 428 步接手](http://127.0.0.1:8080/camera.html?lang=zh#relay/19)。v3 一步都没执行。牛奶放回，橙汁入篮。[短片](docs/media/camera-focus.mp4)在九个时刻定格，方便读清输入输出。[另一段四卡实录](http://127.0.0.1:8080/camera.html?lang=zh#parallel/peak)由三个 9B 决策和复核，一个 4B 写动作。

**半秒内两次改口。** [9B 单卡实速录像](docs/media/camera-live.mp4)中，用户先说“换成牛奶”，随后要求把手里的橙汁放回原处。牛奶动作只生成七个词元就被截断，最后一次改口 615 毫秒后，新动作接手。可查看[每次请求的完整输入](http://127.0.0.1:8080/camera.html?lang=zh#rapid/4)和[30 次单卡延迟试验](http://127.0.0.1:8080/camera.html?lang=zh#performance)，其中包括未交接和复核出错的记录。这里的结果与四卡对照分开统计。

**仿真真值辅助基线**　D01–D10 全程用真值。每次复核都会用仿真物体位置裁图。程序根据模型选的编号和夹持情况生成英文任务，附上物体位置。已录 45 段动作中的 268 条 `G` 全部使用输入里出现的 XY 和系统指定的六种高度之一。其中 166 条实际参与控制，其余被替换或丢弃。[查看第一次改拿牛奶的完整输入](http://127.0.0.1:8080/four.html?lang=zh#D02/7)。

## 先看录像

在本地仓库根目录使用 Bash 和 Python 3.10 以上版本运行

```bash
./run.sh preview
```

打开[中文网页](http://127.0.0.1:8080/reference.html?lang=zh)。预览不需要安装 Python 依赖、模型或 GPU。交互演示使用实测墙钟时间，三种改口对照和六个[摆位测试](http://127.0.0.1:8080/reference.html?lang=zh#layouts)用仿真时间。首页短片标注了不同回合的剪辑点，三部长片各自只重置一次场景。

- [跟随四卡流水线逐步看](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#410)。点时间轴上的色块看正在计算的输入，点 GPU 看该行最近的输入输出。可展开固定示例、原始图像和提交给 MuJoCo 的七维控制量。
- [调换最初两句，保持最后两句不变](http://127.0.0.1:8080/choices.html?lang=zh#original/7)。两次“最开始要的那盒”指向不同物品。还可以重新打乱图像编号。
- [比较单卡与四卡](http://127.0.0.1:8080/camera.html?lang=zh#performance)。分开查看指令入队、生成首行和接手时间，以及独立规划、加速解码的代价。
- [选中任意一张卡](http://127.0.0.1:8080/camera.html?lang=zh#relay/peak)，查看那次推理的相机图、完整提示词、输出和词元。大画面是当前机械臂，小图是这次请求真正使用的画面，两者可能有时间差。
- [看单卡 9B 相机实验](http://127.0.0.1:8080/camera.html?lang=zh#rapid/4)。从[再次改口](http://127.0.0.1:8080/camera.html?lang=zh#rapid/6)到[旧输出被截断](http://127.0.0.1:8080/camera.html?lang=zh#rapid/7)，再到[第 169 步](http://127.0.0.1:8080/camera.html?lang=zh#rapid/9)。也可以看[9B 决策、4B 执行](http://127.0.0.1:8080/camera.html?lang=zh#swap/3)的仿真步进版和[同图同问的模型回答](http://127.0.0.1:8080/camera.html?lang=zh#models)。
- [在用户改口时暂停](http://127.0.0.1:8080/four.html?lang=zh&pause=1#D02/cue/6)，查看[程序如何生成英文任务](http://127.0.0.1:8080/four.html?lang=zh#D02/cue/7)和[第 42 步控制权交接](http://127.0.0.1:8080/four.html?lang=zh#D02/step/42)。点右侧四个副本中的任一行，核对原始输入、回答和七维控制量。也可以看[一次未能确认的复核](http://127.0.0.1:8080/four.html?lang=zh#D05/42)。
- [看中文讲解片](http://127.0.0.1:8080/inside.html?lang=zh)，直接跳到[三张输入图](http://127.0.0.1:8080/inside.html?lang=zh#b)、[四卡分工](http://127.0.0.1:8080/inside.html?lang=zh#c)、[模型收到的坐标](http://127.0.0.1:8080/inside.html?lang=zh#e)或[新动作接手](http://127.0.0.1:8080/inside.html?lang=zh#g)。下方可跟随影片切换请求，也可以固定一条提示词仔细看。支持在 CPU 上[重建讲解片](tools/inside/README.md)。
- [拖动六轨时钟](http://127.0.0.1:8080/inside.html?lang=zh#time/D05/448543)。在模型刚写完首行时按 **+1**，同一个路点从 v1 第 4 行交给 v2 第 1 行。也可直接看[连续改口时第二版被丢弃的瞬间](http://127.0.0.1:8080/inside.html?lang=zh#time/D08/664311)。
- 点第二条指令停在改口处，再切换**展示视角**和**模型视角**。前者用相同物理状态换机位和灯光重绘，后者播放原始 `agentview` 相机录像。两者停在同一步。模型每次还会看到两张特写。
- [看持物换物的三张输入图、完整提示词与模型逐行输出](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1)，跳到[第 187 步松爪](http://127.0.0.1:8080/reference.html?lang=zh#step/D05/187)或[第 308 步再抓取](http://127.0.0.1:8080/reference.html?lang=zh#step/D05/308)。
- [逐步看机械臂转向](http://127.0.0.1:8080/reference.html?lang=zh#action/D01/1/1/55)。点**完整精度**，选中滑块按 →。第 56 步目标已换，夹爪仍保留向前的速度。再看[松爪的第一步](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/187)，对照 Fast-RUA 原文、送入 `env.step` 的七个数值和实测接触。
- **[一次抓取，三种改口](http://127.0.0.1:8080/reference.html?lang=zh#branch/juice/141)**。点“同步播放”，并排看橙汁入篮、原地放回、换拿牛奶。再试[手里是牛奶](http://127.0.0.1:8080/reference.html?lang=zh#branch/milk/143)。六次独立运行均重新推理，两组各自从相同的画面与位姿改口。影片按仿真时间播放，展开即可看 CPU 耗时。
- [交换两张特写](http://127.0.0.1:8080/reference.html?lang=zh#layout/2/reversed/6)，对照被选纸盒和篮子的 XY 坐标与模型生成的第 1、6 行。点击行号可跳到该路点开始执行的物理步。
- [对照 4B、9B 和 35B](experiments/models/README.md)。每个模型在 CPU 上分别完成 12 次独立推理和仿真，三个模型都在全部 12 个回合中将牛奶稳定放进篮子。
- [逐步查看 9B 的交接](http://127.0.0.1:8080/gpu.html?lang=zh#event9/D05/143)或[直接播放 MP4](docs/media/gpu-event9-D05.mp4)。第 143 步只生成了 124 个动作 token 中的前 13 个，首个路点已经接手。
- [查看 35B 第 146 步的输入输出](http://127.0.0.1:8080/gpu.html?lang=zh#event35/D05/146)或[直接播放 MP4](docs/media/gpu-event35-D05.mp4)。这个实验由四张卡共同运行一个 Qwen4 模型，D01、D05 和 D08 各成功一次。
- [对齐一次改口](http://127.0.0.1:8080/reference.html?lang=zh#trial/D10/1)，比较四种调度。每个圆点对应一次真实控制步的开始时刻。[D08 第 2 组](http://127.0.0.1:8080/reference.html?lang=zh#trial/D08/2)保留了一次并发时序检查失败。
- [打开逐次记录](http://127.0.0.1:8080/runs.html?lang=zh)，查阅失败原因和影片使用的原始回合编号。

若程序在远端机器上运行，可在自己电脑的终端转发两个端口，再打开上面的本机地址。

```bash
ssh -N -L 8080:127.0.0.1:8080 -L 8765:127.0.0.1:8765 user@host
```

## 机械臂由谁控制

**模型会收到坐标。** [D05 第二条指令](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/187)是“把橙汁放回原处，改把牛奶放进篮子。” Fast-RUA 看过全景和两张特写后选了 `1`。程序把这个选择转成换物任务，给出夹爪位置 `[149, 30, 213]`、纸盒 2 原位 `[150, 30]`、纸盒 1 位置 `[-125, -239]` 和篮子位置 `[-1, 263]`，单位毫米。[系统提示词](streamrua/program.py)要求照抄 XY，指定六种高度，还给了换物示例。这里验证的是仿真真值辅助下的动作生成，无法据此判断模型能否独立从图像估算三维坐标。

在 [D05](docs/media/D05.mp4) 中，系统在第 130 步之后收到第二条指令。旧计划沿已批准的轨迹继续 9 步。Fast-RUA 选中另一盒饮料，开始生成下方程序。**收件 471 毫秒后**，第 140 步开始执行第一个完整路点，此时模型还在生成后面的动作。

```text
G 150 30 286
G 150 30 98
O
G 150 30 300
G -125 -239 237
G -125 -239 100
C
G -125 -239 286
G -1 263 286
G -1 263 115
O
G -1 263 300
E
```

第一轮推理读场景全图、两张由仿真器定位的特写、当前指令和已有上下文，对受限候选打分。第二轮把匿名位置、所选目标、标定高度和另一个布局中的四个例子交给同一份权重。模型逐行写出 `G` 移动、`O` 开爪、`C` 闭爪、`E` 结束。[解析器](streamrua/program.py) 只接受这套语法。[控制器](streamrua/arm.py) 可以拒绝指令、设置容差并插值到指定路点。模型文本不会作为 Python 代码执行。显式暂停、恢复与询问有各自的控制逻辑。

使用原版 Transformers 解码器对 19 段记录重新推理，**49/49 次视觉选择一致，45 段动作输出的 3,689/3,689 个 token 逐个相同**。已淘汰的回复和重试也在其中。每次生成到当时保存的长度，取消过的回复只核对已生成部分。[输入与输出](docs/data/decisions.json) · [逐 token 对照](docs/data/stock.json) · [早期仅由模型选择目标的版本](docs/data/history/tools/README.md)

在[离线输入实验](http://127.0.0.1:8080/reference.html?lang=zh#probe)里，交换两张特写后，4B 在三组任务中都随图改变了候选编号。把三处 XY 测量值同时改掉，模型生成的 9 个路点随之改变，开合指令和高度保持不变。这部分使用 CPU 和 FP32，未向仿真器发送动作。[原始输出](docs/data/probes/attribution.json)

另做了[六组随机摆位](http://127.0.0.1:8080/reference.html?lang=zh#layouts)，实际执行同一句“把牛奶放进篮子里”。换种子后，4B 随测量值改变抓取和放置坐标。每个种子交换特写与对应测量值的顺序再跑一次。**12 次均抓起牛奶并稳定入篮**，每对的候选编号由 1 变为 2，控制量和物理状态逐步一致。这里先在 CPU 上生成完整程序，再按 20 Hz 仿真时间执行，单独检验坐标和操控。[12 次输出](docs/data/layouts.json) · [实验代码](tools/layouts.py)

**从控制步追到生成 token。** 在仓库根目录执行 `./run.sh trace D05 187`，只需 Python 3.10 以上版本。第 29 次推理的第三行是 `O` 和换行，token 编号为 `[46, 198]`。第七维控制量是 −1，两侧指垫仍在接触纸盒。可对照第 201 步，或运行 `./run.sh trace` 对照[原版解码记录](docs/data/stock.json)核查全部 19 段录像。[核查范围](docs/PROTOCOL.md)。

## 机械臂怎样接住改口

![持续观察、四个模型副本、动作检查与单线程仿真](docs/architecture.zh.svg)

| 机制 | 实际工作方式 |
| --- | --- |
| 持续多模态输入 | 每个物理步保存一份相机快照。运动时从新画面发起视觉复核。D05 相机 20.01 Hz，模型视觉调用 3.73 Hz，不同画面复核 3.64 Hz。抓持复核出现矛盾时需重新确认。 |
| 低延迟推理 | 两个预热副本交错看新帧，另两个处理用户改口。[常驻池](streamrua/pool.py) 让新指令优先，合并积压的画面。CUDA Graph 加速部分视觉、循环状态计算与解码。 |
| 流式动作下发 | 每生成一行完整指令就解析并发送。首个合规路点可在整段生成结束前接手。只有目标编号或半行坐标时，机械臂仍按原计划运动。 |
| 跨请求前缀复用 | 动作解码器复用固定指令中的 512 个 token，以及注意力 KV、卷积状态和循环状态。变化的测量值重新计算，图像逐次更新。在 [9 组相同输入](docs/data/probes/motion-prefix.json) 上，首个完整路点的生成中位数从 270.7 降至 215.7 毫秒。 |

普通改口只更新请求版本。旧版本可使用的指令冻结在收件时已经到达的部分，机械臂继续当前可逆运动。[交接逻辑](streamrua/runtime.py) 在控制步边界检查时效、版本、几何条件和抓持状态。[五次多项式接续](streamrua/motion.py) 从实测位姿、速度和加速度开始。交接以后的控制步只属于新版本。显式暂停优先。新动作就绪前若耗尽可逆余量，系统受控停止并把该次普通改口判为失败。[时序、限制与对照](docs/MEASUREMENTS.zh-CN.md)

## 十个案例和三部长片

下表链接直接打开 MP4。用相同编号运行 `./run.sh replay` 可重算物理过程，运行 `./run.sh` 则发起新的模型推理。D10 影片展示一组对齐的结果，完整实验用 `compare` 运行。

| 案例 | 如何改口 | 核验重点 |
| --- | --- | --- |
| [D01](docs/media/D01.mp4) | 橙汁 → 牛奶 | 等新结果时，机械臂仍沿旧轨迹前进。 |
| [D02](docs/media/D02.mp4) | 橙汁 → 牛奶 → 橙汁 | 两次实际转向，只有橙汁入篮。 |
| [D03](docs/media/D03.mp4) | 暂停后恢复 | 显式暂停稳定 20 步，之后只抓取一次。 |
| [D04](docs/media/D04.mp4) | 把手中的牛奶放回原位 | 一直夹持，到桌面支撑后才松爪。 |
| [D05](docs/media/D05.mp4) | 抓起橙汁后换牛奶 | 先放回橙汁，松爪，再抓牛奶。 |
| [D06](docs/media/D06.mp4) | 先问有哪些饮料 | 等到回答后才抓取。 |
| [D07](docs/media/D07.mp4) | 文字 → 普通话语音 | 仅提交一次识别定稿。 |
| [D08](docs/media/D08.mp4) | 上一次改口还没完成又改 | 测试程序故意晚交付 v2，执行版本从 v1 直接到 v3。 |
| [D09](docs/media/D09.mp4) | 一次回复人为延后 1 秒 | 沿批准的路线继续运动，回复过期后用新图重试。 |
| [D10](docs/media/D10.mp4) | 同机四种调度 | 各模式按同一改口的收件时刻对齐。 |
| [story](docs/media/story.mp4) | 早餐店的最后一单 · 37.9 秒 | 八次输入，含连续改口、询问、暂停、语音以及持牛奶时两次修订。 |
| [inspection](docs/media/inspection.mp4) | 两盒验货，原位退回 · 27.1 秒 | 两盒都举起检查，中途暂停恢复，最终都放回桌面。 |
| [boomerang](docs/media/boomerang.mp4) | 回旋订单 · 37.1 秒 | 两次持物换单，抓取三次，最后仍然要橙汁。 |

[案例配置](cases.json) 供外部输入触发器与验收程序读取。推理进程只接收当前请求、观察和已有上下文，无法读取案例编号、未来指令和预期答案。

## 实测结果

<!-- summary:start -->
同机 4 × RTX 4090，每个模式运行 20 组 D10 和 20 组 D08。下表为 D10，包含失败回合。单位为毫秒。

| 调度 | 通过 | 转向 p50 | 转向 p95 | 返回至交接 p95 | 步间隔 p95 | 最长步间隔 | 复核 Hz 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial-1` | 20/20 | 623.0 | 674.7 | 9.1 | 478.7 | 528.1 | 0.00 |
| `event-1` | 20/20 | 654.7 | 702.2 | 48.0 | 50.8 | 52.4 | 0.00 |
| `stream-1` | 20/20 | 688.4 | 735.9 | 54.8 | 51.0 | 74.2 | 2.12 |
| `stream-4` | 20/20 | 652.6 | 700.3 | 33.8 | 50.8 | 58.3 | 3.69 |

步间隔窗口从收件前一步到转向后第五步。串行会冻结仿真，因而单看转向时间无法反映运动连续性。浏览器呈现和全回合间隔另列。
<!-- summary:end -->

[本机网页实测](docs/MEASUREMENTS.zh-CN.md#浏览器里多久能看到转向)中，回车后 856 毫秒看到转向，松开虚拟麦克风按钮后 947 毫秒看到转向。这两次单独测量都包含 210 毫秒画面缓冲。另可查看 [322 毫秒内三次改口的回合](http://127.0.0.1:8080/reference.html?lang=zh#display/20261216-084838-live-stream-4-9mwe5mj7)。

[测量协议和失败统计](docs/MEASUREMENTS.zh-CN.md) · [逐次 CSV](docs/data/trials.csv) · [逐步时钟](docs/data/intervals.json.gz) · [完整统计量](docs/data/results.json)

## 安装并在 CPU 上重放

参考系统为 Ubuntu 22.04 x86-64。准备 Python 3、pip、wget、build-essential、linux-libc-dev、libllvm15、libgl1、libglib2.0-0 和 fonts-dejavu-core。如已有 uv 可跳过安装命令。安装脚本使用受管的 CPython 3.10.22、相互独立的锁定环境、指定版本的 LIBERO 和本地 Mesa。首次安装要联网下载依赖，无需训练数据集。

```bash
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
./run.sh setup sim
./run.sh doctor
./run.sh test
./run.sh replay D05 --all-frames
./run.sh playback
./run.sh branches --verify docs/data/branches.json
./run.sh layouts --verify docs/data/layouts.json
./run.sh decisions --verify docs/data --case D05 --version 2 --step 130
python3 tools/check_release.py
```

最后一条命令同时检查完整的四卡对照和现场文字、语音呈现结果。在 `acceptance.problems` 中列出未满足项，任一检查失败都会返回非零退出码。

重放从保存的控制序列重建仿真，核对状态与观察哈希。加 `--all-frames` 会逐帧核对每张相机图。精确像素受 CPU 和渲染环境影响，若有差异请保留失败记录并运行 `doctor`。[19 段轨迹](docs/data/traces/manifest.json) 含晚改口 `D01-late`、不中断 `straight` 与硬切 `cut`。

## 本地运行 Fast-RUA

需要兼容的 NVIDIA 驱动。请将允许设备改成分配给自己的卡号。启动器会多次采样空闲状态，按 UUID 绑定不同设备。四卡模式需要四张 RTX 4090。只有一张空闲卡时，自检用 `--gpus 1`，运行用 `--mode stream-1`。

```bash
export STREAMRUA_GPUS=0,1,2,3
./run.sh setup model
./run.sh weights --download
./run.sh doctor --model --gpus 4
./run.sh D05 --mode stream-4
./run.sh live --mode stream-4
```

预热完成后打开[实时控制台](http://127.0.0.1:8765/)。先从浏览器或终端发送第一行。夹爪抬起橙汁后发送第二行。想再改一次，可在牛奶被举起后发送第三行。

```text
把橙汁放进篮子里。
把橙汁放回原处，改把牛奶放进篮子。
把牛奶放回原处，改把橙汁放进篮子。
```

点击控制台底栏的模型名，展开[逐行指令与来源](docs/PROTOCOL.md)。高亮行跟随实际控制步，底栏指令跟随已显示的画面，二者分别标出步号。

正在放回时还可以改口。趁机械臂仍夹着纸盒，点**牛奶入篮**或**橙汁入篮**。悬停在按钮上可以看见它发送的完整文字，和手打指令一样交给 Fast-RUA 判断。遇到询问时可以直接说出饮料名称。[查看不同说法和未命中的记录](experiments/models/README.md#editing-an-instruction--换个说法)。

网页按 Esc、终端输入 `/pause` 可暂停，发送“请解除暂停，恢复之前的任务。”可恢复。服务只监听回环地址。每次启动运行一个回合，默认在预热后计时 120 秒，想留更多时间可加 `--timeout 240`。

勾选**偏好设置 → 显示版本与画面延迟**，可查看估算的画面年龄，以及从发送文字或松开麦克风到看到该版本首帧的耗时。两项的计时起点不同，[计时说明](docs/PROTOCOL.md#local-browser--本机浏览器)中有解释。

网页默认以控制步起点后 210 毫秒为画面发送目标。CPU 余量足够时，可试 `./run.sh live --mode stream-4 --display-ms 175` 缩短画面延迟。还可选 135 毫秒。两次 CPU 重放的画面年龄中位数降至 166–169 毫秒，最长呈现间隔为 99.8 毫秒。选更短的缓冲前，建议先在本机[对比两档设置](docs/MEASUREMENTS.zh-CN.md#实时画面延迟)。这项设置只影响显示。

- `./run.sh setup` 一次安装仿真与模型环境，语音单独安装。需更改默认的 `.local/` 目录时，在安装前设置 `STREAMRUA_HOME`。
- [权重清单](requirements/weights.json) 固定 10,350,019,328 字节的权重和处理器文件。重新执行下载命令可续传。已有相同模型时，把 `STREAMRUA_WEIGHTS` 设为对应目录，再运行 `./run.sh weights` 校验。另留足分块下载、运行环境与原始视频空间。
- `./run.sh reproduce D05` 会用一张空闲卡和原版模型实现，从影片对应的真实输入重新生成动作。去掉案例编号可复核全部输入。CPU 物理重放无需这一步。

### 可选本地语音

```bash
./run.sh setup voice
./run.sh doctor --voice
./run.sh D07
./run.sh live --voice
```

`doctor --voice` 把[合成普通话样本](assets/zh-correction-01.wav)分块送入独立的本地 Zipformer 进程，检查中间字幕、定稿和下一段静音。D07 和长片按原时长播放同一条样本，选片考虑了转写是否清楚。

本机控制台可以按住麦克风按钮，或聚焦该按钮后按住空格。看到**正在聆听**再说话，松开发送。录音时提交文字会取消这次录音。只有定稿可以请求动作。麦克风默认关闭，处理完即丢弃实时音频，文字和转写保留在本地日志里。浏览器测试用的是虚拟麦克风，实体麦克风仍待本机验证。

### 核验自己的运行

每次启动在 `runs/` 或 `STREAMRUA_RUNS` 下新建目录。把终端输出的回合目录赋给 `RUN`，把对照目录赋给 `COMPARISON`。保存所有失败证据，原始目录只留在本地。

```bash
./run.sh inspect "$RUN"
./run.sh verify "$RUN" --physics --all-frames
./run.sh compare --trials 20
./run.sh report "$COMPARISON" "$COMPARISON/report"
python3 tools/check_pairs.py "$COMPARISON/report"
```

等卡超时且进程已退出时，可以用 `./run.sh compare --resume "$COMPARISON"` 接续。程序会检查源码、Git 提交、设备和逐次记录，只追加尚未启动的回合。已结束的失败保留在原位置。若日志在回合中途截断，请保留该目录，另开新一组测量。

## 来源和发布状态

交互方式受 [OpenAI Skydive](https://openai.com/index/meet-skydive/) 和 [OpenSky](https://github.com/saadkamal/opensky) 启发。项目独立开发，使用 [Fast-RUA](https://github.com/roboterax/Fast-RUA)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 与 [MuJoCo](https://github.com/google-deepmind/mujoco)。无官方关联，也没有访问私有系统。

本地候选仍待作者确认自有代码许可与素材分发权限。自有代码建议采用 MIT，本说明不授予许可。参阅[第三方声明](THIRD_PARTY.md)、[引用信息](CITATION.cff)、[贡献指南](CONTRIBUTING.md)与 [CPU CI](.github/workflows/ci.yml)。
