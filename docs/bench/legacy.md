# v0.2 历史技能基线 · Label-based controllers

**仅供旧版对照。** 模型选择目标，预写技能驱动抓取。当前默认入口使用[模型直接输出动作](actions.md)。

给机械臂看真实仿真画面，先让它接近一个物体，运动中改口，再检查改抓的物体有没有真的被抬起来。一个回合只重置一次。模型必须自己从看图得到的候选字母中选目标，输出符合任务约定的动作。脚本负责相机标记、轨迹、逆运动学和夹爪控制。这里测的是**文本改口和控制交接**。所有实验均在仿真中进行，成绩仅适用于自定义任务。

**[五场实测离线文件](showcase/StreamRUA.html) · [Quick start in English](#quick-start-in-english) · [本次实测与局限](results.md) · [本地权重](hf.md) · [原生 RoboDojo](native.md) · [回放说明](viewer.md)**

## 最短路径

从包含 `run.sh` 的源码根目录开始。推荐 Linux、Bash、Python 3.10+ 和 uv。先选一个环境，按对应说明装依赖。RoboTwin 版物理和渲染都可以使用 CPU。调用 Astra 需要本机已有可用的 Codex CLI 登录和目标模型权限。它会发送标注的仿真图像和提示词，可能产生费用。使用本地权重可以离线推理。

```bash
./run.sh bench setup robotwin
./run.sh bench run robotwin --policy skills --model astra --case switch --trigger-mm 12 --staged
./run.sh bench live robotwin --policy skills --model astra --port 0 --expect B --staged
```

首条命令准备依赖。第二条会先接近绿色方块，机械臂到绿色目标的距离缩短 12 毫米后，自动要求改拿红色方块。第三条会打印本机网页地址。打开后选绿色方块，等机械臂动起来，再输入“别拿绿色了，改为拿起红色方块”。抓取开始后目标锁定，停止按钮仍然可用。网页只监听回环地址，请保管带随机路径的完整地址。远程机器可在终端用 SSH 转发它打印的端口，保持两端端口一致。

省略 `--port` 可直接在终端改口，默认自动发出第一条指令。可用 `--first` 指定初始文本。输入 `/stop` 终止回合。网页未指定 `--first` 时等待手工发出第一条指令。`--expect B` 只给评分器使用，模型看不到它。自由输入时若省略预期目标，最终 `passed` 为 `null`，物理结果及所选目标仍单独记录。

## 切换模型与场景

| 场景名 | 物理环境及本次任务 | 辅助信息 |
| --- | --- | --- |
| [libero](libero.md) | 原生 LIBERO / MuJoCo，牛奶和橙汁二选一，入篮 | 首帧 RGB-D 定位，脚本执行搬运，具名物体状态用于评分 |
| [robotwin](robotwin.md) | RoboTwin 2.0 原生 `stack_blocks_two` 场景，SAPIEN / PhysX。改为抓起指定单块 | 简化机械臂视觉，校准相机，仿真位姿、脚本轨迹和 IK |
| [robodojo](robodojo.md) | 默认 MuJoCo 移植版，洗发水瓶与玩具车二选一 | 源自官方布局、物体和 X5 机械臂资产，碰撞和夹持重建 |
| [robodojo --backend isaac](native.md) | 原生 RoboDojo / Isaac Sim 5.1，`general_pickup`，布局 0/3 | 固定相机标记、物体及机械臂位姿、脚本 IK。选瓶子时切换内存中的奖励标签 |

```bash
./run.sh bench setup libero
./run.sh bench setup robodojo
./run.sh bench setup hf
./run.sh bench models available
./run.sh bench models download 4b
./run.sh bench models check 4b
./run.sh bench run libero --policy skills --model 4b --case reverse --trigger-mm 12 --timeout 600 --budget 20000
```

只需安装要用的场景和模型。模型别名 `astra` 对应 `gpt-6.3-astra`，使用独立的临时会话。HF 模型默认在 CPU 上运行。如有独占空闲的受支持 GPU，可加 `--device` 和物理卡号。推理进程会重新检查资源，原生渲染卡须另行分配。不要把 27B 或 35B 的完整权重装到单张 24 GB 卡上。大模型的内存与等待成本见[本地模型说明](hf.md)。

| 系列 | 模型别名 |
| --- | --- |
| Fast-RUA 机器人模型 | `4b`、`9b`、`27b-sft`、`27b-rl`、`27b-real`、`35b` |
| 通用开源视觉模型 | `qwen3.5-0.8b`、`qwen3.5-2b`、`qwen3-vl-2b`、`internvl3.5-2b`、`smolvlm-500m` |
| 其他服务 | [兼容流式接口](sse.md)，显式传 `--provider chat` 或 `--provider responses` 与模型 ID |

Fast-RUA-4B-SFT 以 Qwen3.5-4B 为底座。直接选 `qwen3-vl-2b` 会加载通用视觉模型。每个回合只使用选定的一个模型，新的图像请求由同一个推理服务接收。

## 用一份配置复现实验

先用 `--dry-run` 核对命令，去掉参数才会执行。每个计划顺序运行，默认对每个完整回合重算事件、解码视频并启动全新的物理重放。即使上一项失败也会保留记录并尝试下一项。用 `--skip-replay` 只跳过新物理重放。

```bash
./run.sh bench suite experiments/bench/staged.json --dry-run
./run.sh bench suite experiments/bench/astra.json --dry-run
./run.sh bench suite experiments/bench/isaac.json --dry-run
```

| 计划 | 覆盖范围 |
| --- | --- |
| [astra.json](../../experiments/bench/astra.json) | RoboTwin、RoboDojo 移植版和 LIBERO，各四种场景内对照 |
| [relabel.json](../../experiments/bench/relabel.json) | 上述三种场景交换图上的 A 和 B，保留物体与指令 |
| [staged.json](../../experiments/bench/staged.json) | 上述三个场景先接近，再看图发后续动作 |
| [isaac.json](../../experiments/bench/isaac.json) | 原生 RoboDojo，四项对照和换标。先[启动服务](native.md) |
| [isaac_staged.json](../../experiments/bench/isaac_staged.json) | 原生分阶段单次和连续改口 |
| [local.json](../../experiments/bench/local.json) | 可编辑的十种本地模型样例，默认 CPU，含大内存任务 |
| [isaac_local.json](../../experiments/bench/isaac_local.json) | 原生环境的两种本地模型试验，CPU 可能触发等待 |

`switch` 走 A→B，`reverse` 走 B→A，`rapid` 走 A→B→A→B，`straight` 只给初始指令，`recall` 最后用“最开始那个”回指第一条。默认字母取环境提供的前两个，可用 `--pair B A` 交换任务顺序。`--swap-labels` 改图上的对应关系。改口触发看实测的接近距离，连续改口的追加两条用 `--gap` 指定间隔步数。

## 怎么确认真的在流式执行

1. 每条请求关联新的版本、当前画面和最多三条之前的指令与已开始动作。先取消已有推理，迟到的输出只记入日志。上一版已经开始的接近动作可以继续到安全的上方等待点。新请求生效后，上一版没有权限开始抓取。
2. [解析器](../../streamrua/bench/protocol.py)逐段拼接模型文本。收到合法的完整 `APPROACH B` 行即可从当前位姿接手。缺动作、乱序、跨行换目标和缺少 `END` 都会失败。脚本限定可选动作和顺序，目标由模型填入。
3. 默认第一轮给完整动作，接近开始后用新画面独立复核 `CHECK B`。加 `--staged` 时，第一轮只产生 `APPROACH B` 和 `END`，接管后才采第二张图，请求其余动作。两个请求都必须给出同一个目标。只有完整计划和复核通过，才允许抓取。显式的 `--no-review` 可用于高成本模型单次推理，不能与 `--staged` 合用。
4. [审计器](../../streamrua/bench/audit.py)重建模型输出、动作归属、延迟与评分。新改口回合要求最终请求推理期间、接管之前至少有一个完整的运动步，实际换目标还要求确认转向。分阶段模式额外要求第二次推理期间机械臂有实际接近运动。是否在同一请求的最后一段文本到达之前就开始执行，用 `started_before_last_delta` 单列。流式服务也可能合并发送多个动作。

| 记录字段 | 相对控制器收到该版本请求的墙钟时间 |
| --- | --- |
| `first_delta_ms` | 收到首段非空模型文本 |
| `first_line_ms` | 第一条合法动作行所需文本全部到达 |
| `validation_ms` | 控制线程完成首行动作校验 |
| `control_ms` | 新版本获得控制权，第一步开始执行 |
| `closer_ms` | 末端首次比上一步更靠近新目标超过 0.1 毫米 |
| `turn_ms` | 连续两步都满足接近条件且朝新旧目标连线的新目标一端移动，计至第二步结束 |

网页排队时间单列为 `input_queue_ms`。分阶段的 `followup_moving_ticks` 统计后续推理期间的完整接近步，要求每步实际位移超过 0.01 毫米。没有测到的事件记为 `null`。视频按仿真时间播放，等候步数、实际墙钟时间和保留原生动作预算的暂停时间另记。

## 检查记录

运行结束会打印新目录。下方变量分别代表完整回合、失败回合、换标样本和未创建的导出路径。可使用绝对路径。每次运行使用新目录，原始证据保留在本地。

```bash
./run.sh bench verify "$episode" --video
./run.sh bench verify "$failed" --integrity-only
./run.sh bench replay robotwin "$episode"
./run.sh bench compare "$standard" "$swapped"
./run.sh bench view "$episode" --port 0
./run.sh bench view "$episode" --export "$new_folder"
./run.sh bench view "$episode" "$swapped" --single-file examples.html
```

`config.json`、`environment.json` 和 `model.json` 记录设置与模型身份。`qNN/input.png` 和 `input.json` 保存实际送出的图文，`events.jsonl` 包含增量、取消和交接，`steps.jsonl` 记录每步动作、位姿与图像摘要。`camera.mp4`、首尾帧、`summary.json`、`source.tar.gz`、`hashes.json` 用于复查。失败回合可能只有部分证据，摘要校验只能确认文件未变。重放成功只代表记录可复现。分享前请检查路径、提示词、相机内容与日志。

## Quick start in English

From the source root, run `./run.sh bench setup robotwin` once. With an
authenticated Codex CLI and access to Astra, try
`./run.sh bench run robotwin --policy skills --model astra --trigger-mm 12 --staged`.
For manual edits replace `run` with `live` and add `--port 0`. Use the printed
loopback URL. Change the instruction while the arm is approaching. Once grasp
starts, only stop is accepted.

Use the scene links above for native LIBERO, RoboTwin, native RoboDojo and its
separate CPU port. See the [model inventory](hf.md), [native worker](native.md),
[recorded results](results.md) and [offline viewer](viewer.md). All tasks are
custom simulation checks. Image markers, scripted motion, contact criteria,
ground-truth assistance and camera limitations differ by environment. The
model selects the target under a constrained grammar. A new physics replay
executes stored actions without asking the model to reproduce its decisions.
