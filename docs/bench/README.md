# StreamRUA Bench · v0.3

在真实物理仿真中，模型从图像和机器人反馈生成数值动作。机械臂伸向目标时可以修改指令。每一行执行记录都能对应回模型输出。

[三路同步离线回放](showcase/StreamRUA-Sync.html?raw=1) · [中文快速开始](../../README.zh-CN.md#运行演示) · [动作与原始回复](showcase/actions-evidence.json) · [实验记录](showcase/actions-controls.json)

[本版语音录制参数与复现命令](voice-settings.md) · [包含失败的逐次记录](showcase/voice-runs.json)

## 选择任务

| 场景 | 模型与动作 | 安装说明 |
| --- | --- | --- |
| LIBERO 牛奶入篮 | Fast-RUA 9B 的 `robot.goto` 和 `robot.gripper` | [Panda 和 MuJoCo](libero.md#cpu-setup-and-physical-tests) |
| RoboTwin 红方块抬升 | Astra 输出位置、手腕偏航、开度、时长 | [SAPIEN 和 PhysX](robotwin.md#cpu-installation-and-tests) |
| RoboDojo 玩具车抬升 | Astra 输出 X5 末端与夹爪动作 | [原生 Isaac Sim 5.1](native.md) · [独立 CPU 移植](robodojo.md#run-and-test) |

以下命令需要 Linux、Bash、uv 和已登录的 Codex CLI。打开最后一条命令打印的本地地址，按住麦克风说“拿起绿色方块”，松开发送。机械臂接近时再说“换成红色方块”。也可以使用按钮或键盘。音频在本地识别，转写文本和相机图由所选模型处理。

```bash
./run.sh setup voice
./run.sh bench setup robotwin
./run.sh bench live robotwin --model astra --voice --edit-seconds 11 --port 0 --expect B --timeout 150
```

新回合默认写入 `runs/v03`。第一个接近动作开始后，模型收到新画面，可以继续输出数值动作或要求重新观察。后续操作开始后锁定改口。`--expect` 仅用于最终评分。保留所有尝试，包括解析失败、物理失败和推理未与运动重叠的回合。

## 模型怎样控制机械臂

以首页的牛奶入篮为例，Fast-RUA 9B 看相机图、各个可见区域的深度测量、机械臂反馈和当前指令。收到改口后，它先输出 `robot.goto((0.476,-0.238,0.245), yaw=0, grip='open', speed=0.15)`。接近牛奶期间再看图，模型决定下降到 0.105 米、闭爪、抬高、转移和松手。每一行都能在[原始回复](showcase/actions-evidence.json)中找到。仿真器内部带名称的物体位姿只进入记录和评分，执行器不会从目标标签生成抓取轨迹。

LIBERO 解析 Fast-RUA 的字面量调用，支持 `goto`、`arc`、`gripper`、`wait` 和主相机 `look`。RoboTwin 与 RoboDojo 使用 `MOVE x y z yaw grip ticks`。位置为毫米，偏航角为度，夹爪开度为百分比，最后一项为控制步数。模型可以发出 `OBSERVE` 再看一帧。完整上游 Python 沙箱和分割工具不在这个协议里。

## 改口后多久接管

LIBERO 正片使用常驻 9B 模型。收到“换成牛奶”终稿后，会取消旧推理和待执行动作。首段文字在 0.671 秒时返回，第一条完整动作在 2.919 秒时返回，第 94 步接管时经过了 2.954 秒。转向在 3.079 秒时得到确认。全部计时从接受识别终稿开始。从改口开口到转向共 4.335 秒。

先按[部署步骤](../../README.zh-CN.md#模型部署与-api)启动 9B 服务，再在另一终端启动网页。先说“把橙汁放进篮子里”，再说“换成牛奶”。若改用 4B，请同时更换服务权重和客户端模型名。本版 4B、9B 的语音任务都采用带颜色测量的 `visual` 提示。

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench live libero --model 9b --provider chat --voice --port 0 --expect B --timeout 150
```

查看[实测矩阵和失败记录](actions.md#evidence)、[接口示例及鉴权](actions.md#api)和[动作格式与限制](actions.md#fast-rua-and-libero)。

## Quick start in English

- [Run a simulation, check the protocol and audit a recording](actions.md)
- [Serve a local model](actions.md#api) · [Model manifests](hf.md) · [External inference](sse.md)
- [Interactive evidence viewer](viewer.md) · [Compare the three recordings offline](showcase/StreamRUA-Sync.html?raw=1)
- [Historical v0.2 skill pipeline](legacy.md) · [Its original results](results.md)

Only `--policy skills` selects the earlier label-based manipulation routines. Their recordings and results remain separate.
