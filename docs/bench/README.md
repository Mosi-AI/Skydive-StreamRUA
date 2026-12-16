# StreamRUA Bench · v0.3

在真实物理仿真中，模型从图像和机器人反馈生成数值动作。机械臂伸向目标时可以修改指令。每一行执行记录都能对应回模型输出。

[三路同步离线回放](showcase/StreamRUA-Sync.html?raw=1) · [中文快速开始](../../README.zh-CN.md#运行演示) · [动作与原始回复](showcase/actions-evidence.json) · [实验记录](showcase/actions-controls.json)

## 选择任务

| 场景 | 模型与动作 | 安装说明 |
| --- | --- | --- |
| LIBERO 牛奶入篮 | Fast-RUA 4B 的 `robot.goto` 和 `robot.gripper` | [Panda 和 MuJoCo](libero.md#cpu-setup-and-physical-tests) |
| RoboTwin 红方块抬升 | Astra 输出位置、手腕偏航、开度、时长 | [SAPIEN 和 PhysX](robotwin.md#cpu-installation-and-tests) |
| RoboDojo 玩具车抬升 | Astra 输出 X5 末端与夹爪动作 | [原生 Isaac Sim 5.1](native.md) · [独立 CPU 移植](robodojo.md#run-and-test) |

在仓库根目录运行。需要已登录并能使用 Astra 的 Codex CLI。打开第二条命令打印的本地地址，先点绿色方块，机械臂移动后改为红色。

```bash
./run.sh bench setup robotwin
./run.sh bench live robotwin --model astra --edit-seconds 8 --port 0 --expect B
```

新回合默认写入 `runs/v03`。第一个接近动作开始后，模型收到新画面，可以继续输出数值动作或要求重新观察。后续操作开始后锁定改口。`--expect` 仅用于最终评分。保留所有尝试，包括解析失败、物理失败和推理未与运动重叠的回合。

## 模型怎样控制机械臂

以首页的牛奶入篮为例，Fast-RUA 4B 看相机图、各个可见区域的深度测量、机械臂反馈和当前指令。收到改口后，它先输出 `robot.goto((0.476,-0.238,0.22), yaw=0, grip='open', speed=0.15)`。接近牛奶期间再看图，模型决定下降到 0.105 米、闭爪、抬高、转移和松手。每一行都能在[原始回复](showcase/actions-evidence.json)中找到。仿真器内部带名称的物体位姿只进入记录和评分，执行器不会从目标标签生成抓取轨迹。

LIBERO 解析 Fast-RUA 的字面量调用，支持 `goto`、`arc`、`gripper`、`wait` 和主相机 `look`。RoboTwin 与 RoboDojo 使用 `MOVE x y z yaw grip ticks`。位置为毫米，偏航角为度，夹爪开度为百分比，最后一项为控制步数。模型可以发出 `OBSERVE` 再看一帧。完整上游 Python 沙箱和分割工具不在这个协议里。

## 改口后多久接管

模型服务常驻，完整动作一旦解析通过就能开始执行。新指令到达时取消旧推理并清空待执行动作，允许当前张爪接近继续运动。4B 首页回合从改口到首段文字用了 0.57 秒，到第一条完整动作用了 2.12 秒，再过约 33 毫秒发出第一步控制。连续两步确认转向时累计 2.51 秒。若推理太慢，机械臂会在旧接近点等待。不能把首段文字的时间当成抓取延迟。

先按[部署步骤](../../README.zh-CN.md#模型部署与-api)启动 4B 服务，再在另一个终端运行下面的命令。网页里先点橙汁，运动中改成牛奶。改用 9B 时需更换服务权重和客户端的模型名，9B 默认附加每个可见区域的实测颜色。

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench live libero --model 4b --provider chat --port 0 --expect B --timeout 600
```

查看[实测矩阵和失败记录](actions.md#evidence)、[接口示例及鉴权](actions.md#api)和[动作格式与限制](actions.md#fast-rua-and-libero)。

## Quick start in English

- [Run a simulation, check the protocol and audit a recording](actions.md)
- [Serve a local model](actions.md#api) · [Model manifests](hf.md) · [External inference](sse.md)
- [Interactive evidence viewer](viewer.md) · [Compare the three recordings offline](showcase/StreamRUA-Sync.html?raw=1)
- [Historical v0.2 skill pipeline](legacy.md) · [Its original results](results.md)

Only `--policy skills` selects the earlier label-based manipulation routines. Their recordings and results remain separate.
