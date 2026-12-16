# Skydive StreamRUA

**机械臂正伸向橙汁，你说“换成牛奶”。** 它边移动边等模型给出新动作，随后转向牛奶，抓起、搬运、松手。

[English](README.md) · [开发分支](https://github.com/yuhongwei22/StreamRUA/tree/feat/streamrua-v03-model-actions) · [运行演示](#运行演示) · [模型部署与 API](#模型部署与-api)

<p align="center">
<a href="docs/media/bench-libero-zh.mp4?raw=1"><img width="232" alt="LIBERO，Fast-RUA 9B，橙汁改牛奶，点击播放有声演示" src="docs/media/bench-libero-zh.webp"></a>
<a href="docs/media/bench-robotwin-zh.mp4?raw=1"><img width="232" alt="RoboTwin，GPT-6.3 Astra，绿方块改红方块，点击播放有声演示" src="docs/media/bench-robotwin-zh.webp"></a>
<a href="docs/media/bench-robodojo-zh.mp4?raw=1"><img width="232" alt="RoboDojo，GPT-6.3 Astra，洗发水瓶改玩具车，点击播放有声演示" src="docs/media/bench-robodojo-zh.webp"></a>
</p>

<p align="center"><b>点动图看有声视频</b>　·　<a href="docs/bench/showcase/StreamRUA-Sync.html?raw=1"><b>下载三路同步回放</b></a>　·　<a href="docs/bench/showcase/actions-evidence.json">核对模型原文与动作</a></p>

三条片子左边是仿真相机和语音字幕，右边是模型输入和流式回复，底部标出接管时刻。普通话由 Kokoro 合成，按原速送入本地语音识别器。模型收到识别终稿后才生成新动作。下载上面的 HTML 后可以离线切换音轨、逐步查看图像和关节指令。

| 有声实录 | 模型 | 收到改口 → 接管 | 接管用时 | 实测转向 | 结果 |
| --- | --- | ---: | ---: | ---: | --- |
| [LIBERO · MuJoCo](docs/media/bench-libero-zh.mp4?raw=1) | Fast-RUA 9B | 37 → 94 步 | **2.95 秒** | 3.08 秒 | 牛奶入篮，松爪后稳定 18 步 |
| [RoboTwin 2.0 · SAPIEN](docs/media/bench-robotwin-zh.mp4?raw=1) | GPT-6.3 Astra | 23 → 67 步 | **4.38 秒** | 4.51 秒 | 红方块抬高 11.51 厘米 |
| [RoboDojo · Isaac Sim 5.1](docs/media/bench-robodojo-zh.mp4?raw=1) | GPT-6.3 Astra | 18 → 39 步 | **6.47 秒** | 7.28 秒 | 玩具车抬高 10.01 厘米，原生判定成功 |

时间从系统收到改口终稿算起。若从开口算到转向，三次分别为 4.335、5.817、8.536 秒。三条正片保留全部仿真画面，语音原速，其他片段有变速。RoboDojo 的 6.88 秒仿真运动实际耗时 53.05 秒。以上是固定场景中选出的自定义改口实验，完整记录包含[两次牛奶放偏的失败](docs/bench/showcase/voice-runs.json)。

### 连说四句，会执行哪一句？

[![Fast-RUA 9B 连续语音改口，点击播放有声双栏实录](docs/media/camera-stream.webp)](docs/media/camera-stream.mp4?raw=1)

[有声导览 · 21 秒](docs/media/camera-stream.mp4?raw=1) · [原速全程 · 26 秒](docs/media/camera-stream-real.mp4?raw=1) · [4B 橙汁换牛奶](docs/media/camera-4b.mp4?raw=1) · [9B 牛奶换橙汁](docs/media/camera-9b.mp4?raw=1)

“把橙汁放进篮子里” → “换成牛奶” → “改成橙汁” → “换成牛奶”。这次只有第一版和第四版实际控制了机械臂。中间两次推理在接管前被取消，第四版在第 131 步接管，旧指令没有触发抓取。

## 谁在控制机械臂

模型看原始相机图、从深度图测出的可见区域、机器人反馈和最新指令，决定坐标、手腕姿态、夹爪开度与动作顺序。下面是 LIBERO 正片里 Fast-RUA 9B 第二次看牛奶后返回的原文节选。

```python
robot.goto((0.476,-0.238,0.105), yaw=0, grip='open', speed=0.15)
robot.gripper('close')
robot.goto((0.476,-0.238,0.305), speed=0.15)
robot.goto((0.601,0.262,0.305), speed=0.15)
robot.gripper('open')
```

- **边生成边执行。** 完整且合法的动作行可以先执行。LIBERO 正片的 8 条动作中，有 6 条在对应回复结束前启动。模型还可以要求重新观察。
- **接近时可以连续改口。** 收到新指令后取消旧推理，丢弃尚未执行的动作。张开夹爪的接近动作可以继续，等新指令就绪再切换。进入后续操作后锁定改口。
- **每步能查到来源。** LIBERO 解析 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 运动调用的受限子集。RoboTwin 和 RoboDojo 解析 `MOVE x y z yaw grip ticks`。执行层只做校验、坐标变换、限速、运动学和仿真驱动。物体真值只参与评分与复核。执行层不按物体名补写抓取，也不运行任意 Python。

## 模型和环境实测

Fast-RUA 4B、9B 使用 `visual` 提示，在 LIBERO 正反两个语音改口方向都完成过任务。Astra 在 RoboTwin 原场景完成自定义单块抬升，在 RoboDojo 的 `general_pickup` 任务中按原生玩具车奖励结束。RoboDojo 另有独立 MuJoCo 移植，单独计分。

本地服务登记了 6 个 Fast-RUA 权重和 5 个通用视觉模型。此前 27B 三个版本和 35B 做过首条动作检查，五个通用模型均未完成当时的 RoboTwin 试验。[模型矩阵](docs/bench/actions.md#models) · [本版推理设置和复现命令](docs/bench/voice-settings.md)

## 运行演示

只看回放可在本仓库执行 `./run.sh preview`，打开[本地播放器](http://127.0.0.1:8080/?lang=zh)。运行新仿真请使用开发分支、Linux、Bash 和 `uv`。Astra 需要已登录且有模型权限的 Codex CLI。

```bash
git clone -b feat/streamrua-v03-model-actions https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh setup voice
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --voice --trigger-mm 6 --edit-seconds 11 --timeout 150
```

想自己改口，执行下面的命令。打开打印的本机地址，按住麦克风说“拿起绿色方块”，松开发送。机械臂移动时再按住说“换成红色方块”。`--expect B` 仅提供独立评分目标。录音和转写会写入本地回合目录。

```bash
./run.sh bench live robotwin --model astra --voice --expect B --edit-seconds 11 --timeout 150
```

## 模型部署与 API

在开发分支安装 LIBERO 和推理服务。将 `GPU` 设为空闲的物理显卡编号。

```bash
./run.sh setup voice
./run.sh bench setup libero
./run.sh bench setup hf
./run.sh bench models download 9b
./run.sh bench models check 9b
./run.sh bench serve --model 9b --device "${GPU:?}" --port 8000 --timeout 180
```

在同一仓库的另一个终端运行下列命令。`--case rapid` 可以复现连续改口。

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench run libero --model 9b --provider chat --voice --trigger-mm 6 --timeout 150
./run.sh bench run libero --model 9b --provider chat --voice --case rapid --trigger-mm 5 --timeout 150
```

[单图 Chat Completions API 与鉴权](docs/bench/actions.md#api) · [外部推理服务](docs/bench/sse.md) · [原生 Isaac 启动](docs/bench/native.md) · [三场正片配置](experiments/bench/actions-showcase.json)

## 历史演示

[v0.2 预写技能回放](docs/bench/showcase/StreamRUA.html?raw=1) · [v0.1 四卡混合输入原片](docs/media/legacy-camera-stream.mp4?raw=1) · [历史播放器](http://127.0.0.1:8080/history.html?lang=zh) · [其他早期实验](docs/reference.html)

历史录像沿用当时的控制协议和时间记录。当前正片采用模型直接输出动作的流程。
