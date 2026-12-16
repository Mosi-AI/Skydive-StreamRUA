# Skydive StreamRUA

**机械臂已经伸向橙汁，现在改口要牛奶。** 看它何时转向，再逐行核对模型发出的动作。

[English](README.md) · [v0.3 开发分支](https://github.com/yuhongwei22/StreamRUA/tree/feat/streamrua-v03-model-actions) · [运行演示](#运行演示) · [模型部署与 API](#模型部署与-api)

<p align="center">
<a href="docs/media/bench-libero-zh.mp4?raw=1"><img width="232" alt="LIBERO · 橙汁改牛奶" src="docs/media/bench-libero-zh.webp"></a>
<a href="docs/media/bench-robotwin-zh.mp4?raw=1"><img width="232" alt="RoboTwin · 绿色改红色方块" src="docs/media/bench-robotwin-zh.webp"></a>
<a href="docs/media/bench-robodojo-zh.mp4?raw=1"><img width="232" alt="RoboDojo · 洗发水瓶改玩具车" src="docs/media/bench-robodojo-zh.webp"></a>
</p>

<p align="center"><a href="docs/bench/showcase/StreamRUA-Sync.html?raw=1"><b>下载三路同步互动回放</b></a> &nbsp;·&nbsp; <a href="docs/bench/showcase/actions-evidence.json">逐行查看模型原文与控制步</a></p>

下载 HTML 后直接用浏览器打开。三路录像以改口为零点，点选任意动作就能查相机输入、模型原文和实际执行区间。上方动图压缩到 12 秒，点击画面可看保留推理等待的实速录像。

| 环境与模型 | 首段 | 首动作 | 接管 | 转向 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| LIBERO · 4B | 0.57 | 2.12 | **2.15** | 2.51 | 牛奶入篮，松爪后稳定 29 步 |
| RoboTwin · Astra | 4.05 | 4.25 | **4.27** | 4.39 | 红方块抬高 11.52 厘米，夹持 15 步 |
| RoboDojo · Astra | 5.65 | 5.82 | **6.08** | 6.77 | 玩具车抬高 10.12 厘米，原生成功 |

每行选自一次实跑。收到预设改口文本后，分别计时到首段输出、首条完整动作、实际接管和确认转向，单位为秒。三次接管时，旧动作都还没走完。转向需要连续两步向新目标靠近，且运动方向偏向新目标。[计时、失败与对照实验](docs/bench/actions.md#evidence) · [全部 24 条已执行动作](docs/bench/showcase/actions-evidence.json)

## 模型究竟做了什么

模型看到没有字母标记的相机画面、标定后的 RGB-D 测量值、机械臂反馈和用户指令。它决定抓哪里、手腕怎么转、什么时候闭爪、抬多高、搬到哪儿、什么时候释放。下面是 **Fast-RUA-4B-SFT 改抓牛奶后的一段原始输出**。

```python
robot.goto((0.476,-0.238,0.105), speed=0.10)
robot.gripper('close')
robot.goto((0.476,-0.238,0.300), speed=0.15)
robot.goto((0.601,0.262,0.300), speed=0.15)
robot.goto((0.601,0.262,0.120), speed=0.10)
robot.gripper('open')
```

在 RoboTwin 和 RoboDojo 上，Astra 每次给出六个数。例如 `MOVE -167.5 -37.2 24 19.3 0 10` 是它给红方块下的闭爪指令。前三项是毫米坐标，后面依次为偏航角、夹爪开度百分比和控制步数。

- **边生成边执行。** 一行完整动作通过校验就可以开始执行。模型用 `OBSERVE` 请求新画面。上方 LIBERO 录像中，10 条动作里有 7 条在对应回复结束前已经执行。
- **运动中连续改口。** 新指令会取消过期推理，清空未执行的旧动作。当前张爪接近可以继续，替代动作准备好再接管。进入后续操作后锁定本次抓取。
- **每一步都能追溯。** 运行时解析 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 的有限工具调用或数值动作，完成坐标变换、参考轨迹限速和仿真驱动。不会执行模型任意生成的 Python，也不会从物体名称、A/B 标签或真值推导抓取动作、补抓或纠错。物体真值用于评分和复核。

## 模型和环境实测

| 执行路径 | 已验证的范围 |
| --- | --- |
| LIBERO-Object · MuJoCo · Panda | Fast-RUA 4B 在固定对照组中通过 **6/6**，覆盖正向、反向、无改口、连续改口、改回最初目标和第二个布局。六次都通过新仿真复跑。其中反向试验等到旧动作走完才接管。 |
| RoboTwin 2.0 · SAPIEN / PhysX | GPT-6.3 Astra 在原生双块场景中抓起指定方块。这里单独测改口后的单块抬升，官方任务要求堆叠。 |
| RoboDojo · Isaac Sim 5.1 | GPT-6.3 Astra 控制 X5，运行 `general_pickup` 的 0/3 布局。展示回合保留原始玩具车奖励，达到成功条件后第 195 步终止。 |
| RoboDojo · 独立 MuJoCo 移植 | Astra 把玩具车抬高 15.11 厘米，使用移植版自己的物理和评分。 |

以上是自定义改口实验，不能换算成官方榜单分数。原生 Isaac 这段运动对应 **7.8 秒仿真时间、66.5 秒实际耗时**。

本地服务接入六套 [Fast-RUA 权重](docs/bench/hf.md)（`4b`、`9b`、`27b-sft`、`27b-rl`、`27b-real`、`35b`）和五套 Qwen、InternVL、SmolVLM 通用视觉模型。权重可加载、动作能解析、物理任务能完成分开统计。9B 初次选错目标，改用视觉提示后正反两次都通过，两次均在旧动作走完后接管。三款 27B 和 35B 通过首条动作检查。五款通用模型均未完成 RoboTwin 任务。[查看模型实测矩阵](docs/bench/actions.md#models)

## 运行演示

已在本分支的仓库根目录时，跳过前两行。

```bash
git clone -b feat/streamrua-v03-model-actions https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --case switch --edit-seconds 8
./run.sh bench live robotwin --model astra --port 0 --expect B --edit-seconds 8
```

使用 Linux、Bash 和 `uv`。Astra 需要已登录且有模型权限的 Codex CLI。打开 `live` 打印的本地网址，先选绿色，机械臂移动时再点红色。`--expect B` 只给评分器使用。[安装与复跑](docs/bench/actions.md) · [启动原生 Isaac](docs/bench/native.md)

## 模型部署与 API

在 LIBERO 上使用本地常驻模型。示例用 CPU，可将 `cpu` 换成受支持的空闲显卡编号。

```bash
./run.sh bench setup libero
./run.sh bench setup hf
./run.sh bench models download 4b
./run.sh bench serve --model 4b --device cpu --port 8000 --timeout 600
```

另开一个终端，在同一仓库中运行下面两行。

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench run libero --provider chat --model 4b --action-format rua --timeout 600
```

本地服务兼容 Chat Completions 的单图加文本请求，支持流式 SSE 和普通 JSON。CPU 可能在旧轨迹走完后才返回新动作，复现实速演示建议用空闲 GPU。[接口示例与鉴权](docs/bench/actions.md#api) · [外部 Chat 和 Responses 接入](docs/bench/sse.md) · [三场原生演示配置](experiments/bench/actions-showcase.json)

## 历史演示

以下录像保留早期的控制方式，方便对比。[v0.2 五场技能演示](docs/bench/showcase/StreamRUA.html?raw=1) 中模型选择目标标签，预写技能负责执行。

### 四个 Fast-RUA 9B 副本，一条机械臂

**基于 [Fast-RUA](https://github.com/roboterax/Fast-RUA)。** 机械臂已经拿起东西，你还可以改主意。四个本地 **Fast-RUA-9B-SFT** 副本并行推理，共同控制 LIBERO / MuJoCo 中的一台 Panda 机械臂。

[![左侧是同一次仿真的机械臂，右侧是四路模型的输入与回答。下方显示每次改口和机械臂接手的时刻。](docs/media/camera-stream.webp)](docs/media/camera-stream.mp4)

[44 秒 · 有声决策慢放](docs/media/camera-stream.mp4) · [39 秒 · 实速回放](docs/media/camera-stream-real.mp4) · [本次运行记录](docs/data/camera/mixed/trace.json) · [English](README.md)

**“还是把最开始要的那盒放进篮子里。”** 这时夹爪里是牛奶。两个副本正在复核送牛奶的任务，一个在处理语音改口，第四个收到这条新文字。按主机时钟计算，四路模型调用重叠了 **35.7 毫秒**。

| 顺序 | 输入 | 这次实际发生了什么 |
| --- | --- | --- |
| v1 | 文字 · 把橙汁放进篮子里。 | 机械臂拿起橙汁。 |
| v2 | [语音](assets/relay/v2.wav) · 换成牛奶 | 放回橙汁，拿起牛奶。 |
| v3 | [语音](assets/relay/v3.wav) · 先把手里的放回原处 | 语音识别正确，模型却误解为继续送牛奶。无效计划已被新指令取代，在第 422 步丢弃，执行了 0 步。 |
| v4 | 文字 · 还是把最开始要的那盒放进篮子里。 | 模型判断“最开始那盒”是橙汁。文字到达 **851 毫秒** 后，新动作在第 430 步接手。机械臂放回牛奶，把橙汁送进篮子。 |

两版视频来自同一次实跑。两段声音就是当时按实速送入本地识别器的合成普通话测试音频，只有最终转写结果才会发给 Fast-RUA。脚本发送文字时保持静音，实速版保留了语音识别和模型推理的等待时间。

## 先看回放

在仓库根目录用 Bash 和 Python 3.10 以上版本运行 `./run.sh preview`，打开[同步播放器](http://127.0.0.1:8080/?lang=zh)。选择一个决策点，再点时间线上的 GPU 色块，就能查看当时的输入图、完整提示词和已返回的输出。看回放无需权重或 GPU。

## 四路推理如何交接

[![两个副本复核当前目标，另两个处理新指令。新动作通过检查后，机械臂才会交接。](docs/method.zh.svg)](docs/method.zh.svg)

1. **选目标。** Fast-RUA 根据对话理解“最开始那盒”指什么。[视觉输入](docs/data/camera/mixed/15.webp)包含当前彩色画面和带字母的首帧特写，文字包含整理后的指令和夹持状态估计。另有两个副本用新画面复核目标。
2. **逐行发动作。** 处理 v4 时，模型先回答 `G A`（橙汁送到篮子），再给出 `BACK D, SEND G A`（先放回牛奶），随后逐行生成移动与开合爪指令。此时机械臂继续沿当前可逆轨迹运动。
3. **交接控制权。** 改口只更新待处理请求。[20 Hz 控制器](streamrua/camera/control.py)核对指令版本、夹持状态和第一行动作，从当前位姿和速度平滑接续。过时的输出无法接管机械臂。

程序用仿真相机的首帧深度图定位各个区域，随机分配字母。**Fast-RUA 收到的是彩色图和文字，输入中没有深度图或目标 XY 坐标。** 以 `MOVE D 270` 为例，模型选定区域 D 和高度 270 毫米，控制器查出 D 的 XY，再根据夹爪位姿、开合宽度和腕力跟踪动作。[提示词](streamrua/camera/policy.py)提供工具示例和高度范围。物体真实位姿留给[独立评分](streamrua/camera/score.py)使用。

## 在本地重新跑一场

使用 Ubuntu 22.04 x86-64，把示例卡号换成四张有权使用的空闲 RTX 4090。首次安装需要联网下载依赖及一份约 19 GB 的 [9B 权重](experiments/models/9b.json)，推理全程在本机完成，无需 API 密钥。

<details>
<summary>系统依赖和安装方法</summary>

启动器通过 `nvidia-smi` 确认显卡是否空闲。在装好 NVIDIA 驱动的机器上补齐系统依赖，确保能在终端使用 `uv`。

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip build-essential linux-libc-dev libllvm15 libgl1 libglib2.0-0 fonts-dejavu-core wget bzip2
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
```

安装器在 `.local/` 下分别创建仿真、推理和语音环境。已有权重时可把 `STREAMRUA_9B` 设为权重目录，跳过下载。

</details>

```bash
./run.sh setup sim
./run.sh setup model
./run.sh setup voice
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
./run.sh stream demo --voice
```

将 `RUN` 设为终端输出的 **Camera run** 目录，用 `./run.sh score-camera "$RUN" --expect juice` 在独立仿真中核对结果。只安装了仿真环境时，也可用 `./run.sh score-camera --public mixed` 在 CPU 上重放仓库所附的控制指令并逐帧核验。

- **纯文字演示**　`./run.sh stream demo` 按顺序发送四条文字，可以跳过语音安装。
- **现场改口**　运行 `./run.sh stream live --voice`，打开终端打印的网址，打字或按住麦克风按钮说普通话。仅打字可去掉 `--voice`。
- **直接生成动作**　`./run.sh stream live --fast` 在看图选定目标后直接生成动作，省去单独的搬运计划。加上 `--gpus 1` 可用单卡运行一个副本。

[相机实验](docs/CAMERA.zh-CN.md) · [贡献指南](CONTRIBUTING.md) · [第三方来源](THIRD_PARTY.md) · 交互参考 [OpenSky](https://github.com/saadkamal/opensky) 和 [Robodive](https://github.com/OpenDCAI/Robodive)
