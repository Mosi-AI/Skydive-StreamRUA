# Skydive StreamRUA

**[StreamRUA Bench · v0.2](docs/bench/README.md)** 让机械臂在运动中听懂改口。先让它接近绿色方块，半途改成红色，它会从当前位姿转向，重新看图，再把红色方块抓起来。支持 LIBERO、RoboTwin 2.0 和 RoboDojo，可换用 GPT-6.3 Astra、Fast-RUA 或通用视觉模型。

[五场实测单文件回放](docs/bench/showcase/StreamRUA.html) · [结果与局限](docs/bench/results.md) · [本地模型](docs/bench/hf.md) · [原生 RoboDojo](docs/bench/native.md) · [English](README.md)

下载 HTML 后用浏览器打开即可看三种原生环境、单独的 RoboDojo MuJoCo 移植版和 Fast-RUA-4B 实测。重新跑仿真需要对应的环境和模型权限。模型在限定的动作模板中看图选目标，脚本负责轨迹和关节控制。所有改口任务单独计分。

```bash
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --case switch --trigger-mm 12 --staged
./run.sh bench live robotwin --model astra --port 0 --staged
```

## 早期四副本 LIBERO 演示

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
