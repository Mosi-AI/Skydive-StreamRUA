# Skydive StreamRUA

**基于 [Fast-RUA](https://github.com/roboterax/Fast-RUA)。** 四个本地 **Fast-RUA-9B-SFT** 副本并行控制 LIBERO / MuJoCo 中的一台 Panda 机械臂。你可以在运动途中连续改口。最新动作通过检查前，机械臂沿当前可逆轨迹继续运动。

[![机械臂夹着牛奶时连续收到两次改口。右侧显示四路模型输入输出，底部显示决策进度和机械臂控制权。](docs/media/camera-decisions.webp)](docs/media/camera-decisions.mp4)

[四路并行 · 52 秒决策慢放](docs/media/camera-decisions.mp4) · [完整回合 · 39 秒实速](docs/media/camera-fleet.mp4) · [English](README.md)

“先把手里的放回原处。”只过了三个控制步，你又说“还是把最开始要的那盒放进篮子里。”这时两个副本在复核牛奶，一个在规划放回，第四个读完四句对话，判断最初要的是橙汁，再从图里选出橙汁和篮子。

**[最后一次改口后 902 毫秒](docs/data/camera/relay/trace.json)，新动作接手。** 等待期间，机械臂沿原轨迹走了 18 步。接手后先放回牛奶，再把橙汁送进篮子。短片在决策处停留，末段搬运为 4 倍速。

## 逐步看模型的决定

用 Python 3.10 以上版本运行 `./run.sh preview`，打开[同步回放](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#410)。拖动底部流水线或点“下一个”，再点 GPU 色块，就能看到当时的完整提示词、输入图和已返回的输出。看回放无需权重或 GPU。

## 在本地运行

使用 Ubuntu 22.04 x86-64，准备 Python 3、uv、wget、build-essential、linux-libc-dev、libllvm15、libgl1、libglib2.0-0 和 fonts-dejavu-core。将示例卡号换成四张有权使用的空闲 RTX 4090。首次安装需要联网下载依赖和[模型权重](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT)，推理全程在本机完成，无需 API 密钥。

```bash
./run.sh setup sim
./run.sh setup model
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
./run.sh stream demo
```

演示按脚本发送四条文字。要自己操作，运行 `./run.sh stream live --fast`，打开终端打印的网址。先输入“把橙汁放进篮子里”，等机械臂动起来再输入“换成牛奶”。默认模式会先写出计划，`--fast` 在看图选定目标后直接逐行下发动作。使用本地普通话转写时，先运行一次 `./run.sh setup voice`，再运行 `./run.sh stream live --fast --voice`。

## 模型看到了什么

系统用标定后的首帧深度图划分区域，随机打乱字母编号。Fast-RUA 根据 RGB 画面、带字母的特写、对话、夹持估计和工具示例选择物品与目的地，生成移动和开合爪指令，并用新画面复核目标。[20 Hz 控制器](streamrua/camera/control.py)把字母映射到 XY 坐标，校验交接条件并跟踪运动。具名物体位姿只用于[事后独立评分](streamrua/camera/score.py)。

[模型与相机](docs/CAMERA.zh-CN.md) · 交互参考 [OpenSky](https://github.com/saadkamal/opensky) 和 [Robodive](https://github.com/OpenDCAI/Robodive) · [第三方来源](THIRD_PARTY.md)
