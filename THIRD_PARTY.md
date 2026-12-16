# Third-party notices · 第三方声明

Skydive StreamRUA v0.1 is an independent simulation project. MIT has been proposed for the project's original code and awaits approval. This page grants no license. Each upstream work retains its own terms.

Skydive StreamRUA v0.1 是独立仿真项目。自有代码拟采用 MIT 许可，尚未获批。本页不授予任何许可。第三方作品分别适用各自的条款。

## Included files · 随仓库提供

| Files · 文件 | Origin and scope · 来源及范围 |
| --- | --- |
| [DM Sans](docs/fonts/DM-Sans.ttf) | Copyright 2014 The DM Sans Project Authors. [Google Fonts](https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/METADATA.pb) · SIL Open Font License 1.1. Keep the [copyright and full license](docs/fonts/dmsans-OFL.txt) with the font. <br>网页字体随附完整版权与许可文本，分发字体时一并保留。 |
| [Skydive Han](docs/fonts/SkydiveHan.ttf) | Local fallback for Chinese text. Modified subset of [Noto Sans SC](https://github.com/google/fonts/tree/a85815a42757630ce188fdad368c2dfc444d4773/ofl/notosanssc), Copyright 2014–2021 Adobe, with Reserved Font Name ‘Source’. Retain [SIL OFL 1.1 and copyright](docs/fonts/notosanssc-OFL.txt). The [build script](tools/build_font.py) takes the original variable TTF and an output filename with fonttools 4.65.0. <br>网页和控制台共用的离线中文字体子集由 Noto Sans SC 实例化并更名，含 GB 2312 一二级汉字。请保留原版权与许可文本。 |
| [zh-correction-01.wav](assets/zh-correction-01.wav) | Scripted Mandarin generated offline with [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) using [sherpa-onnx's ONNX package](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html), speaker index 3. The model card lists Apache-2.0. Voice and output rights remain under review. <br>普通话脚本由上述模型离线合成，包内音色编号为 3。模型卡标注 Apache-2.0。音色及输出的再分发权另行核查。 |
| [v2.wav](assets/relay/v2.wav) · [v3.wav](assets/relay/v3.wav) | The [mixed-input episode](docs/data/camera/mixed/trace.json) uses two synthetic Mandarin clips from the same Kokoro package, speaker 3 at speed 1.1. Each is mono 16-bit PCM at 16 kHz. The local recognizer received these clips during execution. Both languages of the `camera-stream` and `camera-stream-real` videos use the same audio. <br>本次混合输入演示使用同一 Kokoro 包的 3 号音色，语速参数为 1.1。两段音频均为 16 kHz 单声道 16 位 PCM。运行时送入本地识别器的音频也用于中英文慢放和实速视频。 |
| [Demo media](docs/media) · [Replay data](docs/data) | Recordings, crops, previews and traces come from local runs of the LIBERO milk-to-basket scene. They include rendered robot and scene assets. The upstream demonstration dataset is excluded. <br>录像、裁剪图、预览和轨迹来自本地运行的 LIBERO 牛奶入篮场景。画面呈现机器人与场景素材，仓库未附上游示范数据集。 |

`zh-correction-01.wav` also appears in `D07.mp4`, `stage-D07.mp4`, `streamrua.mp4`, `story.mp4` and `inside.mp4`. [The narrated film](tools/inside/README.md) includes 61 additional synthetic clips from the same Kokoro package, speaker index 3, created with sherpa-onnx 2.0.4. The illustrations use DM Sans, Skydive Han and DejaVu Sans Mono. The speech synthesis engine, voice bank and [eSpeak NG data](https://github.com/espeak-ng/espeak-ng) used in preparation are excluded.

上述五部影片也使用了 `zh-correction-01.wav`。[讲解片](tools/inside/README.md)另含 61 段由同一 Kokoro 模型、3 号音色和 sherpa-onnx 2.0.4 生成的旁白。图文使用 DM Sans、Skydive Han 与 DejaVu Sans Mono。语音合成引擎、音色库及 eSpeak NG 数据均未随附。

## Obtained separately · 安装或运行时另取

This repository excludes third-party source trees and model weights. The [installer](tools/setup.sh), [9B and 35B downloader](experiments/models/download.py) and [reference downloader](tools/weights.py) retrieve external components. Package versions are listed in the [simulation](requirements/sim.txt), [inference](requirements/model.txt), [optional speech](requirements/voice.txt) and [browser test](tools/browser/package-lock.json) manifests.

仓库未附第三方源码树或模型权重。安装脚本及权重下载器另行获取外部组件。仿真、推理、可选语音及浏览器测试的版本详见上方清单。

| Component · 组件 | Upstream terms and use · 上游条款与用途 |
| --- | --- |
| [Fast-RUA-4B-SFT](https://github.com/roboterax/Fast-RUA#model-checkpoints) | The [ModelScope checkpoint](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) card matched the [SHA-256 manifest](requirements/weights.json). It identifies [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) as the base. Both cards list Apache-2.0. <br>已按哈希核对下载的模型卡。微调权重和底座的模型卡均标注 Apache-2.0。仓库不含权重及分词器。 |
| [Fast-RUA-9B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT/tree/fe3303b771c8ffac285607e38e993d57e4840f80) | Used by the local `stream` demo and live console. Hugging Face metadata for the [recorded revision](experiments/models/9b.json) names Qwen3.5-9B and lists Apache-2.0. <br>本地 `stream` 演示与实时控制台使用 9B。上游元数据列出 Qwen3.5-9B 和 Apache-2.0。 |
| [Fast-RUA-Qwen4-35B-A3B-SFT](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | Optional. We could not confirm a separate license for these weights or the three Python processor files. The [manifest](experiments/models/35b.json) lists their hashes. The [adapter](experiments/models/qwen4.py) checks and runs those files locally when this option is requested. Review them and their terms before use. <br>选配 35B 的权重和三个处理器 Python 文件的单独许可尚未确认。此适配器会校验并在本地执行指定文件，使用前请审阅源码与许可。 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#license) · [robosuite 1.4.1](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.4.1/LICENSE) · [MuJoCo](https://github.com/google-deepmind/mujoco) | LIBERO lists MIT for code and CC BY 4.0 for datasets. robosuite code uses MIT. MuJoCo uses Apache-2.0. Individual mesh and texture rights remain to be checked. <br>LIBERO 区分代码与数据集许可。机器人网格、物体模型和纹理的具体授权仍需逐项核实。 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [Chinese Zipformer INT8, 2025-06-30](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) | The local ASR engine uses Apache-2.0. A separate license for the [recognition weights](https://huggingface.co/yuekai/icefall-asr-multi-zh-hans-zipformer-large) could not be verified. <br>可选的本地识别引擎采用 Apache-2.0，识别权重的独立许可尚未核实。 |
| [PyTorch](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/LICENSE) · [Transformers](https://raw.githubusercontent.com/huggingface/transformers/v5.6.2/LICENSE) · NVIDIA | PyTorch includes BSD-style terms. Transformers uses Apache-2.0. NVIDIA supplies separate [CUDA](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) agreements. <br>推理库与 NVIDIA 组件分别适用各自的许可及软件协议。 |
| [Mesa](https://docs.mesa3d.org/license.html) · [WenQuanYi Zen Hei](https://metadata.ftp-master.debian.org/changelogs/main/f/fonts-wqy-zenhei/fonts-wqy-zenhei_0.9.45-8_copyright) · [DejaVu](https://dejavu-fonts.github.io/License.html) | Mesa core uses MIT, with file-specific terms. WenQuanYi lists GPL-2 with the font embedding exception and the M+ Fonts License. DejaVu publishes its own font notices. <br>离屏渲染使用 Mesa。影片字幕使用文泉驿正黑及系统 DejaVu 字体，仓库只保留渲染结果。 |
| [PyAV](https://raw.githubusercontent.com/PyAV-Org/PyAV/v16.1.0/LICENSE.txt) · [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | The wrappers use BSD-3-Clause and BSD-2-Clause respectively. [FFmpeg terms](https://ffmpeg.org/legal.html) depend on the build, including GPL components such as libx264. <br>编码工具按实际构建核对许可。仓库提供成片，未附 FFmpeg 或 x264 二进制文件。 |
| [Playwright](https://github.com/microsoft/playwright) · [@sparticuz/chromium](https://github.com/Sparticuz/chromium) | Browser tests use Playwright Core (Apache-2.0) and the Chromium wrapper (MIT). [Chromium](https://chromium.googlesource.com/chromium/src/+/HEAD/LICENSE) and its dependencies have separate notices. <br>浏览器测试依赖另装。封装包、浏览器本体及其依赖分别适用各自的声明。 |

## StreamRUA Bench · v0.2

The [offline example](docs/bench/showcase/StreamRUA.html) contains selected
simulation renders, annotated observations, constrained model outputs and
measurements from scripted trials. It includes DM Sans and Skydive Han with
their notices. The [scene descriptions](docs/bench/README.md) identify the
controllers and custom scoring rules used to produce these examples.

| Component | Use and source |
| --- | --- |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) | SAPIEN, PhysX, Panda and two blocks. See [scene and assets](docs/bench/robotwin.md). |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e) | X5 robot, original head camera and objects in [layout 0/3](docs/bench/isaac_assets.md), rendered in Isaac Sim or adapted for [MuJoCo](docs/bench/robodojo.md). |
| [Isaac Sim and Isaac Lab](docs/bench/isaac.md) | Separately installed NVIDIA software, extensions, runtime libraries and materials. Review the applicable terms before use. |
| [Models and revisions](docs/bench/hf.md) | Fast-RUA, Qwen, InternVL and SmolVLM weights and upstream processors are obtained separately. Remote inference requires access to the corresponding service. |

示例使用脚本预设指令，记录真实物理仿真。上游模型权重、机器人和场景源资产、运行库均需另外取得。公开分发画面前需核对下列事项。

## Before public release · 公开发布前

- [ ] Obtain approval for the original code license. 确认自有代码许可并取得批准。
- [ ] Verify public distribution rights for the synthetic voice, all three WAVs and the films carrying them. 核实音色、三段音频样本及含这些音轨影片的公开分发权。
- [ ] Check scene and robot asset credits and permissions for the published renders. 核实场景与机器人素材在渲染画面中的署名和发布要求。
- [ ] Confirm ASR weight terms. Review applicable codec terms and notices for the intended distribution. 确认识别权重许可，按实际分发方式核对编解码条款和声明。
- [ ] Check the optional Qwen4 checkpoint and processor terms separately. NVIDIA runtime compilation for the opt-in DeltaNet kernel uses NVRTC from the CUDA packages. 单独核实选配 Qwen4 权重和处理器条款。可选 DeltaNet 算子使用 CUDA 软件包中的 NVRTC 做运行时编译。
