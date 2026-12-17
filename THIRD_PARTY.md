# Third-party notices · 第三方声明

This is a compact showcase of [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) based on development snapshot `7189d53c039bc2fcba566eb999b7bfccd9e0b425`. The proposed license for original project code is pending approval. No license is granted by this page. Upstream works retain their own terms.

本精简版保留上游项目署名。自有代码许可仍待确认。本页不授予许可，第三方作品分别适用各自条款。

## Included files · 随仓库提供

| Files · 文件 | Origin and scope · 来源及范围 |
| --- | --- |
| [DM Sans](docs/fonts/DM-Sans.ttf) | Copyright 2014 The DM Sans Project Authors. [Google Fonts](https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/METADATA.pb) · SIL Open Font License 1.1. Keep the [copyright and full license](docs/fonts/dmsans-OFL.txt) with the font. <br>网页字体随附完整版权与许可文本，分发字体时一并保留。 |
| [Skydive Han](docs/fonts/SkydiveHan.ttf) | Local fallback for Chinese text. Modified subset of [Noto Sans SC](https://github.com/google/fonts/tree/a85815a42757630ce188fdad368c2dfc444d4773/ofl/notosanssc), Copyright 2014–2021 Adobe, with Reserved Font Name ‘Source’. Retain [SIL OFL 1.1 and copyright](docs/fonts/notosanssc-OFL.txt). The original build script takes the original variable TTF and an output filename with fonttools 4.65.0. <br>网页和控制台共用的离线中文字体子集由 Noto Sans SC 实例化并更名，含 GB 2312 一二级汉字。请保留原版权与许可文本。 |
| [Recorded prompts](docs/v04/speech/manifest.json) · [Additional prompts](docs/v04/plain/manifest.json) · [Undo prompts](docs/v04/dojo-brief/manifest.json) | Synthetic Mandarin and English generated offline using [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) and [sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html). Each manifest lists the speaker, speed and SHA-256. The model card lists Apache-2.0. Voice and output rights remain under review. 语音为离线合成，详见各段清单。 |
| [Films](docs/media) · [Trace extracts](docs/data) | Recordings of custom physical simulations with generated speech replayed through ASR. Includes rendered robots, environments and text, with excerpts of model output. 六个精选仿真回合与一条剪辑宣传片，包含语音、渲染画面和模型原文。 |

## Obtained separately · 需另行取得

Check the [dependency lists](requirements) and [weight manifests](streamrua/bench/manifests) before installation. Checkpoints, voices, simulator source assets and third-party runtimes are obtained separately. The included WAVs contain rendered speech.

| Component · 组件 | Upstream terms and use · 上游条款与用途 |
| --- | --- |
| [Fast-RUA](https://github.com/roboterax/Fast-RUA) · [9B](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT/tree/fe3303b771c8ffac285607e38e993d57e4840f80) · [SAM 3](https://github.com/facebookresearch/sam3) | The conversation demos use Fast-RUA 9B and a separately authorized SAM 3 checkpoint. Check the terms for each checkpoint, model processor and hosted service. |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) | SAPIEN, PhysX, robot models and scene assets. |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e) | X5 robot, original sensor and tabletop objects. Isaac Sim, Kit, extensions, libraries, offline materials and Isaac Lab are provided separately under applicable NVIDIA terms. |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#license) · [robosuite 1.4.1](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.4.1/LICENSE) · [MuJoCo](https://github.com/google-deepmind/mujoco) | LIBERO lists MIT for code and CC BY 4.0 for datasets. robosuite code uses MIT. MuJoCo uses Apache-2.0. Individual mesh and texture rights remain to be checked. <br>LIBERO 区分代码与数据集许可。机器人网格、物体模型和纹理的具体授权仍需逐项核实。 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [Chinese Zipformer INT8, 2025-06-30](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) | The local ASR engine uses Apache-2.0. A separate license for the [recognition weights](https://huggingface.co/yuekai/icefall-asr-multi-zh-hans-zipformer-large) could not be verified. <br>可选的本地识别引擎采用 Apache-2.0，识别权重的独立许可尚未核实。 |
| [PyTorch](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/LICENSE) · [Transformers](https://raw.githubusercontent.com/huggingface/transformers/v5.6.2/LICENSE) · NVIDIA | PyTorch includes BSD-style terms. Transformers uses Apache-2.0. NVIDIA supplies separate [CUDA](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) agreements. <br>推理库与 NVIDIA 组件分别适用各自的许可及软件协议。 |
| [Mesa](https://docs.mesa3d.org/license.html) · [WenQuanYi Zen Hei](https://metadata.ftp-master.debian.org/changelogs/main/f/fonts-wqy-zenhei/fonts-wqy-zenhei_0.9.45-8_copyright) · [DejaVu](https://dejavu-fonts.github.io/License.html) | Mesa core uses MIT, with file-specific terms. WenQuanYi lists GPL-2 with the font embedding exception and the M+ Fonts License. DejaVu publishes its own font notices. <br>离屏渲染使用 Mesa。影片字幕使用文泉驿正黑及系统 DejaVu 字体，仓库只保留渲染结果。 |
| [PyAV](https://raw.githubusercontent.com/PyAV-Org/PyAV/v16.1.0/LICENSE.txt) · [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | The wrappers use BSD-3-Clause and BSD-2-Clause respectively. [FFmpeg terms](https://ffmpeg.org/legal.html) depend on the build, including GPL components such as libx264. <br>编码工具按实际构建核对许可。仓库提供成片，未附 FFmpeg 或 x264 二进制文件。 |

## Before public distribution · 公开分发前

- Confirm the project code license and redistribution rights for voice synthesis outputs, audio prompts, renders and model responses. 确认项目许可，核对语音、画面素材与模型输出的分发权。
- Check required scene credits, ASR and checkpoint terms, and codec notices for the actual distribution. 核对场景署名、识别权重、模型权重及编解码条款。
- Review optional [Qwen4 checkpoint](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and processor terms separately. The optional DeltaNet kernel uses NVRTC from the CUDA packages. 可选模型和处理器的许可需单独核对。
