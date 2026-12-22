# Third-party notices · 第三方声明

[Skydive JevStream-RUA](https://github.com/Mosi-AI/JevStream-RUA) v0.5. The proposed license for original project code is pending approval. No license is granted by this page. Upstream works retain their own terms.

本项目保留上游项目署名。自有代码许可仍待确认。本页不授予许可，第三方作品分别适用各自条款。

## Included files · 随仓库提供

| Files · 文件 | Origin and scope · 来源及范围 |
| --- | --- |
| [DM Sans](assets/fonts/DM-Sans.ttf) | Copyright 2014 The DM Sans Project Authors. [Google Fonts](https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/METADATA.pb) · SIL Open Font License 1.1. Keep the [copyright and full license](assets/fonts/dmsans-OFL.txt) with the font. <br>离线渲染字体随附完整版权与许可文本，分发字体时一并保留。 |
| [Skydive Han](assets/fonts/SkydiveHan.ttf) | Local fallback for Chinese text. Modified subset of [Noto Sans SC](https://github.com/google/fonts/tree/a85815a42757630ce188fdad368c2dfc444d4773/ofl/notosanssc), Copyright 2014–2021 Adobe, with Reserved Font Name ‘Source’. Retain [SIL OFL 1.1 and copyright](assets/fonts/notosanssc-OFL.txt). The original build script takes the original variable TTF and an output filename with fonttools 4.65.0. <br>离线中文字体子集由 Noto Sans SC 实例化并更名，含 GB 2312 一二级汉字。请保留原版权与许可文本。 |
| [Task speech](assets/speech/manifest.json) · [Scene speech](assets/speech/credits.json) · [Breakfast](assets/speech/breakfast/sources.json) | Synthetic Mandarin and English generated offline using [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) and [sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html). Each manifest lists the speaker, speed and SHA-256. The model card lists Apache-2.0. Voice and output rights remain under review. 语音为离线合成，详见各段清单。 |

The [offline viewer](tools/v05/screening.py) embeds DM Sans and Skydive Han with both OFL notices. It uses WOFF subsets when fontTools is available and embeds the supplied TTFs otherwise. 离线展映页嵌入字体和两份许可文本，导出时请一并保留。

## Obtained separately · 需另行取得

Check the [dependency lists](requirements) and [setup instructions](docs/setup.md) before installation. Checkpoints, voices, simulator source assets and third-party runtimes are obtained separately. The included WAVs contain rendered speech.

| Component · 组件 | Upstream terms and use · 上游条款与用途 |
| --- | --- |
| [Fast-RUA](https://github.com/roboterax/Fast-RUA) | The [LIBERO installer](tools/setup_libero.sh) uses the simulation harness at `51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd`. |
| [vits-zh-hf-fanchen-C](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-zh-hf-fanchen-C.tar.bz2) · [SDL2](https://github.com/libsdl-org/SDL) | [Experiment inputs](streamrua/v05/release/cases.py) use local sherpa-onnx synthesis with speaker 0 for the handoff/L1 question, L2 and D1, speaker 1 for T1/T2 and speaker 2 for D2. Handoff and L1 also use [two fixed Kokoro clips](streamrua/v05/libero/handoff/speech.py). [Robot replies](streamrua/v05/runtime/speech.py) use speaker 6. SDL2 supports optional handoff playback. <br>VITS 权重和现场合成录音单独取得或生成，语音与模型的再分发授权待核实。 |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) | [Setup](tools/setup_robotwin.sh) obtains Franka Panda assets and [selected object files](tools/v05/twin/assets.py) from `TianxingChen/RoboTwin2.0` revision `3dc3b798668feb99ac61cc9086d84cbcc3d79186`. The [joint sensor extension](tools/v05/twin/wrench.cpp) builds locally with SAPIEN, PhysX, pybind11 and Eigen headers. <br>机器人、锅和麦克风的模型与纹理分别从数据集取得，需单独核对素材条款。 |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e) | X5 robot, original sensor, tabletop objects and [evaluation layouts](streamrua/v05/dojo/release.py). Isaac Sim, Kit, extensions, libraries, offline materials and Isaac Lab are provided separately under applicable NVIDIA terms. The [material manifest](tools/v05/dojo/materials.py) identifies the camera stand's nine external MDL and texture files. <br>场景资产、布局、相机支架材质和运行环境需另行准备。 |
| [Jev service](tools/v05/jev_server.py) · [Jev client](streamrua/v05/runtime/jev.py) | The [installer](tools/setup_jev.sh) obtains [InternLM’s Sage-Decision-1.5-27B snapshot](https://huggingface.co/internlm/Sage-Decision-1.5-27B/tree/455842e3e4e728536369920554037de8e3df6936) separately. The service loads its `inference.py` and weights. See [Intern-Decision](https://github.com/InternLM/Intern-Decision) and the snapshot’s `LICENSE` and `LICENSE-QWEN`. <br>仓库提供本地服务适配层。上游推理代码、权重和凭证存放在仓库外。 |
| [Codex client](streamrua/bench/astra.py) | The [six experiments](streamrua/v05/release/run.py) use separate Astra and Luna sessions. Model access and credentials are provided by the operator. <br>远程模型需另行授权，公开原始输入或生成内容前需核对适用条款。 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#license) · [robosuite 1.4.1](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.4.1/LICENSE) · [MuJoCo](https://github.com/google-deepmind/mujoco) | LIBERO lists MIT for code and CC BY 4.0 for datasets. robosuite code uses MIT. MuJoCo uses Apache-2.0. Individual mesh and texture rights remain to be checked. <br>LIBERO 区分代码与数据集许可。机器人网格、物体模型和纹理的具体授权仍需逐项核实。 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [Chinese Zipformer INT8, 2025-06-30](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) | The local ASR engine uses Apache-2.0. A separate license for the [recognition weights](https://huggingface.co/yuekai/icefall-asr-multi-zh-hans-zipformer-large) could not be verified. [Speech setup](tools/setup_voice.sh) also fetches English Zipformer (2023-06-26). The breakfast experiment uses a separate SenseVoice model (2024-07-17). <br>本地识别引擎采用 Apache-2.0，识别权重的独立许可尚未核实。 |
| [PyTorch](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/LICENSE) · [Transformers](https://raw.githubusercontent.com/huggingface/transformers/v5.6.2/LICENSE) · NVIDIA | PyTorch includes BSD-style terms. Transformers uses Apache-2.0. NVIDIA supplies separate [CUDA](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) agreements. <br>推理库与 NVIDIA 组件分别适用各自的许可及软件协议。 |
| [Mesa](https://docs.mesa3d.org/license.html) · [WenQuanYi Zen Hei](https://metadata.ftp-master.debian.org/changelogs/main/f/fonts-wqy-zenhei/fonts-wqy-zenhei_0.9.45-8_copyright) · [DejaVu](https://dejavu-fonts.github.io/License.html) | Mesa core uses MIT, with file-specific terms. WenQuanYi lists GPL-2 with the font embedding exception and the M+ Fonts License. DejaVu publishes its own font notices. <br>LIBERO 和 RoboTwin 的 CPU 离屏渲染使用 Mesa。[排版工具](tools/v05/display.py)可从系统加载 DejaVu Sans Mono。使用其他系统字体时请按实际字体核对条款。 |
| [PyAV](https://raw.githubusercontent.com/PyAV-Org/PyAV/v16.1.0/LICENSE.txt) · [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | The wrappers use BSD-3-Clause and BSD-2-Clause respectively. [FFmpeg terms](https://ffmpeg.org/legal.html) depend on the build, including GPL components such as libx264. <br>编码工具按实际构建核对许可。仓库未附 FFmpeg 或 x264 二进制文件。 |

## Before public distribution · 公开分发前

- Confirm the project code license and redistribution rights for voice synthesis outputs, audio prompts, renders and model responses. 确认项目许可，核对语音、画面素材与模型输出的分发权。
- Check required scene credits, ASR and checkpoint terms, and codec notices for the actual distribution. 核对场景署名、识别权重、模型权重及编解码条款。
- Inspect export copies for private paths, identifiers and credentials. Keep sealed recordings unchanged. 检查拟公开的导出副本是否含私有路径、身份标识或凭证，保留原始封存记录。
- Review optional [Qwen4 checkpoint](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and processor terms separately. The optional DeltaNet kernel uses NVRTC from the CUDA packages. 可选模型和处理器的许可需单独核对。
