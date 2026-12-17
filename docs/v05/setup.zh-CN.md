# 在本地查看和复核 v0.5

[English](setup.md) · [系统设计](research.zh-CN.md) · [计时与局限](timing.zh-CN.md)

## 只看成片

在包含 v0.5 的克隆根目录，使用 Linux、Bash 和 Python 3.10 以上版本。以下操作无需登录模型、下载权重或启动仿真。

```bash
./run.sh v05 verify
./run.sh v05 budget
./run.sh v05 preview 8135
```

浏览器打开 `http://127.0.0.1:8135/`，拖动时间轴查看同一时刻的输入图、语音、模型原文和实际动作。服务仅绑定回环地址，只读提供 `docs`。远程开发可通过 SSH 本地转发该端口。`verify` 核对影片、录音、输入图摘要、指令归属、审计摘要和接管时间。原始关节及接触二进制留在私有记录目录，物理复核另需对应环境。

## 运行前准备

这一步仅用于复核私有记录或启动一次新任务。参考平台为 Ubuntu 22.04 x86-64，使用 `uv`、Git、系统编译工具和独立的 Python 环境。在新的开发目录中设置私有缓存和固定的登记根目录。每个任务最多三个回合，注册后包括失败和中断均占用名额。保持同一个登记根目录。

```bash
umask 077
export V="$(dirname "$PWD")"
export VL="$PWD/.local/v05"
export V05_REGISTRY="$V/runs"
export STREAMRUA_HOME="$PWD/.local"
export CUDA_VISIBLE_DEVICES=""
```

**已有只读安装。** 可直接设置 `STREAMRUA_ASR_PY`、`STREAMRUA_ASR_DIR`、`V05_LIBERO_HOME`、`STREAMRUA_MESA`、`ROBOTWIN_HOME` 和 `V05_DOJO_PY`。这些变量分别指向语音解释器、中文 Zipformer 目录、原生仿真安装、含 `usr/lib` 的 Mesa 目录、双臂安装和桌面客户端解释器。跳过已满足的安装步骤。不要在旧目录执行安装。

**新安装。** 语音复用既有安装器，双臂使用 SAPIEN 与 CPU Vulkan，第三行准备 OSMesa 和离线媒体工具。只安装所需的组件。

```bash
./run.sh v04 setup voice
./run.sh v04 setup robotwin
./run.sh setup sim
```

**LIBERO。** 使用固定版本 Fast-RUA 的仿真接口和 LIBERO-PRO 资产。v0.5 的模型读取 RGB-D 与本体测量，这条路线无需 SAM3 权重。下列安装只可向全新目录写入。后续终端也要设置 `V05_LIBERO_HOME`。

```bash
export V05_LIBERO_HOME="$VL/libero-native"
(
  set -eu
  unset SETUP_DIR SRC_TARBALL_DIR SRC_DIR ASSETS_DIR CONFIG_DIR LOG_DIR FORCE_REINSTALL
  unset MUJOCO_GL PYOPENGL_PLATFORM LIBERO_CONFIG_PATH PYTHONPATH
  mkdir -p "$VL"
  mkdir "$V05_LIBERO_HOME"
  export UV_CACHE_DIR="$VL/uv" UV_PYTHON_INSTALL_DIR="$VL/python"
  export XDG_CACHE_HOME="$VL/cache" PIP_CACHE_DIR="$VL/pip"
  upstream="$V05_LIBERO_HOME/upstream"
  rev=51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd
  git init -q "$upstream"
  git -C "$upstream" fetch --depth=1 https://github.com/roboterax/Fast-RUA.git "$rev"
  git -C "$upstream" checkout --detach "$rev"
  uv python install --no-bin 3.11.18
  export BASE_PY="$(uv python find --managed-python 3.11.18)"
  export VENV="$V05_LIBERO_HOME/sim" DATA_DIR="$V05_LIBERO_HOME/pro"
  bash "$upstream/harness/scripts/setup/setup_libero.sh"
  uv pip install --python "$VENV/bin/python" -r requirements/v04-libero.txt
)
```

**RoboDojo。** 下面仅安装 CPU 客户端。[原生 Isaac Sim 5.1 工作进程](dojo.zh-CN.md#复核与复现)另需 RoboDojo 资产、材质缓存、隔离的单张空闲 RTX 卡和单次本地套接字。不得连接其他已运行的服务。

```bash
uv venv --python 3.10 "$VL/dojo/client"
uv pip install --python "$VL/dojo/client/bin/python" -r requirements/robodojo-client.txt
```

**可选的无损编码加速。** 仅给新建的客户端环境安装。下例使用单独的桌面客户端，与此次编码对照相同。最后一行只用于已有双臂记录的读者，输出路径必须不存在。它无需 SAPIEN 或新的任务回合。

```bash
uv venv --python 3.10 "$VL/codec"
uv pip install --python "$VL/codec/bin/python" -r requirements/robodojo-client.txt isal==1.8.0
export V05_DOJO_PY="$VL/codec/bin/python"
"$V05_DOJO_PY" -B -m tools.v05.png_profile "$V05_REGISTRY/twin/attempt-1" "$VL/twin-encoding.json"
```

## 离线预检

```bash
./run.sh v05 doctor libero
./run.sh v05 doctor twin
./run.sh v05 doctor dojo
```

每条命令只查所选环境。预检查找 `codex` 可执行文件，核验 Zipformer 四个文件和有声输入摘要，列出依赖版本。它不检查模型授权、不连接 Kit、不分配回合。演示所用硬件已存在独立运行时，本次验证了这些安装上的预检，未重新下载全部依赖。

## 启动或审计一次任务

以下 **run 会消耗一个名额**。只选一个场景，使用已获授权、可访问 `gpt-6.3-astra` 的 Codex 服务。推理通过两个临时只读会话进行，会向服务发送当前与历史观测和已听到的指令。仅可用于仿真。`--serial` 关闭提前预热和逐行早执行，等识别定稿后再中断，另占一个名额。

```bash
./run.sh v05 budget
./run.sh v05 run libero
```

原始数据位于 `$V05_REGISTRY/<scene>/attempt-N`。保留 `ticket.json`、音频、`queries`、事件、关节、深度、物理样本、失败信息和 `receipts.json`。下面的只读审计需要已有记录，验算指令、物理条件，并用相同语音模型离线重播。已有安装可直接执行本步。

```bash
./run.sh v05 audit libero "$V05_REGISTRY/libero/attempt-1"
```

[移动滑台](libero.zh-CN.md) · [双臂交接](twin.md) · [桌面撤销与恢复](dojo.zh-CN.md)
