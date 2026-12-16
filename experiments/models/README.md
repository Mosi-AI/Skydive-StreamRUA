# Fast-RUA checkpoints and experiments · 模型与实验

[Local 9B demo](../../README.md) · [中文首页](../../README.zh-CN.md) · [Assisted 4B reference](../../REFERENCE.md) · [4B 参考实验](../../REFERENCE.zh-CN.md) · [Third-party terms](../../THIRD_PARTY.md)

The [Fast-RUA-9B-SFT checkpoint](9b.json) powers the mixed speech and text demo. This directory also provides separate experiments with [9B and 35B checkpoints](https://github.com/roboterax/Fast-RUA#model-checkpoints) on the reference scene. The reference suite stays pinned to 4B. Model identity, the weight hashes, adapter source hashes and device assignments are saved separately. D10 is reserved for the reference comparison.

[Fast-RUA-9B-SFT](9b.json) 用于首页的语音与文字混合演示。这里另有 9B 和 35B 在参考场景中的独立实验。参考实验固定 4B。每种模型分别记录身份、权重哈希、适配源码摘要与设备绑定。D10 仅供 4B 正式对照使用。

## RGB-D decisions and checks · 相机决策与复核

The [camera interface](../../docs/CAMERA.md) also supports independent 9B replicas or a 9B decision model plus a 4B action writer. [Compare the three checkpoints](http://127.0.0.1:8080/camera.html?lang=en#models) on the same 23 image-and-text questions. The required output is two letters separated by a space. Exact scores were 19/23 for 4B, 23/23 for 9B and 19/23 for 35B. These are CPU calls, FP32 for the dense models and BF16 for the sparse model, with checkpoint-specific chat templates. Six questions use just two views of a held carton. This is a small test of recognition and instruction following. The 35B checkpoint did not drive the RGB-D recordings. The four-card 35B experiment below shards a **single** checkpoint.

[相机模式](../../docs/CAMERA.zh-CN.md)支持多个独立 9B 副本，也可用 9B 做决策与复核、4B 写动作。[三种模型对比](http://127.0.0.1:8080/camera.html?lang=zh#models)使用同样的 23 张图文问答记录，要求两个大写字母之间保留一个空格。4B、9B、35B 严格匹配分别为 19、23、19。稠密模型在 CPU 用 FP32，稀疏模型用 BF16，保留各自的对话模板。6 道持物问题只用了两幅不同的持物画面。这个小实验检验视觉选择和遵循指令，不能推导抓取成功率。35B 没有控制本次 RGB-D 回合。下文的四卡 35B 是一份模型分片。

After the optional 35B setup and weight download below, run from the project root with sufficient CPU memory. 完成下方 35B 独立环境安装与权重下载后，从仓库根目录执行。请预留足够主存。

```bash
(
  source tools/env.sh
  "$STREAMRUA_HOME/q4/bin/python" -Bu -m experiments.models.camera_qa --output camera-qa-35b
)
```

[4B and 9B records](../../docs/data/camera/pairs.json) · [35B records](../../docs/data/camera/qa35.json) · [Question checker](camera_qa.py)

| Profile | Pinned files | Device layout |
| --- | --- | --- |
| Fast-RUA-9B-SFT | [Manifest](9b.json) · 18,819,722,392 weight bytes | One RTX 4090 per copy. One or four copies. 每张卡一个完整副本，可选单卡或四卡。 |
| Fast-RUA-Qwen4-35B-A3B-SFT | [Manifest](35b.json) · 111,934,455,320 weight bytes | One copy spanning four RTX 4090s. 40,960,917,504 bytes of n-gram embeddings remain on the CPU. 四卡分层放置一个副本，n-gram 表留在主机内存。 |

## Validation status · 验证范围

- **9B** · [All 49 requests](results/cpu9.json) ran with the full checkpoint on CPU in FP32. All 49 visual choices and unconstrained top tokens, 44 complete programs and one recorded prefix matched the 4B run. We compared all 3,689 recorded motion tokens. For D08 v2 the 9B probe continued after the point where 4B was cancelled. Its 70 subsequent tokens have no recorded counterpart. All 45 generated programs parsed. The probe never stepped the simulator.
- **9B** · [全部 49 次输入](results/cpu9.json) 用完整权重、CPU FP32 运行。视觉选择和未约束首选 token 均与 4B 相同。44 段完整动作与 1 段提前取消的前缀共 3,689 个已录制 token 一致。D08 的第 2 版指令在 4B 上被取消，9B 多生成的 70 个 token 没有对照。45 段动作都通过语法解析。此实验未推进物理环境。
- **9B** · [Twelve fresh rollouts](../../docs/data/layouts9.json) used six LIBERO seeds, each with the two candidates in both orders. On CPU, 9B produced the full arm program before execution. Milk reached the basket 12/12 times, with no contact with juice. The logits differed from [4B](../../docs/data/layouts.json). All 1,026 motion tokens including EOS, 3,070 simulation steps and the movie hashes matched. The two reports therefore reference the same six films. This test measures physical outcomes on one task. The films use simulation time.
- **9B** · [独立实跑的 12 个回合](../../docs/data/layouts9.json)覆盖六个 LIBERO 种子，每个种子正反各排一次候选。CPU 先生成完整机械臂程序，再执行。12 次都把牛奶放进篮子，没有碰到橙汁。视觉分数与 [4B](../../docs/data/layouts.json) 不同，1,026 个含 EOS 的动作 token、3,070 个仿真步和视频哈希全部相同，因此两份报告共用六部影片。此项只测一项任务的物理结果，影片按仿真时间播放。
- **9B** · [Late changes while carrying a carton](results/late9.json) used current RGB observations for each of 15 CPU requests. The visual scores differed from 4B on all 15, with the same choices and 1,212 identical motion tokens. The eight trajectories matched across all 2,954 steps. Seven changes triggered and completed. One juice lift passed through the 8 mm trigger between samples. This [offline test](../../docs/PROTOCOL.md) holds the replacement for ten simulation steps after generation.
- **9B** · [持物晚改口](results/late9.json)在 CPU 上用当步画面重新推理 15 次。每次视觉分数都与 4B 有差异，选择和 1,212 个动作 token 一致。八次启动共 2,954 步的轨迹哈希均相同。七次改口触发并完成，另一次橙汁抬升跨过 8 毫米触发区。[离线测试](../../docs/PROTOCOL.md)在生成后将新动作暂存十个仿真步。
- **35B** · The separate install and mapping of 32,075 input tensors passed. We verified each of the three BF16 files against the [manifest](35b.json) and checked [4,096 table rows](results/table35.json) against direct slices of the pinned checkpoint. The check covers the first and last rows of each of the 128 shards. The timing in this file covers only mapping and hook setup.
- **35B** · 独立安装和 32,075 个源张量的映射核验通过。三个 BF16 权重文件逐一通过[清单](35b.json)哈希校验。[查表核验](results/table35.json)逐元素比对了 4,096 行和原始权重切片，包含 128 个分片各自的首尾。该文件中的计时仅涵盖内存映射和查表钩子的设置。
- **35B** · [Twelve fresh rollouts](../../docs/data/layouts35.json) on CPU with BF16 reached the basket in both crop orders for each of the six seeds. The visual scores differed from 4B in all twelve runs. The 1,026 generated motion tokens and the 3,070 physical steps matched. The [viewer](http://127.0.0.1:8080/?lang=en#layout/2/reversed/6) shows one movie for identical trajectories. The simulation started executing after the complete command text arrived.
- **35B** · [12 个独立回合](../../docs/data/layouts35.json)使用 CPU 和 BF16，在六种摆位的两种特写顺序下均将牛奶送入篮中。每次的视觉分数均与 4B 不同，1,026 个动作 token 与 3,070 个物理步一致。[网页](http://127.0.0.1:8080/?lang=zh#layout/2/reversed/6)将轨迹完全一致的录像合并展示。此处先生成完整动作，再进入物理执行。
- **35B** · [Eight late edits](results/late35.json) used the native Qwen4 chat template and full BF16 weights on CPU. The scores differed from 4B for all 15 requests. The choices, 1,212 motion tokens and 2,954 simulated steps matched. Seven edits triggered and succeeded. The lift with 8 mm left in D05 crossed the trigger between samples and counts as a failed start.
- **35B** · [八次持物晚改口](results/late35.json)使用 Qwen4 模板和 CPU BF16 全量权重。15 次视觉分数均与 4B 不同，选择、1,212 个动作 token 与 2,954 个物理步全部相同。7 次触发并成功。D05 在抬升还剩 8 毫米时跨过触发区，计一次失败。
- No closed-loop or latency claims for these profiles are included in the 4B tables. 选配模型的闭环、性能和 4B 结果始终分开。

## 9B in real time · 9B 实时仿真

[D01 · Switch to milk](../../docs/media/gpu-event9-D01.mp4) · [D05 · 抓起后换物](../../docs/media/gpu-event9-D05.mp4) · [D08 · 连续改口](../../docs/media/gpu-event9-D08.mp4) · [Step viewer](http://127.0.0.1:8080/gpu.html?lang=en#event9/D05/143) · [逐步查看](http://127.0.0.1:8080/gpu.html?lang=zh#event9/D05/143)

[Three fresh episodes](../../docs/data/event9.json) used one 4090, BF16 weights and event-driven inference. D01 turned toward milk 847.8 ms after the edit. In D05 the arm took the revised program while holding juice, returned it within 0.29 mm horizontally of its initial position and placed the milk in the basket. D08 decoded 14 tokens for version 2, then superseded it without a single control step. Scripted edits, simulator-assisted measurements and a 20 Hz Cartesian controller were used throughout.

[三次独立实跑](../../docs/data/event9.json)使用单张 4090、BF16 权重和事件驱动推理。D01 在改口 847.8 毫秒后转向牛奶。D05 拿着橙汁接手新程序，把橙汁放回原处，水平误差 0.29 毫米，再将牛奶送进篮子。D08 的第二版指令生成了 14 个 token，随后被替换，没有接管任何控制步。三次实验都由脚本触发改口，使用仿真位姿辅助和 20 Hz 笛卡尔控制器。

| Case | Handover for final edit (ms) · 最后一次交接 | Longest interval (ms) · 整段最长间隔 | Controls · 控制步 | Frames rerendered · 重渲染帧 |
| --- | ---: | ---: | ---: | ---: |
| D01 | 671.2 | 134.1 | 288 | 301 |
| D05 | 615.6 | 68.5 | 470 | 483 |
| D08 | 915.7 | 63.5 | 243 | 256 |

Each case ran once with this configuration. The portable file stores input hashes, scores, original motion token IDs, arrival times, command ownership and all seven controller values at every active step. The first command checks that file with the Python standard library. The second uses LIBERO to replay the controls, verify the state after each step and rerender all 1,040 camera images, including reset and settling. It also checks both crops and measured coordinates for each of the seven model requests. Neither command needs weights or a GPU.

该配置每例只跑一次。记录包含输入哈希、视觉分数、动作 token、逐 token 到达时间、控制归属及每步七维控制值。第一条命令只用 Python 标准库。第二条用 LIBERO 重放七维控制量，逐步核对物理状态，重渲染包含初始与稳定阶段的 1,040 张画面，并核对七次请求各自的两张特写及测量坐标。这两条命令均无需权重或 GPU。

```bash
python3 -B experiments/models/rollouts.py --verify docs/data/event9.json
./run.sh rollouts --verify docs/data/event9.json --all-frames
```

To export a new run, use the directory printed after `Experimental batch` by `experiments/models/run.sh 9b D01 D05 D08 --mode event-1` as `BATCH`. 导出新批次时，将该命令输出的批次目录赋给 `BATCH`。

```bash
./run.sh rollouts --key 9b --batch "$BATCH" --output "$BATCH/event9.json" --inputs "$BATCH/gpu-inputs"
```

## 35B in real time · 35B 实时仿真

[D01 · Switch to milk](../../docs/media/gpu-event35-D01.mp4) · [D05 · 抓起后换物](../../docs/media/gpu-event35-D05.mp4) · [D08 · 连续改口](../../docs/media/gpu-event35-D08.mp4) · [Input and step viewer](http://127.0.0.1:8080/gpu.html?lang=en#event35/D05/146) · [输入与逐步查看](http://127.0.0.1:8080/gpu.html?lang=zh#event35/D05/146)

[Three new runs](../../docs/data/event35.json) used one Fast-RUA-Qwen4-35B-A3B-SFT across four 4090s in `event-1`, with BF16, the graph backend and the text prefix cache enabled. In D01 the arm turned 892.4 ms after the edit. At step 146 of D05, only 14 of the 124 motion tokens had arrived. The gripper returned the juice within 0.16 mm horizontally and put the milk in the basket. In D08 the second version generated 14 tokens and owned zero control steps. The third version took over at step 64. Each case ran once. These timings describe this configuration only.

[三次新运行](../../docs/data/event35.json)用四张 4090 分层加载一个 Fast-RUA-Qwen4-35B-A3B-SFT，使用 `event-1`、BF16、图执行和文字前缀缓存。D01 在改口后 892.4 毫秒转向。D05 第 146 步接手时只生成了 124 个动作词元中的 14 个。机械臂放回橙汁的水平误差约 0.16 毫米，随后把牛奶送入篮子。D08 中第二版生成 14 个词元，实际控制步数为零，第三版在第 64 步接手。每例仅测一次，不能据此给不同规模的模型排速度名次。

| Case | Handover for final edit (ms) · 最后一次交接 | Longest interval (ms) · 整段最长间隔 | Controls · 控制步 | Frames rerendered · 重渲染帧 |
| --- | ---: | ---: | ---: | ---: |
| D01 | 711.1 | 52.2 | 290 | 303 |
| D05 | 759.4 | 57.9 | 479 | 492 |
| D08 | 1,310.0 | 60.7 | 243 | 256 |

The 9B and 35B exports include the exact vision and motion prompts. Select an instruction version to see the scene and both numbered crops, then compare the model's output with the first step that used each line. The three RGB digests are checked against a fresh render in the simulation environment. Both exports use the same PNG for identical pixel arrays.

9B、35B 均保留了完整视觉和动作提示词。展开相应版本可查看全景与两个编号的特写，再逐行对照动作原文和首次生效的步数。仿真环境会重新渲染画面，核对三张输入图的像素摘要。完全相同的像素共用一份 PNG。

```bash
python3 -B experiments/models/rollouts.py --verify docs/data/event35.json
./run.sh rollouts --verify docs/data/event35.json --all-frames
python3 -B experiments/models/gpu35.py --verify experiments/models/results/gpu35.json
```

### Same 49 inputs · 相同的 49 次输入

On [CPU](results/cpu35.json) and [four GPUs](results/gpu35.json), 35B matched the 4B visual choice and raw top token on all 49 requests. All 3,689 available motion tokens matched across 44 complete responses and one cancelled prefix. Subsequent tokens have no reference. The Qwen4 chat template differs. The visual scores can differ too. These are inference checks using recorded observations, separate from the six live simulation runs.

35B 通过 [CPU](results/cpu35.json) 与[四卡](results/gpu35.json)分别推理。两次均复现 4B 的全部 49 次视觉选择和原始首选词元。44 次完整动作和一段取消前缀可比的 3,689 个词元全部一致。取消后的词元没有参考答案。Qwen4 使用独立对话模板，视觉分数也可能不同。这部分用已录制的输入检查推理结果，单独统计六段实时仿真。

The [optimized backend](qwen4_gpu.py) groups expert matrix multiplications and captures a CUDA graph on each ten-layer partition. The cold first line took 2,855.7 ms after model loading. For 44 warm requests the median was 576.6 ms, p95 was 605.6 ms and the maximum was 616.9 ms. Each timer starts before vision processing on a decoded input and ends with the first complete motion line. This includes prompt preparation and transfers between the passes. It excludes image capture, queuing, physics and display. Set `STREAMRUA_QWEN4_BACKEND=stock` to use the original model operations. BF16 arithmetic order can change the scores.

[加速实现](qwen4_gpu.py)把专家矩阵运算分组，每十层所在的卡各捕获一张 CUDA 图。模型加载后，首次动作行耗时 2,855.7 毫秒。随后 44 次为中位数 576.6 毫秒，p95 为 605.6 毫秒，最长 616.9 毫秒。从已解码画面进入视觉处理前计时，直到首行完整动作生成，包含两次推理之间的提示词处理与数据传输，不含取图、排队、物理控制和显示。设 `STREAMRUA_QWEN4_BACKEND=stock` 可切回原始模型算子。BF16 运算顺序变化可能带来分数差异。

## Setup · 安装

Begin in the checkout root with the [prerequisites](../../README.md). Choose assigned, idle GPUs. The commands default to the checkout's `.local` directory. To put model files elsewhere, pass the same absolute `--folder` to download and run. A `--metadata` download checks the small files only. Rerunning a full download reuses complete parts. Leave room for both the final weights and the current temporary shard.

从项目根目录开始，先准备好[系统依赖](../../README.zh-CN.md)。设备号仅填写获准使用的空闲卡。默认安装到项目下的 `.local`。如需改动权重路径，在下载与运行时传入相同的绝对 `--folder` 参数。`--metadata` 仅检查小文件。重新下载可复用完整分块，需为最终权重和正在拼接的临时分片预留空间。

### 9B · Qwen3.5

```bash
export STREAMRUA_GPUS=0,1,2,3
./run.sh setup
python3 experiments/models/download.py 9b --download
python3 experiments/models/download.py 9b
experiments/models/run.sh 9b D01 D05 D08 --mode event-1
experiments/models/run.sh 9b live --mode stream-4
```

Use the model environment for a CPU-only prompt check. FP32 parameters need about 38 GB of host memory. Each test sees the original PNGs and context, with no reference answer in the prompt. `--all` includes the expired version and its retry. The CPU generator runs to completion, even if a recorded reply was cancelled. It never sends an action.

在模型环境中可单独进行 CPU 提示检查，FP32 参数约占 38 GB 主机内存。输入为已录制的 PNG 和上下文，参考答案不进入提示。`--all` 包括过期结果和重试。CPU 推理会生成到结束，即使原录像提前取消了回复。该检查不执行动作。

```bash
(
  source tools/env.sh
  "$STREAMRUA_MODEL_PY" -Bu experiments/models/probe9.py D05/2 D01/2 D04/2 D08/3 D06/2 D03/3
)
```

To reproduce the full CPU check, use a new directory for the log and comparison. The inputs are the released observations. The [comparison tool](prompt_report.py) checks the image hashes, scores, parser, recorded prefix and token positions. 在新目录中复现全部 CPU 检查。对照工具逐次核对图像哈希、候选分数、语法、已保存的前缀和 token 位置。

```bash
(
  source tools/env.sh
  mkdir -p runs
  OUT=$(mktemp -d runs/cpu9-XXXXXX)
  "$STREAMRUA_MODEL_PY" -Bu experiments/models/probe9.py --all --threads 6 >"$OUT/log"
  python3 -B experiments/models/prompt_report.py "$OUT/log" "$OUT/comparison.json"
)
```

Check the published 9B arm programs with only the simulation environment. To repeat inference as well, install the model environment and the checkpoint first, then run the second command in a fresh directory. 单独核验 9B 机械臂程序只需仿真环境。重新推理需先安装模型环境和权重，再用新目录执行第二条命令。

```bash
./run.sh layouts --verify docs/data/layouts9.json
./run.sh layouts --output runs/9b-layouts --model 9b --threads 6
./run.sh late --verify experiments/models/results/late9.json
./run.sh late --output runs/9b-late --model 9b --threads 6
```

### 35B · Qwen4 MoE

The [separate environment](qwen4-requirements.txt) pins Python 3.11.18, PyTorch 2.9.1+cu128 and Transformers 5.26.0. The 4B and 9B model environment stays unchanged. Review [the processor loader](qwen4.py) and the three upstream Python files before running this profile. Their exact bytes are checked against the manifest. The optional worker executes that code locally and requires a trusted source.

[独立环境](qwen4-requirements.txt) 固定 Python 3.11.18、PyTorch 2.9.1+cu128 和 Transformers 5.26.0。4B、9B 的环境不受影响。使用前请审阅[处理器加载器](qwen4.py)与三个上游 Python 文件。该进程先校验源码的完整哈希，再在本地执行。仅使用可信来源。

```bash
export STREAMRUA_GPUS=0,1,2,3
./run.sh setup sim
experiments/models/setup.sh
python3 experiments/models/download.py 35b --download --metadata
python3 experiments/models/download.py 35b --download
python3 experiments/models/download.py 35b
(
  source tools/env.sh
  "$STREAMRUA_HOME/q4/bin/python" -B experiments/models/check_table.py
)
STREAMRUA_ACTOR_PREFIX=reuse experiments/models/run.sh 35b D01 D05 D08 --mode event-1
```

To repeat the inference check on four idle GPUs after setup, run the following from the project root. 安装后，从项目根目录使用四张空闲卡重复推理核验。

```bash
source tools/env.sh
mkdir -p "$STREAMRUA_RUNS"
"$STREAMRUA_HOME/q4/bin/python" -Bu experiments/models/gpu35.py --run "$STREAMRUA_RUNS/check-35b"
```

[The loader](moe.py) assigns ten decoder layers to each card and keeps the input and vision tower on the first card. It binds the final mixer and output head to the fourth card and checks every tensor's name, shape and dtype. Each request owns a private incremental cache. Select `event-1` or `stream-1` for one replica. `stream-4` would require four such replicas, so that combination is rejected.

[加载器](moe.py) 每卡布置十个解码层，视觉与输入放第一张卡，最终混合层与输出头放第四张卡。它检查每个张量的名称、形状和精度。每个请求持有独立的增量缓存。`event-1` 和 `stream-1` 中的 1 指一个副本。此模型一个副本已用满四张卡，不支持 `stream-4`。

The 128 embedding shards occur in lexical order in one file. A CPU memory map and a lookup hook translate each logical row into its physical file offset. This avoids a second 40.96 GB allocation. The operating system can still cache that many bytes as pages are read. Use fast local storage and keep the checkpoint unchanged while loaded. The mapped module is for inference only. Saving it without the hook would permute the rows. [Check the table](check_table.py) against 4,096 individual rows including both edges of every shard.

128 个嵌入分片按字符串顺序存放在同一个文件中。CPU 通过内存映射读取，查表前按文件偏移换算行号，省去一份 40.96 GB 的连续副本。操作系统仍可能缓存等量的文件页。建议使用本地高速存储，模型运行期间不要修改权重文件。该映射只用于推理，脱离行号换算直接另存会打乱行序。[查表自检](check_table.py) 对照文件核验 4,096 行，包含每个分片的两端。

An experimental text cache is available with `STREAMRUA_ACTOR_PREFIX=reuse`. The default is off for 35B. The worker checks all 585 fixed tokens and the following role boundary, keeps the first 576 tokens in complete DeltaNet chunks and copies the immutable snapshot for each request. The snapshot contains attention, compression, convolution, recurrence and n-gram state. The trailing nine tokens, current measurements and goal are evaluated every time. No visual features carry over. [The paired CPU check](check_prefix.py) fixes the target to the original 4B choice and generates two fresh 35B motion programs for each request. It times the first token and the first parsed command separately. The first pair builds the cache. The next eight alternate the order of the two runs.

35B 可选 `STREAMRUA_ACTOR_PREFIX=reuse` 实验性文字缓存，默认关闭。进程先核对全部 585 个固定 token 和下一段角色边界，再按完整的 DeltaNet 分块保留前 576 个 token。快照包含注意力、压缩、卷积、循环和 n-gram 状态，每个请求独立复制。最后九个 token、当前测量值和目标全部重新计算。图像特征不跨请求复用。[CPU 配对测试](check_prefix.py)把目标固定为录制时 4B 的选择，用 35B 各自重新生成两份机械臂程序，分别统计首个 token 和首条完整指令的时间。首组建立缓存，后八组交替运行顺序。

[All nine pairs](results/prefix35.json) produced identical token sequences. On six CPU threads, median time to the first complete motion line over the eight warm pairs fell from 32.62 s to 10.61 s. Time to the first token fell from 29.07 s to 6.88 s. These timings cover text decoding alone. They exclude vision, control and the initial cache build.

[九组原始记录](results/prefix35.json)中，两种设置产生的动作 token 逐个相同。六线程 CPU 上，八次缓存命中的首条完整动作中位耗时从 32.62 秒降到 10.61 秒，首个 token 从 29.07 秒降到 6.88 秒。计时范围仅含文字解码，不含视觉、控制和首次建缓存的耗时。

### Checking the 35B inputs on CPU · 在 CPU 上检查 35B 输入

The Qwen4 processor wraps the same user text with its own non-thinking chat template. We checked that wrapper on all 49 recorded prompts, and round-tripped all 45 saved motion sequences through the Qwen4 tokenizer. Those are processor checks. The following commands run fresh BF16 inference with the full checkpoint. Reserve at least 128 GB of available host memory for one run, including file cache, and run one job at a time.

Qwen4 处理器将同一段用户内容放入自身的非思考模式模板。已核对 49 次录制输入的模板，并验证 45 段动作 token 经过 Qwen4 解码再编码后保持一致。以上仅验证处理器。以下命令用完整权重进行新的 BF16 推理。建议为一次运行预留至少 128 GB 可用主机内存，含文件缓存，依次运行。

```bash
(
  set -e
  source tools/env.sh
  OUT=$(mktemp -d "$STREAMRUA_HOME/probe-35b-XXXXXX")
  "$STREAMRUA_HOME/q4/bin/python" -Bu experiments/models/check_prefix.py --output "$OUT/prefix.json"
  python3 -B experiments/models/check_prefix.py --verify "$OUT/prefix.json"
  "$STREAMRUA_HOME/q4/bin/python" -Bu experiments/models/probe9.py --model 35b --all --threads 6 >"$OUT/log"
  python3 -B experiments/models/prompt_report.py --model 35b "$OUT/log" "$OUT/comparison.json"
  "$STREAMRUA_HOME/q4/bin/python" -Bu experiments/models/phrasing.py --model 35b --output "$OUT/wording.json"
)
./run.sh layouts --model 35b --threads 6 --output runs/35b-layouts
./run.sh layouts --verify docs/data/layouts35.json
./run.sh late --verify experiments/models/results/late35.json
./run.sh late --model 35b --threads 6 --output runs/35b-late
```

## Editing an instruction · 换个说法

The console sends Mandarin text for each suggested action. We checked wording on the original full frame and two close-ups from each request, with its previous instruction, pause state and grasp. Only the wording changes. The CPU tests used FP32 for 4B and 9B, BF16 for 35B. These are choice checks with no control steps.

控制台的建议按钮发送普通话文字。测试保留相应请求的全图、两张特写、前一条任务、暂停与抓持状态，只改用户说法。CPU 推理中，4B、9B 使用 FP32，35B 使用 BF16。本项只检查所选动作，不推进仿真。

| Inputs · 输入 | 4B | 9B | 35B |
| --- | ---: | ---: | ---: |
| Initial wording including the earlier buttons · 首轮说法，含旧按钮 | 21 / 24 | 19 / 24 | 23 / 24 |
| Three requests to resume on three frames · 三种继续说法各试三帧 | 7 / 9 | 5 / 9 | 8 / 9 |
| Return or deliver on eight grasp frames · 持物时放回或送入篮子 | 16 / 16 | 16 / 16 | 16 / 16 |

All misses led to a question. For example, all three models asked for clarification on “我说错了，改成另一盒。” while moving toward the juice. Specify the carton if that happens. For pause recovery, “请解除暂停，恢复之前的任务。” produced the resume choice in all nine checks. The follow-ups reuse some initial examples and informed the button text. These small groups cannot estimate general language accuracy.

未命中的情况都转入询问。例如向橙汁移动时输入“我说错了，改成另一盒。”，三个模型都需要澄清。这时可以直接说出物品名称。暂停后输入“请解除暂停，恢复之前的任务。”，三个模型在三张画面里都选择恢复。后两组复用了部分首轮样例，结果用于调整按钮文字，不能据此推算通用语言准确率。

[Inputs and expected options](utterances.json) · [Raw scores and selections](results/phrasing.json) · [Reproduction code](phrasing.py)

Each input lists the recording, request version, new text, accepted option IDs and group label. Either `0` or `6` requests clarification. The model never receives the answer key. The first command audits saved scores. The second uses installed 4B weights for nine fresh forwards. Select `--model 9b` for 9B. For 35B, use `--model 35b` in the separate Qwen4 environment. Omit `--group` to run every group.

每条输入依次列出录像、请求版本、说法、允许的选项编号和标签。`0` 和 `6` 都表示询问。模型看不到预期答案。第一条命令核验已有分数。第二条用已安装的 4B 重跑九次前向。换 9B 时选 `--model 9b`，35B 在独立的 Qwen4 环境中选 `--model 35b`。去掉 `--group` 重跑全部组。

```bash
python3 -B experiments/models/phrasing.py
(
  source tools/env.sh
  mkdir -p runs
  OUT=$(mktemp -d runs/phrasing-XXXXXX)
  "$STREAMRUA_MODEL_PY" -Bu experiments/models/phrasing.py --model 4b --group resume --output "$OUT/observations.json"
)
```

## Replay · 重放

Set `RUN` to a single printed episode directory. Verification checks the profile, control stream and physical states without loading the checkpoint. Keep the entire experiment directory locally. Use a separate process and a fresh episode for another profile.

把 `RUN` 设为单个回合的输出目录。重放不加载权重，会核对模型身份、动作流与物理状态。完整实验目录保留在本地。更换模型时另起进程和回合。

```bash
experiments/models/run.sh 9b --verify "$RUN" --all-frames
```

Replace `9b` with `35b` for a recording from that model. For speech, add `./run.sh setup voice` before the first voice case. 35B 录像使用 `35b` 核验。包含语音的案例还需提前执行 `./run.sh setup voice`。
