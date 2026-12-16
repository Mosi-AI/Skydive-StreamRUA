# StreamRUA Bench · 2026-12-16 实测

这份记录只涵盖 v0.2 的历史技能控制器。当前版本见[模型直接输出动作的实验与失败记录](actions.md#evidence)。

[离线交互回放](showcase/StreamRUA.html) · [运行与核验](README.md) · [原生环境细节](native.md)

机械臂已向洗发水瓶靠近 **11.07 毫米** 时，指令改成抓玩具车。Astra 收到当前图像，输出 `APPROACH B`。第 34 步机械臂交接，拿到该步的新画面后，模型才下发 `GRASP B` 和 `LIFT B`。这次后续推理期间，机械臂又实际移动了 22 步。车抬升 **10.13 厘米**，原生任务在第 135 步成功终止。原始目标就是车，本轮没有更改奖励标签。

## 离线页面中的五个回合

下表为页面内可逐步查看的样本。时延从控制器收到第二条指令起算，单位为毫秒，取整。不同设备、引擎和 API 延迟都会影响结果。单次样本不能用于排名。

| 场景与模型 | 改口后从哪步接管 | 首段 | 首行 | 接管 | 确认转向 | 任务结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| RoboDojo 原生 · Astra | 6 → 34 | 5609 | 5609 | 5670 | 6132 | 车抬升 10.13 cm |
| RoboTwin 原生 · Astra | 8 → 59 | 4969 | 4970 | 5003 | 5216 | 红块抬升 13.40 cm |
| LIBERO 原生 · Astra | 6 → 116 | 5435 | 5435 | 5500 | 5688 | 目标纸盒入篮 |
| RoboDojo 移植 · Astra | 16 → 97 | 4966 | 4966 | 5012 | 5171 | 车抬升 14.15 cm |
| RoboDojo 原生 · Fast-RUA-4B-SFT，GPU | 6 → 11 | 531 | 701 | 875 | 1308 | 车抬升 10.13 cm |

前四场采用 `--staged`。新指令的第二次看图推理与运动分别重叠 22、48、99、84 个完整控制步。第五场使用默认完整计划与独立复核，在本次回答的最后一段文本到达前已开始执行。部分 Astra 请求在一个控制周期内收到了所有动作文本。首行可用、控制器接手、实际转向是三个不同的事件。视频按仿真时钟播放。首场 5.4 秒仿真运动对应 31.55 秒主机时间。

用 [staged.json](../../experiments/bench/staged.json) 重跑 CPU 仿真三例。原生两例需要[启动 Isaac 服务](native.md)后执行下方命令。将 `MODEL_CARD` 设为可用的独立推理卡编号。原始试验使用两张分别隔离的 RTX 4090。

```bash
./run.sh bench suite experiments/bench/staged.json
./run.sh bench run robodojo --backend isaac --model astra --case switch --trigger-mm 10 --staged
./run.sh bench run robodojo --backend isaac --model 4b --case switch --trigger-mm 10 --device "$MODEL_CARD" --timeout 360
```

## 对照与审计

- Astra 完整计划模式下，RoboTwin、LIBERO、RoboDojo 移植版分别运行一次正向、反向、连续和无改口，共 12/12。再做三次图上字母互换，3/3。原生 RoboDojo 独立完成相同五项，5/5。四组连续改口中，实际控制序列都是 v1、v4，过期抓取为零。这里的分母只包括指定的对照计划。
- 保留同一指令和场景，交换图上的字母，模型对同一物体的选择也翻转。原生 RTX 重新渲染会有像素差异。另取同一张原始 RGB 固定像素，分别询问两个物体、各做两种标签映射，四次独立 Astra 调用均选对。这四次只计视觉判断，不能增加物理成功数。
- 完整回合做文件摘要检查、动作与控制归属重算、视频逐帧解码及无模型物理重放。原生第一组五项对照的 661 个物理状态全部精确复现。澄清动作格式提示后，再次从头运行五项对照，5/5 通过，647 个物理状态全部一致。RTX 像素哈希不同，后一次重放中，各模型输入图的平均绝对误差均低于 2.40，满量程 255。
- 在浏览器中用自动化输入中文自由文本改口，分别完成红块抓取和原生玩具车抓取。这里验证的是网页输入通路，未做真人操作实验。

## 模型覆盖

[权重表及下载校验](hf.md)列出确切版本。以下每个通过项均至少完成一次实际物理改口及重放。样本分别运行，复现时可按 [local.json](../../experiments/bench/local.json) 修改设备。没有执行每种模型与每个环境的交叉评测。

| 模型 | 通过的场景示例 | 说明 |
| --- | --- | --- |
| GPT-6.3 Astra | 四种环境 | Codex 图像请求和增量输出 |
| Fast-RUA-4B-SFT | LIBERO 反向、原生 RoboDojo 正向 | CPU 与 GPU 都跑过原生，CPU 版有等待与暂停 |
| Fast-RUA-9B-SFT | LIBERO 回指首个物体 | 本地 GPU |
| Fast-RUA-27B-SFT、27B-RL、27B-Real | RoboTwin | CPU，关闭独立复核，三个版本各一次 |
| Fast-RUA-Qwen4-35B-A3B-SFT | RoboTwin | CPU，关闭独立复核 |
| Qwen3.5-2B | LIBERO 连续改口、原生 RoboDojo 分阶段正向 | 在原生环境用 CPU 推理，接管 11.59 秒，另有 1.02 秒仿真暂停 |
| InternVL3.5-2B-HF | RoboTwin 正向 | 通用视觉模型 |
| Qwen3-VL-2B-Instruct、Qwen3.5-0.8B | RoboDojo 移植版 | 通用视觉模型，其他场景有失败 |
| SmolVLM-500M | 接入并尝试，未通过 | 完整计划和分阶段模式都在 RoboTwin 输出不符合格式的动作，接触前停止 |

Qwen3-VL-2B 和 Qwen3.5-2B 是两个独立的通用模型。Qwen3-VL-2B 一次原生反向试验先选错物体，前后都选了 A。即使最终抬起瓶子，也没有完成改目标，判为未通过。

27B 与 35B 在 CPU 上的单次接管约 22 至 68 秒，均有等待。小模型首行格式错误、前后两次判断不同和旧推理退出慢都会造成失败。原生环境有一次通用 Qwen3-VL-2B 抬起瓶子却没有在最终推理期间继续运动，计作物理通过、流式未通过。还有一次 4B 只返回字母，解析器拒绝后改清楚提示词再测。调试期间保留了服务中断、环境重置失败和校验器版本不一致的记录。兼容的 SSE 接口做过本地协议测试，未把协议测试计作在线模型完成任务。

## 结果边界

开发期间收录 75 次控制器启动，包含调参、主动停止、对照和重试。60 次通过，2 次完成物理过程但未通过综合检查，13 次中止。全部 62 次跑完的回合都解码了录像并做了独立物理重放。中止记录仅核对已保存文件的摘要。这些数量用于核对证据完整性，包含同一配置重复运行，不能据此估算成功率。

真实物理仿真，固定任务和少量物体。机器人没有使用真实硬件。模型决定目标字母，动作顺序由语法约束。控制器使用人工标记、环境专用轨迹与夹爪控制。RoboTwin 和 RoboDojo 还使用仿真物体位姿。原生 RoboDojo 选瓶子时在首次抓取前改变内存中的目标标签，保留原版物理、接触求解与终止逻辑。RoboTwin 只抓一个方块，没有完成整套堆叠。所有数据都属于自定义任务，不能作为官方分数。

## English summary

The offline file contains four real simulated changes of target with Astra
and one GPU run with Fast-RUA-4B-SFT. Select a run, choose English, then
jump to the edit. Results cover a single layout per illustrated scene.
Reversing labels and asking about the same unmodified camera image supports
visual target selection. The action grammar, markers, joint commands and
physical checks are environment-specific. All six pinned Fast-RUA models
and four general vision models completed at least one recorded change.
The separate SmolVLM attempt failed validation. Control latency, motion
and waiting differ substantially across inference devices and simulators.
