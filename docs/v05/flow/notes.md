# LIBERO 移动托盘

[原速播放](index.html) · [模型输入和流式输出](trace/libero.json) · [末次抓取审计](evidence/libero-3-audit.json)

同一场景、语音、GPT-6.3 Astra 和 MuJoCo。每行只有一次运行。默认入口保留第 1 回合的控制方式。第 2、3 回合使用可选的 `--flow`。

| 回合 | 识别完成到新动作首个物理采样 | 改口后动作间等待 | 等待次数 | 跨回复推理重叠 | 稳定抓取 |
|---|---:|---:|---:|---:|---|
| 1 原版 | 3.218 s | 10.69 s | 3 | 0 s | 通过 |
| 2 初版并行 | 6.986 s | 21.87 s | 2 | 0.241 s | 通过 |
| 3 保留视觉上下文 | 3.206 s | 20.82 s | 2 | 0.418 s | 通过 |

等待从第一个保持指令的物理采样算到下一条运动的首个物理采样，不含首次接管和结束后的保持。跨回复重叠按实际推理区间和上一条运动区间的交集计，含被撤销的请求。

第 3 回合，第 6 次请求提前推理，但视觉校验拦下了旧落点。第 8 次请求在上段结束前约 32 ms 提交，推理开始时上段已结束。最终 6 个动作来自第 8 次回复，中间没有等待。动作间累计等待仍明显长于原版。录音按原速输入实时识别器，增量识别只用于准备上下文，最终文字确认前没有新动作权限。

离线复核已有记录可运行 `python3 -m tools.v05.libero.continuity "$V/runs/libero/attempt-3"`，不启动仿真或模型。

实现参考了 [PyRUA-Duplex 的执行期推理](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/duplex_runtime.py#L940-L1030)、[Making RUA Fast 的姿态和速度参考](https://github.com/fast-rua/making-rua-fast/blob/31199fc2e7154d96ed7731cc0c96e826104120c1/robotd/core/references.py#L84-L187) 与 [RoboParty 的流式控制示例](https://github.com/Roboparty/skydive-RUA/blob/1162e7deb6f377b42fee837567d9fdea63e5defd/examples/stream_control.py#L17-L65)。
