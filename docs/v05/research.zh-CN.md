# v0.5 的实时交互设计

[English](research.md) · [LIBERO](libero.zh-CN.md) · [RoboTwin](twin.md) · [RoboDojo](dojo.zh-CN.md)

用户能感知到两个不同的等待。第一段从听到改口到旧动作中断。第二段从语音识别完成到新指令真正驱动物理关节。对持物双臂还要问一句，究竟是哪只手在动。v0.5 分开记录这几个时刻。

## 参考实现与取舍

| 参考 | 阅读到的实现 | 在这里的处理 |
| --- | --- | --- |
| [PyRUA-Lean Duplex 控制循环](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/duplex_runtime.py) | 分段执行、提前准备下一轮、失效后撤回 | 每次请求记录指令版本、相机步和模型增量。整行合法才进入队列。预热请求没有执行权限。 |
| [语音处理](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/voice.py) | 意图门控与完整转写可以分工 | 固定任务在首个有声包取消推理，Zipformer 的正式结果才进入决策。环境噪声或无关说话可能导致误停。 |
| [配置与视觉窗口](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/config.py) | 视觉高低水位、可选跨轮预取、默认启用部分视觉伺服和异常响应 | 保留首帧和已听到的语音。按服务端用量限制会话。位姿修正、选手、闭爪和重试由模型负责。 |
| [SkyRUA 的驱动](https://github.com/HexaFuture/SkyRUA/blob/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/motion/driver.py) | 双臂分别保存驱动量，夹爪指令与实测间距分开 | 双臂交接中，未选中的手保持最后生效的寄存器。改口后不自动补抓、松开或追赶旧终点。 |
| [SkyRUA 的交互结构](https://github.com/HexaFuture/SkyRUA/tree/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/board) 和 [几何投影](https://github.com/HexaFuture/SkyRUA/blob/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/vision/rgbd.py) | 会话、相机和执行服务分离。RGB-D 投影属于其真实相机路径 | v0.5 三个定制任务显式使用各自仿真传感器。给模型可见表面和编码器。展示相机、接触和物体状态走独立记录通道。 |

参考仓库各自的可选配置不能当成本项目已经运行的能力。这里没有在真实机械臂上实验，也没有通过替换控制器来复现上游演示。

## 一次改口怎样生效

1. [语音线程](../../streamrua/v05/hearing.py)按原始采样率投递 PCM，保留每个包到达和部分转写时间。首次有声触发取消信号，物理线程在可用边界清掉尚未执行的旧动作。已经进入求解器的子步仍会结束。
2. [单一物理写入者](../../streamrua/v05/session.py)保持环境推进。各环境依照自己的执行协议保持实测姿态或上次驱动。标记中断只表示不再推进旧程序，夹具仍可能有惯性。
3. [相机](../../streamrua/v05/evidence.py)按控制步去重，固定最初观测。每个新步重读深度和编码器。RGB 字节及分辨率匹配才能复用 PNG。视觉输入和记录编码使用独立队列，写入拥堵会施加背压。
4. [模型工作线程](../../streamrua/v05/model.py)将两个独立通道用于正式请求和观测预热。取消的历史不能恢复。已完成且服务端允许续接时才复用上一轮。跨轮图像仅在当前 RGB 摘要与同一会话的上一张完全相同时省略。
5. 识别完成后才发送含新指令的正式请求。若旧会话失效，[显式记忆](../../streamrua/v05/protocol.py)恢复首图、已听到的话、真正开始的动作、失败信息和当前传感器读数。预测中的未来语句没有进入动作协议。
6. 模型输出按换行解包。先做语法、范围和环境规定的 IK 校验。通过后即可在控制边界启动，后续输出可以继续流入。拒绝信息原样回传，观察和恢复由模型选择。
7. [离线核验](../../streamrua/v05/audit.py)从原声重做识别，拼接模型增量，查找每条驱动的原始行和第一条物理采样。环境评分另读刚体和接触证据。观众端可直接定位这些时刻。

## 怎样比较

[Duplex 的 RT-Bench 报告](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/docs/PYRUA_DUPLEX.md#rt-bench)给出的改口到下一次工具调用平均为 0.567 秒，配对基线为 2.303 秒。移动目标组为 13/15，物体移动约 5.70 至 5.85 厘米。这里测量的是语音识别结束到求解器应用动作，以及物体实际转向。输入、任务、模型、分母与计时端点均有差别，不能根据这些数值宣布超越 Duplex。

单回合里可以精确比较首行到达、物理生效与整段模型回复结束的先后，也可以对同一相机帧比较处理算法。不能据此推断多回合成功率或完整串行系统的速度。v0.4 原有的配对结果保留在[历史验证](../v04/validation.zh.md)。
