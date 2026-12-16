# Fast-RUA-4B arm runs · 直接控制逐次记录

[Explore individual runs](../runs.html) · [逐次 CSV](attempts.csv) · [Motion and physics details](attempts.json) · [Original decoder comparison](stock.json)

These are the standalone scripted attempts, including pilots, all three arm protocols and four launches that failed before a reset. Each real episode used one scene and a fixed seed. The [selected recordings](selection.json) and the three long takes have [step traces](traces/manifest.json). The D10 rows here were single-mode pilots. The paired campaign and browser sessions are counted separately.

此处单列全部独立脚本尝试，包括三版控制协议、先导试验，以及未能初始化仿真的四次启动。每个真正运行的回合只使用一张桌面和固定种子。D10 的三行只做单模式预检，同机配对和浏览器实测另行统计。

| Case | Starts | Pass | Failed after trigger | Untriggered | Startup error | Native true |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D01 | 5 | 4 | 0 | 0 | 1 | 4 |
| D02 | 2 | 2 | 0 | 0 | 0 | 0 |
| D03 | 2 | 2 | 0 | 0 | 0 | 2 |
| D04 | 4 | 3 | 0 | 0 | 1 | 0 |
| D05 | 6 | 5 | 0 | 0 | 1 | 5 |
| D06 | 2 | 2 | 0 | 0 | 0 | 2 |
| D07 | 2 | 2 | 0 | 0 | 0 | 2 |
| D08 | 8 | 6 | 1 | 0 | 1 | 0 |
| D09 | 4 | 4 | 0 | 0 | 0 | 4 |
| D10 | 3 | 3 | 0 | 0 | 0 | 3 |
| D01-late | 4 | 3 | 1 | 0 | 0 | 3 |
| straight | 2 | 2 | 0 | 0 | 0 | 0 |
| cut | 2 | 2 | 0 | 0 | 0 | 2 |
| story | 2 | 2 | 0 | 0 | 0 | 2 |
| inspection | 2 | 2 | 0 | 0 | 0 | 0 |
| boomerang | 2 | 2 | 0 | 0 | 0 | 0 |
| Total | 52 | 46 | 2 | 0 | 4 | 29 |

The four outcome columns are mutually exclusive. A missed trigger is a nonpass. Native true counts the final LIBERO milk-in-basket predicate independently. Each arm run with physics, including both failed cases, was replayed with a new render for every recorded frame. This covered 17,127 active controls and 17,751 camera images across 48 episodes. Simulated gripper contact, displacement, height, posture, quiet steps and release criteria are per project. No aggregate here estimates generalization or a standard LIBERO score.

结果四列互斥。没有触发改口也计入未通过。原生列单独计算 LIBERO 原任务的牛奶入篮谓词。48 个进入仿真的回合都重算了控制，重新渲染了每一帧，包括两次运动失败。核验共覆盖 17,127 个主动控制步、17,751 张画面。双指接触、抬高、释放、稳定和放回标准是本项目自定义条件。

## What failed · 失败分析

- D01, D04, D05 and D08 each had an early launch with a missing LIBERO import. The launcher now retains the simulator path. No physics or action is credited to these rows. 这四次启动未进入仿真，启动脚本现保留依赖路径。
- D08 on one GPU failed the receipt and motion checks. Step 89 violated the motion rule. 单卡乱序测试收件与运动检查失败，第 89 步检出了停顿。
- D01-late on one GPU reached its braking limit at step 213 with no replacement. It exited before the old grasp. Protocol 2 allows continuation along an already approved vertical approach with a reserve above the fingers. A missing waypoint still ends in a recorded boundary failure. 单卡晚改口在第 213 步达到制动边界。第二版允许沿模型事先批准的下探段继续，保留夹爪余量。没有可用路点时仍会保护性停止并记为失败。

## Timing · 时间口径

An entry in a timing array measures the actual monotonic clock. Every time in a request's `relative_to_request_ms` starts at receipt of that request. An uncommitted version has no turn. The timing window for actual directional changes begins at the step immediately preceding the correction and ends five steps after the turn. For the revision column, the same window ends five steps after handover when there is no turn. It excludes the initial request and foreground warmup. The D08 window starts at v2. Full control gaps are separate. D01 had a 145.94 ms interval at step 22, before the request at step 45. The long story had an approximately 114.5 ms interval while explicitly paused. See the CSV for exact maxima. One injected second belongs to D09 alone.

改口计时以该次请求收件为零点，失败或未接管的版本不填转向值。窗口从改口前一步至实际转向后五步。无转向时改口窗口截止交接后五步。排除首条启动指令，D08 窗口从 v2 开始。全程最大间隔另列，D01 第 22 步出现 145.94 毫秒间隔，早于第 45 步的改口。长片中一次超过 100 毫秒的间隔出现在显式暂停阶段。D09 故意加入的一秒单独计算。

## Earlier work · 早期实验

The historical [tools controller](history/tools/README.md) used a visual model choice and a scripted motion planner. It is excluded from every direct-control total above. The M0 baseline also had an explicit wrist lift while waiting for a decision. It fails the current continuity rule.

早期版本的路径由脚本规划，模型只做视觉选择。M0 基线还曾在等待中抬腕，按当前标准不能通过。上述直接控制统计均排除这些旧版本。

## Single-card follow-up · 单卡复测

The last four event-driven episodes (D01, D05, D08 and D09) used protocol 3 and the optional fused DeltaNet implementation. All four passed and every control and camera frame was replayed. D01 took 602.7 ms from edit to turn. Its longest control interval was 50.9 ms in the edit window and 125.5 ms across the episode, at step 31. These additional episodes have no paired baseline. [Paired inference measurements](../MEASUREMENTS.md#fused-deltanet-on-one-rtx-4090) are separate.

最后四次单卡事件驱动实验使用第三版协议和可选的 DeltaNet 融合实现。D01、D05、D08、D09 均通过，已逐步重算控制并重新渲染每一帧。D01 改口到转向用了 602.7 毫秒，改口窗口内最长控制间隔为 50.9 毫秒，整段最长为第 31 步的 125.5 毫秒。四次实跑没有配对基线。[模型端的配对计时](../MEASUREMENTS.zh-CN.md)单独统计。
