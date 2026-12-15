# Historical controllers · 历史控制器

The 4B checkpoint selected the goal from the images. The path and gripper schedule came from controller code. None of these results count toward the waypoint-generating agent.

此处 4B 只用图像选择动作目标，控制器规划路径和夹爪操作。全表均不计入模型生成动作的验收数字。

| Scope | Evidence | Result |
| --- | --- | --- |
| M0 · earlier single-GPU controller | [Baseline and fixture preparation](attempts.json) | A 35.095 mm wrist lift over 8 transition steps violates the new rule. |
| Standalone and live | [32 starts](attempts.md) · [CSV](attempts.csv) · [7 browser rows](browser-attempts.csv) | 26 passed, 4 failed, 1 untriggered, 1 incomplete capture |
| Long takes | [3 attempts](long.json) | 3 passed with one GPU |
| Schedule pilot | [Summary](pilot-results.json) · [8 rows](pilot-trials.csv) | 8 passed |
| Historical paired schedules | [Summary](results.json) · [160 rows](trials.csv) | 159 passed. D08 trial 11 stream-1 was interrupted before reset. Retained as an unsuccessful start. |

The historical comparison used three consecutive batches with the same source commit. No attempt was rerun to replace the missing one. The seven live rows are a subset of the 32 starts. In the standalone files the `selected_trace` flag identifies the previous recordings. Current site videos and CPU traces use direct model-generated waypoints.

历史配对分三批接续。第 11 组单卡流式 D08 在重置前中断，保留未通过，不另补一次。浏览器的 7 行已包含在 32 行独立记录里。此目录的 `selected_trace` 只代表旧版选片，当前网页视频与 CPU 重放已使用模型生成的路点。
