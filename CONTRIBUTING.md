# Contributing to Skydive StreamRUA

This local candidate focuses on a single simulated Panda in LIBERO. Please keep motor hardware, unpublished checkpoints and private operator recordings out of patches. The owner is reviewing the original code license and media permissions in [THIRD_PARTY.md](THIRD_PARTY.md).

## Run the checks relevant to your change

Start with the [local demo](README.md) or the [simulator-assisted 4B reference](REFERENCE.md). Most checks need only a CPU. Run the website in a separate terminal for the gallery test.

```bash
./run.sh setup sim
./run.sh doctor
./run.sh test
./run.sh decisions --verify docs/data
./run.sh replay D01 --all-frames
./run.sh score-camera --public mixed
./run.sh score-camera --public rapid
./run.sh score-camera --public conflict --expect-failure
./run.sh playback
python3 -B tools/draw_method.py --check
python3 tools/check_release.py
```

For the browser checks use Linux x86-64, Node.js 24, npm and GNU tar. The launcher unpacks the pinned Chromium build and its shared libraries into a private temporary directory. It needs about 250 MB of available space on a filesystem that permits execution.

```bash
npm ci --prefix tools/browser --ignore-scripts --no-audit --no-fund
node tools/browser/console.mjs
./run.sh preview
# In a second terminal
node tools/browser/site.mjs
node tools/browser/inside.mjs
node tools/browser/four.mjs
node tools/browser/camera.mjs
```

The console test stubs HTTP to test competing edits. Gallery tests decode the actual recordings. For a new simulation use the [real run instructions](README.md) on idle GPUs you control. Check every motion change in MuJoCo. A passing mocked test does not establish a new task result.

## Changes to control or inference

- Keep scenario triggers separate from inference and from the motion controller. Only send the current user input. Do not route on a case number or future goal.
- For the [camera route](docs/CAMERA.md), preserve the sensor boundary. Test speech by streaming the two bundled WAVs with `./run.sh stream demo --voice`. Match the final transcripts to the next model requests and keep the text turns silent. Keep poses, object labels, contact predicates and scoring goals outside the policy. Check every input image and the exact prompts, counters and control vectors in the browser. Report step-clock and wall-clock runs separately.
- A text revision may replace a pending request. Only a checked action from the newest request may replace the active plan, at a control boundary. Include tests for a second revision, pause, rejected output, stale inference and a late irreversible boundary.
- Preserve all raw model output locally, including partial or rejected generations. Compare original and accelerated inference on the same inputs. Identify the exact checkpoint and the backend. Label simulation measurements and other assistance.
- Start a new directory for every run, including failures. Preserve earlier evidence. Compare timing only on matched inputs, retain timeouts and report full-run gaps separately. Check a new streaming recording with `./run.sh score-camera "$RUN" --expect juice` when juice is the final target. Use `./run.sh inspect` and `./run.sh verify` for the separate 4B reference.
- Keep the main 9B stream and [additional model experiments](experiments/models) separate from the reference suite, which uses the locked 4B weights.

## Reviewing a patch

Include the user-visible change, reproduction command, environment, checks run, any remaining failures and evidence IDs. For UI changes test small screens, both languages and themes, keyboard navigation and seeking across a handover. Do not include machine paths, UUIDs, credentials, camera feeds, microphone recordings, terminal transcripts or raw run archives. Exact command inputs are retained in the local run logs. Share only deliberately scripted and reviewed material after checking permissions.

## 中文贡献说明

本项目只运行单场景物理仿真。请区分[本地 9B 演示](README.zh-CN.md)与[仿真状态辅助的 4B 参考实验](REFERENCE.zh-CN.md)。自有代码许可与素材分发权限仍待确认。通常只需 CPU 即可运行上面的单元测试、输入核验、浏览器检查与物理重放。修改控制或推理时，请另用有权限的空闲卡复跑真实仿真。

网页测试采用 Linux x86-64、Node.js 24、npm 与 GNU tar。启动器将固定版本的 Chromium 和依赖库解压到临时私有目录。请在允许执行程序的分区上为临时目录预留约 250 MB。

- 触发脚本只提交当前用户输入。推理和控制器不得读取案例号、预期答案或未来指令。
- 用 `./run.sh stream demo --voice` 逐段输入仓库附带的两段 WAV。核对最终转写结果与下一次模型请求，文字输入保持静音。
- 改口只替换待处理请求。新动作确认有效后，才能在控制步边界交接。覆盖连续改口、暂停、无效动作、旧结果晚到与可逆余量耗尽。
- 每次启动使用新目录。保留失败、超时和模型原始输出，按匹配输入比较性能。显示哪些信息来自仿真器。本地 9B 演示和其他模型实验与固定 4B 结果分开。
- 补充复现命令、环境、实测结果及失败记录。网页要检查双语、主题、小屏、键盘与逐帧定位。不要提交原始日志、本机标识、私人输入或模型权重。对外提供任何素材前先确认授权。
