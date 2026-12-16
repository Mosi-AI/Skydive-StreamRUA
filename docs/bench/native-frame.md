# Native RoboDojo camera smoke test

Use this on a prepared Linux machine to decide whether native RoboDojo can reset,
deliver head-camera RGB and advance physics in one environment. This probe has
CPU fixture and source checks only. A native run is still required. It runs no
model, streaming policy, grasp or benchmark evaluation.

## Run once

Use the existing native RoboDojo Python environment with Isaac Sim 5.1, Isaac Lab,
cuRobo, XPolicyLab, Pillow, local Kit extensions and the complete RoboDojo assets.
The operator must already have handled the applicable licenses. The command
does no installation, sets no license flags and disables the Kit extension
registry. Use a network-isolated environment with local dependencies. Do not
source the [MuJoCo port's environment](robodojo.md).

Reserve one idle RTX GPU with graphics, CUDA and management access. Use a
one-GPU host or an isolated container that exposes that same single GPU to
Vulkan and `nvidia-smi`. A CUDA mask alone cannot provide Vulkan isolation.
With the prepared Python active, run from the StreamRUA source root (`v01`).
Replace `/opt/RoboDojo` with the prepared checkout containing `Assets/`.

```bash
python -B tools/bench_native_frame.py --run --repo-root /opt/RoboDojo \
  --output-root ../runs/v02/robodojo
```

For an operator-prepared Kit experience or a separate Kit data directory,
add either option independently or use both together.

```bash
python -B tools/bench_native_frame.py --run --repo-root /opt/RoboDojo \
  --output-root ../runs/v02/robodojo \
  --experience "$KIT_COPY" --portable-root "$KIT_ROOT"
```

`KIT_COPY` names the external `.kit` file passed as `args.experience`. Moving
the experience changes where Kit looks for `${app}/../source`. When given
`--experience`, the probe also passes
`--ext-folder <repo-root>/third_party/IsaacLab/source` to Kit automatically.
`KIT_ROOT` names a dedicated writable directory passed as `--portable-root`.
Both optional paths resolve relative to the invoking shell. Keep the checkout
and portable directory paths free of whitespace because Isaac Lab splits
`kit_args` on whitespace. Omitting both flags preserves the original defaults.

If offline extension resolution requests URDF importer `2.4.31` while the
installed Isaac Sim 5.1.0.0 wheel supplies `2.4.30`, point `KIT_COPY` at a
separate experience prepared with the matching importer version. Keep the
original file intact. The probe never rewrites a Kit file or installs
extensions. Reaching Kit startup alone leaves reset and RGB unverified.

Only `--run` starts the probe. Before importing Isaac it checks the layout
checksum and key files, then takes two `nvidia-smi -q -x` samples one second
apart. Both must report the same single GPU, no processes, 0% utilization,
at most 256 MiB used, no active display and no enabled MIG. Leave
`CUDA_VISIBLE_DEVICES` unset or set to logical 0 or that GPU's full UUID.
Sampling cannot reserve a GPU or prove Vulkan isolation.

## Interpret the result

Every attempt prints a fresh `native-frame-*/` directory. Require **exit 0,
`PASS` and `summary.json` with `passed: true`**. The parent waits up to 900 s
for its own child. It requires the child to finish both captures and close
the environment before a zero exit counts. Review both PNGs for the expected
scene and materials before moving on to native streaming.

| Evidence | Meaning |
| --- | --- |
| `cam_head-0.png`, `cam_head-1.png` | Raw 640 × 480 RGB after reset and after the hold. Each capture requires a fresh dispatcher timestamp and spatial standard deviation of at least one intensity level in some channel. Identical pixels across a hold are allowed. |
| `reset.json`, `step.json` | PNG SHA-256, dispatcher time, action count, simulator counter, both end-effector link poses, 11 measured rigid-body poses and native target. Poses use environment-relative XYZ in metres followed by WXYZ. Only the reset observation's `joint_action` is sent, with six measured arm angles in radians and one normalized gripper command per side. |
| `summary.json`, `stages.log`, `console.log` | Verdict, last stage, exit code and timeout, stage sequence and local diagnostics. Raw Kit logs may contain machine details. Keep them private. |

On failure check `stage` and the end of `console.log`. For `assets` or `reset`,
verify the pinned layout and full asset tree. RoboDojo numbers sorted files,
so indices 0 through 3 must be present in set 0. For `gpu_check`, verify
isolation and idle status. For `kit_launch` or `create_env`, check the active
interpreter, local extensions and RTX/Vulkan support. A capture or step
failure leaves earlier evidence intact. A new attempt always gets a new folder.

## Native interfaces

The [probe](../../tools/bench_native_frame.py) follows
[RoboDojo 1c17559](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/src/eval_client/eval_env.py)
and [Fast-RUA 51f1db0](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/src/fast_rua/envs/robodojo/env.py).
It uses the headless camera launcher with RoboDojo's zero-delay settings.
Fast-RUA's `--device cpu` launcher setting still needs GPU rendering and
CUDA. The probe disables only the policy socket and evaluation video sink.
It calls `create_eval_env`, `reset(seed=[3])`, `get_obs()`, `take_action(...)`
and `get_obs()` for `general_pickup/arx_x5`, set 0,
[layout 3 at 7289160](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_3.json).
The toy car remains the original target. The controlled interval must advance
from action 0 to 1 and by ten 4 ms simulator ticks after reset settling.
No object poses are written. A pass establishes this single camera and step
path only. It gives no throughput, grasp or handover result.

The CPU tests use synthetic arrays and counters, plus a missing-file CLI
fixture. Run with NumPy and Pillow from the same source root.

```bash
python -B -m unittest discover -s tests -p 'test_bench_native_frame.py' -v
```
