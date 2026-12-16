# RoboTwin 2.0 interrupted block lift

**Model-authored actions are now the default.** Use the installation instructions here with the [v0.3 commands and protocol](actions.md). Sections describing labels, scripted motion or target-dependent controllers are historical `--policy skills` baselines. The current numeric adapter is [source](../../streamrua/actions/robotwin.py).

`streamrua.bench.robotwin` runs the native RoboTwin
[stack_blocks_two scene](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/stack_blocks_two.py)
on SAPIEN 3.0.0b1 and CPU PhysX. The instruction selects one of two 5 cm
cubes and can change during approach. The left Panda must lift that cube
and keep it raised while leaving the other cube alone. This is a **custom
single-block score**. The official task evaluates stacking.

## CPU installation and tests

Run from the repository root in Bash. On a new installation use the following command
once, outside any experiment using the same environment.

```bash
/usr/bin/bash tools/setup_robotwin.sh
```

Tested on Ubuntu 22.04 x86-64 with `uv`, `wget`, `tar`, `bzip2`, `unzip`
and system GLib and OpenGL libraries. Set `ROBOTWIN_UV` to the absolute
path of `uv` if needed. The installer defaults to Python 3.10.22. Set
`ROBOTWIN_PYTHON` to an existing Python 3.10 interpreter to reuse it.
The default dependency root is `$HOME/local/streamrua/robotwin`. To
validate a separate installation, set the same absolute `ROBOTWIN_HOME`
for setup and launch. Keep an active matrix on its original installation.

The installer checks the upstream source, [Panda asset archive](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186)
and micromamba downloads against SHA-256 digests. It extracts only the
Franka Panda embodiment. The [Python pins](../../requirements/robotwin.txt)
and [Vulkan lock](../../requirements/robotwin-vulkan.txt) live in the
source tree. CPU PyTorch 2.4.1 is installed separately for upstream imports.
Mesa lavapipe is private to the simulator. No system driver changes are needed.

Run the [physical tests](../../tests/test_bench_robotwin.py) without an
inference service. Use a subshell to keep the simulator's variables local.

```bash
(
  source tools/robotwin_env.sh
  "$BENCH_PY" -B -m pytest -q -p no:cacheprovider tests/test_bench_robotwin.py
)
```

The launcher exports absolute `BENCH_PY` and `FFMPEG_EXE` paths, hides
CUDA and selects the CPU-only Vulkan driver before importing SAPIEN.
The backend checks for the expected ICD and an llvmpipe renderer.
Without the launcher the physics tests skip. The tests cover native reset
and physics timing, raw and annotated images, invalid commands, changes
of target before motion, during motion and after waiting, both colors,
all three layouts, and positive and negative scores.

## Scene, camera and assistance

[The scene subclass](../../streamrua/bench/robotwin/task.py) uses upstream
`setup_demo`, `load_actors`, `Robot`, `grasp_actor`, the gripper ramp and
`take_dense_action`. Both Panda arms load with their joint drives. The
right arm stays idle. The scripted expert uses simulator poses, the
canonical top-down contact and SAPIEN Pinocchio inverse kinematics.
The gripper lifts the block by contact forces. The controller never
attaches the block or writes its pose.

[Dependency preparation](../../streamrua/bench/robotwin/prepare.py) adapts
optional imports for RGB-only CPU use without cuRobo, clutter assets or
point-cloud tools. It derives `panda_stream.urdf` with simplified visual
meshes on arm links 0–7 and hidden wrist camera housings. It checks that
collision, inertial and joint XML are unchanged. The original hand and
finger meshes remain in use.

`frame()` returns a copy of the unmarked 320 × 240 PIL RGB head image
from RoboTwin's D435 camera. The camera placement, lighting, tabletop tint
and raster shader are configured for this task. `image()` draws A and B
on another copy using the measured block poses and camera calibration.
This is ground-truth assistance. The prompt describes the markers and
the instructions specify colors without giving the letter assignment.

## Layouts

| Episode seeds | Actor sampler seed | Purpose |
| --- | --- | --- |
| 0, 1 | 91 | Original fixed layout for the Astra matrix |
| 2, 3 | 165 | Alternate placement with different depths |
| 4, 5 | 400 | Second alternate placement |

The table repeats every six seeds. Even seeds assign A to green and B
to red. Odd seeds exchange the markers on the same physical layout.
`info["layout_seed"]` controls the upstream block sampler at actor load
time. It is independent of the full RoboTwin episode numbering. Layout 91
allows a fixed color-to-position shortcut. The additional layouts reverse
the left-to-right color order. All three were selected for reachability
and tested with both targets. They provide a small controlled variation
and do not establish generalization to random layouts.

## Commands and measurements

`create(seed, run_dir)` resets and settles once. Step zero is the first
settled observation. Send one line at a time to `start()` with the same
uppercase letter throughout a plan. The model must finish with `END`.
The shared runtime consumes this line before completing the plan.

| Template | Control ticks | Scripted motion |
| --- | ---: | --- |
| `APPROACH {id}` | 68 | Move open fingers to 104 mm above the cube center over 64 ticks, then settle for 4. |
| `GRASP {id}` | 30 | Descend for 14 ticks, settle for 4 and close over 12. |
| `LIFT {id}` | 22 | Raise the hand by 140 mm over 16 ticks, then settle for 6. |

`start()` advances no physics. A replacement approach starts from the
measured hand pose and joint positions, including before the first tick,
mid-approach or after waiting at the waypoint. Starting a grasp commits
the selection. `tick()` returns true on the final tick of an action.
`hold()` preserves arm position and gripper targets with zero commanded
arm velocity. Each call to either method advances 25 physics steps of
4 ms each. The 10 Hz control rate gives a 6.8 s approach in simulation.
The shared runtime owns wall-clock pacing. Call `close()` when finished.

`state()` reports elapsed control and physics steps since reset, measured
TCP XYZ, object XYZ and WXYZ quaternions in world coordinates, initial
approach waypoints and Euclidean distances in metres. It also records
joint state, commanded joint and gripper targets, contact impulses and
lift counters. `score(target)` only reads measurements. Passing requires
all of the following.

- The selected center is at least 80 mm above its settled height for the
  last five or more consecutive control ticks.
- During each of those ticks each active finger has a summed contact
  impulse magnitude greater than 10⁻⁶ N·s against the selected cube.
- The other cube's maximum displacement stays below 5 mm and neither
  active finger registers contact above the threshold on it.

Contacts and displacements are sampled at the end of each control tick.
A transient within the 25 substeps can escape these samples.

## Optional offline lift inspection

Run the [profile checker](../../streamrua/bench/robotwin/profile.py) on a
completed recording. The example uses the first successful Astra episode.
Change `EPISODE` to inspect another run. Omit `--video` for stills only.

```bash
(
  source tools/robotwin_env.sh
  EPISODE=../runs/v02/20261216-170551-robotwin-codex-switch-fuh9980o
  "$BENCH_PY" -Bu -m streamrua.bench.robotwin.profile "$EPISODE" \
    --out ../runs/v02/robotwin --video
)
```

The checker validates source file hashes, creates a fresh scene and
replays the recorded commands and holds. Only this offline process adds
a low side camera. It leaves the source recording and regular model inputs
unchanged. It compares action timing, every state and the score (absolute
and relative float tolerance 10⁻⁶), every raw head RGB hash and every
annotated input's RGB pixels. It does not rerun the model or restore
recorded poses. Pixel equality is checked against the recorded environment
and can depend on the software and host.

A new output directory contains `initial.png`, `before_lift.png` when a
lift was issued, `final.png`, `report.json` and `hashes.json`. With
`--video` it also contains a decoded and frame-count-checked 640 × 360
`profile.mp4` at 10 Hz. Failures retain `error.json` and partial output.
`clearance_m` measures the lowest oriented cube corner above the tabletop.
`lift_m` measures center displacement from reset.

For the example above, all 189 states, 189 head images and four annotated
inputs matched. The red cube finished with 133.73 mm of clearance and
133.99 mm of center lift, with 13 consecutive qualifying ticks. The green
cube had zero measured displacement and zero sampled finger contacts.
These values describe that recording only.
