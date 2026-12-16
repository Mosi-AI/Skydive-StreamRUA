# RoboDojo General Pickup on CPU MuJoCo

**Model-authored actions are now the default.** Use the installation instructions here with the [v0.3 commands and protocol](actions.md). Sections describing labels, scripted motion or target-dependent controllers are historical `--policy skills` baselines. The current numeric adapter is [source](../../streamrua/actions/dojo_port.py).

This adapter ports **one** [Fast-RUA evaluation layout](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/src/fast_rua/envs/robodojo/configs/pickup_align_all.json)
to MuJoCo 3.2.7. The [official layout](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_3.json)
is `general_pickup`, `arx_x5`, set 0, layout 3. Its original target is a toy car.
StreamRUA also makes the shampoo bottle selectable and accepts a new request
during approach. Results are custom simulation checks. Every episode declares
`native=false`, `port=true` and `benchmark_score=false`.

## Run and test

Run from the source root (`v01` in this workspace) with Bash, uv, Python 3.10,
Ubuntu 22.04 x86-64, libLLVM 15 and the standard system libraries for Mesa.

```bash
/usr/bin/bash tools/setup_robodojo.sh
source tools/robodojo_env.sh
"$BENCH_PY" -B -m unittest discover -v -s tests -p 'test_bench_robodojo.py'
```

The [installer](../../tools/setup_robodojo.sh) creates a private environment under
`$HOME/local/streamrua/robodojo`, checks the [Python dependencies](../../requirements/robodojo.txt),
extracts two verified Mesa packages locally, verifies all 39 entries in the
[asset manifest](../../streamrua/bench/robodojo/assets.sha256) and converts them offline.
It reuses existing verified downloads when available. The raw subset is
180,666,118 bytes. Setup needs network access on the first run. A different
absolute installation path can be set with `ROBODOJO_HOME` for setup and use.
`UV_BIN`, `ROBODOJO_PYTHON`, `STREAMRUA_PYPI`, `STREAMRUA_UBUNTU` and
`HF_ENDPOINT` can override tool locations and mirrors. The SHA-256 checks are
the same with mirrors. No system packages or GPU driver changes are required.

The [launcher](../../tools/robodojo_env.sh) selects the absolute simulator
interpreter in `BENCH_PY`, OSMesa, Pillow and imageio-ffmpeg. It hides CUDA.
Source it only in the simulator shell. The common runner sources it itself.
The tests call the controller directly and require no model. For example,
from a separate shell with a working model provider, the common commands are

```bash
/usr/bin/bash tools/bench.sh run robodojo --case switch --seed 0
/usr/bin/bash tools/bench.sh run robodojo --case reverse --seed 0
```

## Scene and assistance

- [RoboDojo code at 1c17559](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e)
  supplies the task definitions, [robot bases](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/env_cfg/robot/dual_x5.yml)
  and [drive parameters](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/env/robot_manager/robot_config/x5.py).
  The [published assets at 7289160](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326)
  supply the X5A URDF, robot CAD, mahogany table texture and all 11 USDZ objects.
  The [converter](../../streamrua/bench/robodojo/convert.py) uses their original
  transforms, scale, mass and geometry. It simplifies visual meshes, transfers
  texture coordinates and uses convex hulls of full object geometry for collisions.
- Both ARX X5 arms have six revolute and two finger joints. The left arm stays
  parked. The right arm has custom top-down initial joint targets. The controller
  uses the simulator's measured object transforms to choose grasp points, the
  X5 joint geometry for analytic inverse kinematics and position drives with arm
  gravity compensation. The opposed pads have box collision shapes based on the
  finger CAD. Contacts and friction move the free bodies. There are no welds,
  object pose writes, kinematic attachments or mocap bodies.
- MuJoCo uses a horizontal support plane at the layout's 0.765 m tabletop,
  simplified arm collision geometry, no arm self-collision, custom friction,
  lighting and one 640 × 480 overview camera. It omits the original room,
  camera stand and wrist feeds. Conversion approximates materials, mesh detail
  and contact physics. Reset settling and the starting arm pose differ from
  Isaac Sim.
- `frame()` returns raw RGB. `image()` adds only letters and pointers projected
  using simulator ground truth. The fixed layout uses A for the bottle and B
  for the car at seed 0. Odd seeds exchange letters while keeping the layout
  fixed. There is no label-to-object mapping in the prompt. The caller owns
  instruction versions, model inference, recording and pacing.

## Control and scoring

`create(seed, run_dir)` initializes one scene and settles it for 350 physics
substeps before reporting step 0. Each control tick advances 20 substeps of
2 ms for 25 Hz simulated time. Wall time depends on CPU rendering and host
load. All action lines use the same selected letter. The runtime supplies the
terminator.

| Command | Ticks | Expert control |
| --- | ---: | --- |
| `APPROACH {id}` | 150 | Open fingers, follow a 6 s approach to world Z 0.916 m at the grasp XY. |
| `GRASP {id}` | 56 | Descend for 36 ticks, close for 14, maintain force for 6. |
| `LIFT {id}` | 54 | Raise the wrist by 0.145 m over 42 ticks, then stabilize for 12. |

`start()` takes no step. Until grasp begins, a fresh approach can replace
the old motion at any time, including after arrival. The new plan reads the
measured TCP pose and velocity. `hold()` steps physics with the existing
joint targets. Joint goals interpolate at 500 Hz. The TCP is 0.145 m along
link6 X. `state()` exposes measured poses in metres, WXYZ quaternions, distances
to approach points, actual joint positions and commanded joint targets in
left then right order. The first six values per arm are radians and the last
two are finger travels in metres.

The [upstream task](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/task/RoboDojo/tasks/general_pickup.py)
and its [height predicates](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/env/reward_manager/func_parser.py#L99-L145)
motivate the custom score. At each control boundary the adapter records the
maximum rise of every object root relative to its settled height.
`score(target)` requires the selected root to be **strictly above 0.10 m of
rise**, no other object's recorded rise above 0.05 m, and at least five
consecutive final ticks above threshold with both pads exerting normal force
above 0.01 N on that object. The extra bilateral check rejects free flight.
The method takes no actions. This experiment permits more than the native
200 actions and can switch to a native distractor. Even a final car grasp
does not count as an official RoboDojo episode.

## Native compatibility

The [upstream Dockerfile](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/Dockerfile)
pins Isaac Sim 5.1.0 and uses a driver-matched Vulkan stack for headless RGB.
[NVIDIA's tested Linux driver](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
is 580.65.06. The Linux minimum in the compatibility checker packaged with
[isaacsim-app 5.1.0.0](https://pypi.nvidia.com/isaacsim-app/) is 535.161.
The development host's 535.179 meets that version check. CUDA compute libraries
were present, but the container lacked the Vulkan loader, NVIDIA ICD, GLX and
RTX core. The package inspection log is
`logs/v02/robodojo/discovery-u45ujenY/sdk-config-retry.log`.
[Fast-RUA's graphics extraction script](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/scripts/install/sim/robodojo/install.sh)
can supply matching user-space libraries on compatible machines. It cannot
upgrade the host kernel driver. No Kit session was launched here.

The optional [NativeLayout](../../streamrua/bench/robodojo/native.py) bridge accepts
an **already open** [Fast-RUA RoboDojoEnv](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/src/fast_rua/envs/robodojo/env.py)
for this layout. The host owns the Kit application, device selection, reset and
close. `frame()` reads `cam_head`, `state()` reads native poses and terminal
status, and `advance(targets)` submits one native dual-arm joint action.
`advance()` holds the last goal. Native termination, original target and
step limit stay intact. Only argument translation and checks have unit coverage.
Isaac execution is unverified. The bridge is separate from the custom
streaming environment and never runs implicitly.
