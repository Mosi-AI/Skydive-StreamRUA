# LIBERO two-carton adapter

**Model-authored actions are now the default.** Use the installation instructions here with the [v0.3 commands and protocol](actions.md). Sections describing labels, scripted motion or target-dependent controllers are historical `--policy skills` baselines. The current numeric adapter is [source](../../streamrua/actions/libero.py).

`streamrua.bench.libero` runs the native LIBERO-Object scene
`libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl` in
`OffScreenRenderEnv` with robosuite 1.4.1, MuJoCo 3.2.7 and a Panda arm.
The original goal checks milk in the basket. The runtime can request milk or
orange juice and change its choice during approach. The resulting two-carton
score is a custom simulation check, separate from the standard LIBERO metric.

## CPU setup and physical tests

Run from the source root (`v01` in the development workspace).

```bash
./tools/setup_libero.sh
source tools/libero_env.sh
"$BENCH_PY" -m pytest -p no:cacheprovider -q tests/test_bench_libero.py
```

The setup script verifies the existing installation under
`$HOME/local/streamrua/clean` and prepares private caches under
`$HOME/local/streamrua/libero/cache`. It leaves the shared installation intact.
The launcher selects its absolute simulation interpreter, software OSMesa,
Pillow and the bundled `imageio_ffmpeg` binary. It hides CUDA in the simulation
process. The tests run the expert directly, without an inference service.

On a fresh machine with the prerequisites for [the simulator](../../README.md),
the existing installer can populate a separate installation before the commands
above. This uses the project's [simulation lock](../../requirements/sim.txt)
and upstream LIBERO revision `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`.

```bash
export STREAMRUA_LIBERO_HOME="$HOME/local/streamrua/libero"
STREAMRUA_HOME="$STREAMRUA_LIBERO_HOME" ./tools/setup.sh sim
```

## Command contract

`create(seed, run_dir)` performs one reset and 12 open-gripper settling ticks.
The runtime owns the run directory, the model, the revision history and video
encoding. The adapter has no model dependency. Commands arrive one line at a
time. Replace every `{id}` with the same uppercase letter, A or B. The runtime
handles the terminator.

| Command | Scripted control |
| --- | --- |
| `APPROACH {id}` | Move with open fingers to 250 mm above the work surface at the selected RGB-D XY. |
| `GRASP {id}` | Descend to 99 mm, close the fingers and check the measured gap. |
| `LIFT {id}` | Raise the hand to 275 mm. |
| `CARRY {id}` | Transport to the basket XY at 275 mm. |
| `PLACE {id}` | Lower toward 110 mm, stop on wrist support, open and retract to 270 mm. |

`start()` takes no physics step. A new approach can replace the current one
from the measured pose and velocity, including after arrival and a wait. Once
grasping starts, the remaining actions must follow the recipe. The existing
[Drive](../../streamrua/camera/control.py) tracks each waypoint. A distance-based
translation cap leaves about 6.5 seconds for an approach at 20 Hz. Completion
depends on measured error. Each `tick()` or `hold()` advances one 50 ms control
interval through a seven-component `OSC_POSE` action. Holds preserve the
position setpoint and gripper command. Wall-clock pacing belongs to the runtime.

`state()["step"]` starts at zero. `sim_step` includes the 12 settling steps and
`sim_s` is the MuJoCo clock. Each state includes end-effector pose, object poses
in metres and XYZW quaternions, contact predicates, wrist readings, actual OSC
action and target setpoint. `distances` measures the 3-D Euclidean distance in
metres to each initial approach waypoint.

## Camera and assistance

The first calibrated 640 × 480 `agentview` RGB-D exposure supplies the XY
coordinates. [Depth components](../../streamrua/camera/sensors.py) with tops
at 125–155 mm identify the tall candidates. Width separates the basket, and
red and orange pixel fractions distinguish the printed cartons. These
thresholds and the scripted heights are specific to this scene. Missing
detections fail initialization. Named simulator poses and contact flags are
reserved for the trace and physical scoring.

Seed 0 assigns A to juice and B to milk. Odd seeds swap the letters. The seed
also controls LIBERO's placement sampler. The prompt contains no assignment.
`image()` adds markers to the current RGB view and two magnified reset crops.
The source box for the grasped carton disappears after grasp. `frame()` always
returns the unannotated camera image.

Call `future_frame()` and `future_image()` on the simulation thread. One
[Views](../../streamrua/camera/recording.py) snapshot per requested tick is
shared by both calls. Three CPU workers render detached MuJoCo scenes and
reuse them. Each worker checks its reset pixels against the initial exposure.
The raw future resolves to a shared, read-only `(PIL.Image, monotonic_ns)`
pair. The model hook returns a zero-argument callable with the same frame and
frozen marker visibility. Resolve it on a preparation thread, even after
physics advances. The synchronous accessors wait and return independent
images. `close()` drains the renderer queue before releasing the simulator.

## Physical score

`score(target)` only reads measurements. It can be queried for either label at
any tick. Both `passed` and `success` require all of the following.

- Both finger pads contacted the selected carton while it was at least 80 mm
  above its settled height on at least five ticks. `grasp_height_m` gives the
  peak centre height during dual-pad contact. `grasp_lift_m` gives its rise.
- For the final ten consecutive ticks following this lift, the carton satisfied
  the LIBERO containment predicate, contacted the basket and had no gripper
  contact. Finger opening was at least 70 mm. Final hand height is at least
  200 mm.
- The other carton never touched the gripper, entered the basket or moved more
  than 15 mm from its settled position, and ends on the work surface. Any
  violation sets `distractor_failed`.

`native_milk_success` always reports the original milk-only predicate. A
successful orange juice delivery therefore has a false native predicate.
Controller calibration checks physical execution only. Model accuracy and
revision timing require a separate runtime recording.
