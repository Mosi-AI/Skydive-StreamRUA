# Stream a real RoboDojo episode through Isaac Sim

The client and server run in different Python environments. The server owns
Isaac Sim 5.1, the original RoboDojo evaluation environment, PhysX and RTX.
The client owns the language model session, instruction versions, joint
controller and recorder. A private Unix socket carries JSON with a bounded
header, one raw 640 × 480 RGB frame and axial depth in metres per control step. A recording can be
checked offline without starting Kit.

## Start an isolated worker

1. Prepare the [simulator and one isolated GPU](isaac.md), the [scene assets](isaac_assets.md)
   and the runtime variables from the [Isaac setup](isaac.md). Verify authorization,
   the checkout and the device before launching. Keep the server's private cache,
   writable Kit root and temporary directory separate from other projects.
2. Make the project source available to the server, along with a short,
   writable directory visible to both client and server. The socket directory
   must belong to the current user and have mode 0700. Use a filesystem with
   Unix socket support on the same machine. Avoid paths near the Linux socket
   length limit. Mounting the same directory at two paths works.
3. Run the following from the source root in the prepared **server** shell.
   The example creates the socket directory under a shared location. If a
   container mounts just the parent directory, pass the host path of that same
   subdirectory to the client.

```bash
umask 077
private=$(mktemp -d "${SHARED_ROOT:?}/rua-XXXXXXXX")
printf '%s\n' "$private/control.sock"
"$PY" -Bu tools/bench_isaac_server.py --run --depth \
  --repo-root "$ROBODOJO_ROOT" --experience "$KIT_COPY" \
  --portable-root "$KIT_ROOT" --material-cache "$MATERIAL_CACHE" \
  --socket "$private/control.sock" --idle-seconds 900
```

Wait for `READY native RoboDojo RGB-D`. The server verifies the selected GPU,
initializes the environment, checks that seed 3 maps to layout 0/3, settles
the original scene and obtains a fresh camera frame. A socket file alone
does not mean the simulator is ready. The [standalone camera test](native-frame.md)
is optional. Do not run it on a card in use.

## Run from another shell

Use the regular **client** shell at the source root. Keep the Kit Python path
and graphics overrides inside the server. Install the small client once, or
reuse the full RoboDojo MuJoCo installation. Set `socket_path` to the socket
name printed above, as seen on the client.

```bash
./run.sh bench setup robodojo --client-only
export STREAMRUA_ISAAC_SOCKET="${socket_path:?}"
./run.sh setup voice
./run.sh bench run robodojo --backend isaac --model astra --voice --trigger-mm 6 --edit-seconds 4.8 --case switch --timeout 150
./run.sh bench live robodojo --backend isaac --model astra --port 0 --expect B
```

The v0.3 client requires `--depth` on the worker. It negotiates RGB-D protocol v3. The client receives a 640 × 480 head image, depth, calibration and measured robot state. The controller executes the model's numeric lines. [Protocol and evidence](actions.md). The native seed is fixed to set 0, layout 3. Select shampoo and switch to the toy car during approach. `--expect B` specifies the car to the independent evaluator. The model receives no label markers.

```bash
./run.sh bench suite experiments/bench/actions-isaac.json --dry-run
./run.sh bench suite experiments/bench/actions-isaac.json
./run.sh bench verify "$episode" --video
./run.sh bench replay robodojo "$episode"
./run.sh bench close-isaac
```

Sessions are exclusive. Wait for the client to finish before closing the
worker. A suite runs sequentially, including fresh physics replays by
default. It can take several minutes. The server reuses the Kit application
and rebuilds the evaluation environment for each new connection. A soft
reset after grasping was observed to fail the upstream stability test.
Startup, warmup, reset and model loading are outside the reported edit
latencies. A failed reset is a failed attempt.

## Native score and timing

The original target is the toy car. To run a shampoo-target control, only the evaluator's in-memory target binding changes at reset, before any model action. The binding remains fixed throughout the episode. Neither action selection nor any gripper decision reads this label. Native success must occur within 200 ticks. One control tick advances ten 4 ms physics steps. The simulation can run slower than wall time, and it can pause for inference.

The [voice film](../../docs/media/bench-robodojo-en.mp4?raw=1) uses a new 172-step run. At step 18 the transcript changed to the toy car. At step 39 a new Astra command took over. The car rose 100.15 mm and native success ended the episode. Motion took 53.05 seconds on the host for 6.88 seconds of simulation. There is no additional post-success hold. The [audit](../../streamrua/actions/isaac_audit.py) checks each joint command against the decoded motion, reconstructs end-effector poses, checks the clock and examines all eleven object traces. Fresh replay compares physics with numerical tolerance and reports per-input RTX image differences. The custom interruption experiment does not yield a leaderboard score.

## Historical RGB skill workflow

The following marked-image probes, plans and timing rules apply **only** to `--policy skills`, which uses protocol v2 and can connect to the RGB-D worker. The original [skill plans](../../experiments/bench/isaac.json) and [staged plan](../../experiments/bench/isaac_staged.json) explicitly choose this path.

An independent check of goal selection can run after the worker closes.
It makes four new model calls against one recorded image, with and without
exchanging the two markers, and logs the full responses. It never runs
physics. Use the probe directory printed by the first command in the second.

```bash
./run.sh bench probe robodojo "$episode" --model astra
./run.sh bench verify "$probe"
```

### Historical scoring rules

- The original [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e)
  scene is `general_pickup` with `arx_x5`, layout set 0, layout 3 and 11 rigid
  objects. The physical seed is fixed. Odd bench seeds and `--swap-labels`
  exchange marker assignments. Neither creates another layout.
- The simulated head camera supplies the input RGB. Manually calibrated
  fixed markers identify two candidate objects in this view. The model
  receives the marked image, task, latest instruction and limited history.
  It selects a label under a constrained action grammar. Measured object
  and arm poses, an X5 inverse kinematics routine and scripted joint targets
  implement the skills. The physics engine resolves contact. No object is
  attached, teleported or moved by a language model.
- The original reward target is the toy car. If the first committed grasp
  selects the shampoo bottle, the server transfers only the in-memory target
  label at that boundary, checks the binding and records the change. It never
  moves the target to match a desired score. The expected answer is checked
  independently by the client. The custom task requires a native successful
  terminal state, the selected object rising over 10 cm from reset and every
  other object's peak rise at or below 5 cm. Native success ends the episode
  immediately. No sustained post-success hold is measured. All edited
  tasks are outside the official benchmark.
- Each control step advances ten 4 ms physics substeps. The nominal camera
  rate is 25 Hz. RTX rendering and the host can be slower than simulation
  time. There are at most 200 control steps. If an approach has already
  ended and the next decision is pending at or after step 82, the client
  pauses the simulation clock to leave up to 118 actions for the replacement
  sequence. It reports this time in `physics_pause_ms`. Pauses never count
  as in-motion inference. A very late edit can still exhaust the budget.
- Fresh replay executes the recorded commands from a new reset. The report
  distinguishes exact physical states from agreement within 1e-6. It also
  reports exact camera hashes and mean absolute RGB error for the marked
  input frames. The replay limit is 4 levels on the 0–255 scale per input.
  Renderer timestamps and pixel differences are separate from physical
  state agreement. Replay makes zero model calls.
