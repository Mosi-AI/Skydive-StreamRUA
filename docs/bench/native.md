# Stream a real RoboDojo episode through Isaac Sim

The client and server run in different Python environments. The server owns
Isaac Sim 5.1, the original RoboDojo evaluation environment, PhysX and RTX.
The client owns the language model session, instruction versions, joint
controller and recorder. A private Unix socket carries JSON with a bounded
header and one raw 640 × 480 RGB frame per control step. A recording can be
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
"$PY" -Bu tools/bench_isaac_server.py --run \
  --repo-root "$ROBODOJO_ROOT" --experience "$KIT_COPY" \
  --portable-root "$KIT_ROOT" --material-cache "$MATERIAL_CACHE" \
  --socket "$private/control.sock" --idle-seconds 900
```

Wait for `READY native RoboDojo`. The server verifies the selected GPU,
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
./run.sh bench run robodojo --backend isaac --model astra --trigger-mm 10 --case switch
./run.sh bench live robodojo --backend isaac --model astra --port 0 --expect B
```

For a two-observation action sequence add `--staged`. The model first sends
the approach. After at least one control step it sees a fresh image and
supplies the grasp and lift. Both stages must agree on the object. With the
default plan the second call is a separate object check. In the live UI
choose the shampoo bottle first, then request the toy car once the arm moves.
The optional evaluator label `--expect B` describes the car at seed 0.
A task starting on a different label can omit the expectation.

```bash
./run.sh bench suite experiments/bench/isaac.json --dry-run
./run.sh bench suite experiments/bench/isaac.json
./run.sh bench suite experiments/bench/isaac_staged.json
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

An independent check of goal selection can run after the worker closes.
It makes four new model calls against one recorded image, with and without
exchanging the two markers, and logs the full responses. It never runs
physics. Use the probe directory printed by the first command in the second.

```bash
./run.sh bench probe robodojo "$episode" --model astra
./run.sh bench verify "$probe"
```

## What the score measures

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
