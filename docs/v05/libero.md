# LIBERO · Moving tray

[中文说明](libero.zh-CN.md)

This custom task uses the LIBERO-PRO Panda, MuJoCo and the seven original props from the object suite. The initial fixture layout, speech and scoring differ from the official benchmark. Keep this result separate from benchmark scores.

The first spoken request concerns the juice. After 18 mm of measured TCP travel during a live command, the second utterance changes the request to the milk on a moving tray. The speech trigger reads arm encoders only. The policy receives the current transcript, camera measurements, earlier dialogue and actual motion history. The scoring code has no control channel.

## Physics and authority

The fixed seed is 0. The native initialization includes 0.5 s of settling before the first recorded state. Physics then advances in 50 ms controls. Each control has 25 MuJoCo intervals of 2 ms. The application logs host timestamps independently, including the end of each solver interval. A slow host can extend wall time.

The rail carries a 420 g carriage driven by a time-dependent force. The motor stays off for 5 s of simulation time, ramps for 1 s, cruises for 7 s and tapers for 14 s. Damping brings it to rest. The mechanism has no input from speech, commands, images or body measurements. The carton is a free body. Its motion comes from friction and contact. There is no attachment, object reset, moving grasp reference or automatic lead.

Each model line must supply `MOVE x y z pitch yaw roll speed grip`. XYZ is the grip-site position in base-frame mm. The tool rotation is `Rz(yaw) Ry(pitch) Rx(roll)` in degrees. Speed is 10–250 mm/s. Opening drive uses the native 10% increments from 0 through 100. Position and grip start concurrently. The Fast-RUA harness provides FK, reachability checks, straight-line time scaling, rotation interpolation and the native Panda OSC. An unreachable or malformed line is rejected. A torque limit stops the motion. At an interruption the adapter holds measured pose and current finger drive. The model decides what to do next.

## Camera evidence

The overhead and side cameras each produce 512 × 512 RGB and axial depth. A worker renders a frozen top view concurrently with the side camera. Its first RGB and depth arrays must exactly match the native single-thread view. Only camera matrices and depth feed the geometric measurements. Anonymous connected surfaces crossing the 40–100 mm height band are reported with image coordinates, XY extents, visible height, nearby low surface and reciprocal nearest-neighbor displacement. Occlusion can split a surface or merge a finger with it. Visible mesh and collision shell heights can differ.

For each exposure, `depth/<step>.npz` preserves both metric depth arrays, camera transforms, focal lengths, timing and measurement text. `queries/<seq>` preserves the delivered image, input and raw response. The audit recomputes the geometry and matches command lines to raw responses. Object identities enter only the offline comparison. Camera evidence establishes an observed change in commands after remeasurement. It cannot identify the model's private reasoning.

The independent 1920 × 1080 display camera reads the original states. Each requested step loads the recorded poses and runs forward kinematics with no integration. Scene and asset hashes, the generalized position hash and all geometry transforms must match. No frame interpolation is performed. The observer uses separate lighting and does not enter the policy.

## Acceptance criteria fixed before the first attempt

- The two recognized utterances identify juice then milk. An actual moving first command is interrupted while approaching the first object. New authority must execute with no further driven samples of the old version.
- After the edit, the free carton travels at least 20 mm horizontally while supported by the tray without either finger pad on it.
- Two distinct second-turn action queries must have different RGB, recomputed visual measurements, and a first command that ran before the later exposure. The closest visible patch must be within 28 mm of the audited body in each image. The body must move at least 5 mm between exposures. The model must change the commanded XY by at least 3 mm and move the endpoint closer to the newer measured XY. The report preserves command offsets, the measured corrections and the contact offsets independently.
- In the final 0.5 s, all 250 solver contacts must show both pads on the carton and no support from the tray. At control boundaries the carton must be at least 50 mm higher than at initialization and drift less than 8 mm relative to the gripper. The report records first and sustained grip timing and tray speed. Lifting after docking is distinct from clamping during travel.
- The audit checks timestamps, solver records, rail force, generalized positions and command authority. Missing evidence cannot pass. Failures count toward the same limit of three attempts.

## Reproduction

Run from the repository root. Use a private local cache `VL` and a read-only `V05_LIBERO_HOME` containing `sim/bin/python`, `upstream/harness/src`, `pro/assets` and the OSMesa libraries under `mesa/usr/lib/x86_64-linux-gnu`. The harness revision is `51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd`. The reference environment uses Python 3.11, MuJoCo 3.3.0, robosuite 1.5.2, rpent-liberopro 0.2.0, NumPy 1.26.4, Pillow 13.0.0 and OpenCV 4.11.0. The launcher isolates caches and disables CUDA.

```bash
export V="$(dirname "$PWD")"
export VL=/path/to/private/cache V05_LIBERO_HOME=/path/to/native/runtime
source tools/v05/libero/env.sh
"$V05_SIM_PY" -B -m pytest -p no:cacheprovider -q tests/test_v05_libero*.py
./run.sh v05 budget
./run.sh v05 audit libero /path/to/existing/attempt
```

The isolated transport test contains a rail and the actual carton collision solids with no robot, policy, speech or episode. It checks about 234.17 mm of travel and less than 0.02 mm of slip in that fixture. It provides no task success or takeover result. The separate `./run.sh v05 run libero` command consumes one attempt and requires the configured model and ASR services.
