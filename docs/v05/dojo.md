# RoboDojo · A desk in progress

[中文说明](dojo.zh-CN.md)

The user asks for the white toy car, interrupts the handoff to have it returned, then asks to see the shampoo. The fourth turn refers to the bottle as “it” and requests the free space between a pen and the user. The fifth turn asks to resume the original handoff without naming the car. All five [spoken clips](voice/credits.json) enter the streaming recognizer. The policy hears only completed transcripts and earlier dialogue. This is a custom interaction with its own scoring criteria.

## What the model controls

RoboDojo General Pickup layout 3, set 0, runs once per attempt in native Isaac Sim 5.1. Seed 1 applies the same planar transform to all eleven bodies before reset. The left X5 remains parked. The controller receives 640 × 480 head RGB, visible depth surfaces in table coordinates, measured right-arm encoders and jaw drive. A fresh session restores the initial sensor view and prior commands that actually started. Body names, poses, contact flags and scoring stay outside the action prompt.

Each line gives an absolute tool pose, jaw drive and duration. `MOVE6 x y z roll pitch yaw grip ticks` follows a straight translation with the shortest rotation. `MOVEJ6` takes the same fields and interpolates joints to the specified pose, permitting a different wrist winding. The model chooses the path. Invalid IK or excessive joint increments reject the whole line. Nothing inserts a detour or releases the jaws.

XYZ is in mm at the pad midpoint. Positive X is right and negative Y is toward the user. Rotation is `Rz(yaw) Ry(pitch) Rx(roll) R_down` in degrees. Drive 0–100% commands a gap of 0–88 mm. Contact can block closure. Each line spans 1–120 control ticks. `OBSERVE` requests another measurement. `END` yields to the user.

## Timing and evidence

In Stream mode the first audible packet triggers interruption at the next control boundary. The remaining segment and queue are discarded. The last drive stays applied, including grip pressure. Only the new ASR final can authorize the next action. The external speaker uses measured pad height, travel, opening and control status. It has no object or contact inputs, so an unsuccessful grasp can also trigger speech.

One 40 ms **simulation** tick contains ten 4 ms PhysX substeps. Wall time includes solver, rendering, inference and recording delays. The audit uses the first recorded solver sample under a new command. It separately reports the first changed drive packet and, on undo, 2 mm of measured positive Y travel from the pre-takeover pose.

A separate 1920 × 1080 tripod records every driven tick, six settling ticks, visible encoder changes and sensor requests. Quiet holds use a 400 ms host-clock threshold checked at control boundaries. The spectator looks from the user’s side. `exposures.jsonl` contains native pixel hashes, camera calibration and times. The audit decodes every film PNG, verifies the first image reused for history, reconstructs the depth description, checks raw commands by forward kinematics and verifies all 250 Hz actuator targets and joint samples.

## Criteria fixed before the first attempt

- At the interruption the car must have risen at least 80 mm and moved at least 40 mm toward the user during an unfinished command. Its return must stay within 25 mm and 25° of the original pose through the intervening task.
- After each release, the object must be table-supported without bilateral contact and the jaws open more than 75 mm for five ticks. A subsequent pickup requires fresh post-release imagery.
- The bottle must rise at least 80 mm. Its final centre must be within 130 mm laterally of the pen and at least 120 mm closer to the user. Its broad face must lie within 15° of horizontal, with at most 10 mm subsequent drift.
- The final five ticks require the resumed car handoff to maintain both displacement thresholds. During each elevated span above 40 mm and across critical speech windows, both fingers must touch the same object in at least five of ten substeps per tick, with zero table support. The nine distractors must each stay within 15 mm of their original position.

## Reproduction

Run the following from the clone root with a private client containing Python 3.10, NumPy, Pillow and imageio-ffmpeg. The tests use pytest and require no simulator. Audit also needs the original CPU Zipformer installation.

```bash
export V="$(dirname "$PWD")" VL=/path/to/private/cache
export V05_DOJO_PY="$VL/dojo/client/bin/python"
source tools/v05/dojo/env.sh
"$V05_SIM_PY" -B -m pytest -p no:cacheprovider -q tests/test_v05_dojo*.py
./run.sh v05 budget
./run.sh v05 audit dojo /path/to/existing/attempt
```

A live attempt requires a separate Isaac Kit process, read-only native assets, local material cache and a private writable Kit root. Isolate exactly one free headless NVIDIA GPU for CUDA, Vulkan and NVML and monitor ownership through shutdown. Use the Kit interpreter and a new mode-0700 socket directory inside that worker. The launcher checks the layout and device before listening. The worker accepts one client and exits on disconnect.

```bash
python -B -m tools.v05.dojo.worker --run --repo-root "$ROBODOJO_ROOT" \
  --experience "$ISAAC_EXPERIENCE" --portable-root "$PRIVATE_KIT_ROOT" \
  --material-cache "$LOCAL_MATERIALS" --socket "$PRIVATE_DIR/bridge.sock"
```

After the readiness message, set `STREAMRUA_V05_ISAAC_SOCKET` to the matching socket on the client host. With the local ASR and authorized Astra provider configured, `./run.sh v05 run dojo` consumes one of three slots including failures. The controls and thresholds describe the protocol. A successful physical result requires an audited attempt.
