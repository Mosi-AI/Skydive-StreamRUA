# RoboTwin · Hand to hand

[中文](twin.md) · [Full take](film/twin.mp4) · [Timed record](trace/twin.json) · [First audit](evidence/twin-1-first-check.json) · [Reassessment](evidence/twin-1-audit.json)

Two Panda arms exchange a single red bar in midair. The speaker first requests the blue tray. After the receiving arm begins carrying the bar, the speaker changes the destination to the orange tray. This is a custom task in RoboTwin 2.0. Each attempted run counts even if it fails.

## Fixed apparatus

The recording uses RoboTwin `11702113eb0ef07d57222e2de88770d020b925c5`, SAPIEN 3.0.0b1, CPU PhysX, Mesa lavapipe and seed 51. The two bases are 430 mm apart. The table defines Z = 0, +X points to the viewer’s left and +Y points toward the viewer.

- The 260 × 48 × 48 mm rigid foam bar has a single box collider. Its density of 32 kg/m³ gives a mass of 19.169 g. The chamfers and texture are visual. There are no attachments, resets or forces assisting the grasp.
- Both trays have a 370 × 148 mm interior, a floor 7 mm above the table and four 34 mm rims. Both stay fixed.
- During initialization only, each finger opens to its physical 40 mm stop. The upstream setting requests 50 mm. All subsequent hold steps retain the applied registers.

## What the model sees and controls

The model receives the unmarked 640 × 480 D435 RGB image, visible high-chroma surface measurements from optical depth, and both sets of encoders. It chooses the arm or pair, XYZ, orientation, grip, duration and observation time.

```text
MOVE6 L x y z roll pitch yaw grip ticks
MOVE6 R x y z roll pitch yaw grip ticks
MOVE6 LR xL yL zL rollL pitchL yawL gripL xR yR zR rollR pitchR yawR gripR ticks
```

Positions specify the pad midpoint in millimetres. Angles use degrees in `Rz(yaw) Ry(pitch) Rx(roll) R_down(0)`. At zero the gripper points down with its closing axis along +X. A drive of 0–100% commands 0–80 mm. A blocked gripper may measure a different gap. Each segment lasts 1–120 control ticks at 10 Hz. Both arms move together for LR. Otherwise, the other arm retains its setpoints, including pressure.

Before an entire line starts, IK, limits and nominal inter-arm clearance are checked at the requested 10 Hz endpoints, using the arms’ geometry and calibrated bases. The check does not read tabletop objects or plan alternate paths. Tracking error, between-tick contact and load still affect the 250 Hz dynamics. If a line is refused, the model sees the error and chooses what to do next. The interruption clears unapplied references.

## Independent speech and scoring

The audio source checks encoders, finger drives and joint-derived pad centres every 20 ms of simulated time. It looks for blocked closure above 55 mm, then both hands holding, then donor opening at least 3 mm beyond the shared gap in both the drive and measured reading. The receiving hand must remain blocked and move laterally at least 20 mm in either direction during an unfinished motion. The same test works for either donor. It starts sound only. A separate audit checks actual physical support.

Timing starts at the first audible packet or the final ASR event, as labelled. The carrying-hand clock ends at the first solver sample driven by the new request on that hand. Reversal starts at the first of ten consecutive samples in which the bar and receiving hand have both moved over 1 mm in the opposite direction relative to the pre-takeover position. A separate common metric reports the first new drive on either arm.

## Acceptance gates

1. Across the interval from first to last bottom-corner clearance of 20 mm, at least one hand must maintain two-pad contact at every sample. Each pad must exceed 10⁻⁶ N·s. No intervening loss of height or third support is allowed.
2. At least 20 consecutive samples (80 ms) require all four pads and at least 40 mm of clearance. Different hands must support the bar alone for at least 80 ms on either side of the exchange. Each exclusive window must bear more than 20% of the weight impulse.
3. Reconstruct the cue independently. At the edit, both the bar and the receiving hand must have moved at least 15 mm toward blue, reducing the bar’s planar distance by over 5 mm. The old segment must still be moving and receive an interruption in stream mode. Exclusive support must persist through takeover. Both must reverse by at least 20 mm afterward.
4. Exclude self and cross-arm impacts above threshold and any contact with the blue tray. At the end, the receiver’s jaw must have opened by over 3 mm from the shared grip, with no pad contacts. For 0.5 s, all rotated corners must remain inside orange, the bottom within 3 mm of its floor and drift within 1.5 mm and 1° of the final pose.

## Why two verdicts exist

**The first audit failed.** The original recording at `233e0fb` is unchanged. The test projected the normal contact impulses onto vertical and treated that projection as all support. A lateral pinch depends largely on tangential friction. The installed SAPIEN 3.0.0b1 callback forwards contact reports from PhysX. The [PhysX extraction code](https://github.com/NVIDIA-Omniverse/PhysX/blob/main/physx/include/PxSimulationEventCallback.h) constructs the reported vector by multiplying a normal by a scalar.

The revised offline check uses the recorded centre of mass of the free, uniform bar. For step duration Δt = 0.004 s, it estimates velocity by successive differences and non-gravity impulse by `m × (Δv − g Δt)`. It attributes support only while both opposing pads have pressure and there is no other support. It checks the whole interval, all 20-sample windows and non-overlapping endpoint estimates over 1, 2, 4, 8, 16 and 25 samples. It deducts a float32 quantization allowance of `4 × ULP(z) / (k × 9.81 × Δt²)` from k-step means. The threshold remains strictly above 0.20. Each residual including rounding must fit a friction budget of 0.30 times total normal magnitude.

Both hands passed the corrected gate. The measured positions and contact samples constrain the estimate. They cannot recover individual friction impulses. Keep the original verdict alongside the corrected one when citing this example.

## Read-only checks

Use a private CPU environment with `ROBOTWIN_HOME` pointing to the pinned installation. Set `V` to the experiment directory and `VL` to private storage. The commands below load recorded data only.

```bash
source tools/v05/twin/env.sh
"$V05_SIM_PY" -B -m pytest -p no:cacheprovider -q tests/test_v05_twin.py
./run.sh v05 audit twin "$RECORDED_DIRECTORY"
```

The raw directory stores 18 joint registers and velocities, 22 link poses, the free body’s transform, contact impulses and impact counts in `feedback.bin`. Its schema is in `meta.json`. Each substep has a timestamp in `physics-clock.jsonl`. The audit reconstructs commanded drives, link geometry and cue timing. Offline cameras render actual measured rigid poses with the upstream detailed GLBs. Rendering advances no physics.
