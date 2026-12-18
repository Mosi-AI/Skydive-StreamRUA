# Clear the breakfast table

[简体中文](guide.zh-CN.md) · [Full film](breakfast.mp4?raw=true) · [Model inputs and outputs](trace.json) · [Physics audit](audit.json) · [Media checks](film.json)

This LIBERO task runs continuously for 96.60 seconds in MuJoCo. GPT-6.3 Astra controls the Panda arm from images, depth and joint readings. Eight synthesized Mandarin utterances enter recognition in real time. Motion and sensor readings trigger the clips. Only recognized dialogue reaches the model.

## Follow a correction

From the project root run `./run.sh replay 8145` and open `http://127.0.0.1:8145/?lang=en&t=33.50&inspect=1`. The user is speaking for the fourth time, the model is finishing request 5 and the arm is moving with the carton in its grip.

Select “Follow executed action” to highlight the source line. Expand its input to see the image the model received. Use the arrow keys to step through control samples. When multiple samples share a 30 fps frame, the player displays their readings individually.

| Time | What to watch |
| --- | --- |
| 00:07 | The arm turns toward the milk on the moving tray. The carton travels 2.80 mm in the half second before the grasp. |
| 00:15 | The arm executes an action from request 3 while the model processes request 4. |
| 00:23 | The user adds a destination while the gripper closes. The model appends transport commands. A 1.93 s wait remains after lifting. |
| 00:33 | The destination changes from the basket to the tabletop. The next correction shifts the landing point about 55 mm left. |
| 00:50 | “Don’t let go” defers a queued release. The arm settles around 52.69 s. Turn 7 starts at 53.95 s and the model issues its explicit hold at 56.52 s. |
| 01:01 | “Finish what you started” brings back the orange juice. It comes to rest on the basket floor, 12.88 mm off center horizontally. |

## Read the three tracks

**Voice** is the [audio sent to recognition](../voice/breakfast/sources.json). **Model** spans in-flight requests including service and transport waits. **Motion** uses measured tool travel and gripper separation. The arm moved during 39.56 of 55.58 seconds of model requests. All three tracks were active together for 3.88 seconds.

On turns 2, 4, 5 and 7, final recognition to the first physics substep of a new action took 3.74, 5.44, 5.62 and 3.28 seconds. Both fingers contacted the carton at all 10,150 integration samples from the start of turn 4 to the start of turn 7. The presentation view is reconstructed from the recorded state with all waits retained. These measurements describe one run.
