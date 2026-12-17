# Verification and limitations

[中文](validation.zh.md) · [Overview](../../README.en.md) · [Serial vs streaming](../../COMPARISON.md) · [Runtime](../../RUNTIME.md)

From the repository root run `python3 -B tools/check_release.py`. Python 3.10+ is sufficient. The same command runs in [CI](../../.github/workflows/ci.yml). A file that exists only in a developer’s working directory cannot satisfy a link in a Git checkout. An extracted source archive is checked against its own file tree.

## Evidence in this snapshot

- [Six episodes](../data/episodes.json) contain 17 spoken requests. Their 114 executed commands match the corresponding generated text and recorded control step. [The edit list](../data/cut.json) indexes the three source episodes used by the trailer.
- [Seven video digests](../data/verification.json) identify 20,073 video frames in total. Packaging checked decoded frame timestamps and audio against the earlier full exports. The portable check verifies file hashes and timeline consistency. It cannot recreate the source recordings.
- [RoboTwin](../data/comparison.json) contains 12 paired layouts, separate from the selected movies. The offline check recalculates timing reductions and the paired interval. The two [additional comparisons](../data/other-pairs.json) retain unsuccessful outcomes.
- [Local replay](../index.html) is served with `./run.sh preview 8127`. Select a scene and choose **Play at correction** to align two recordings. The timing chart uses measured block displacement.

## What the recordings establish

LIBERO uses Fast-RUA 9B and native Python tools. [Juice](../data/juice.json) and [milk](../data/milk.json) end with identical PCM and opposite target histories. The model supplied motion speeds. Some orientation components followed the native tool defaults. The Astra examples use a downward tool axis with model-selected yaw. The [two-arm example](../data/team.json) divides two transfers between arms. It does not pass a block from one gripper to another.

RoboDojo is continuous within each recording. Maximum return errors were [0.385 mm](../data/car.json) and [0.774 mm](../data/shampoo.json) in simulation. All six films are selected successes. They cannot estimate population success rates or real-world robot accuracy. The source data, model outputs and simulated control are unchanged by subtitles and editing.

This standalone branch contains presentation evidence and the simulation runtime. The historical video collection, raw session directories, server-side measurements and model weights are outside its scope. New model and hosted service results may differ.
