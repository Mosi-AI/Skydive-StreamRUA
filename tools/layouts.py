"""Run one unchanged user request from six fresh LIBERO initializations.

Each reset gets one independent answer. Reverse both crops and their anonymous
measurements in the second trial per seed. No command, action or completion is
read from the demonstration cases. The model runs to completion before control.
Film times are simulation time. These trials do not measure interactive latency.

./run.sh layouts --output runs/new-layouts
./run.sh layouts --gallery runs/new-layouts
./run.sh layouts --verify docs/data/layouts.json
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.replay_profile import check as check_profile
from streamrua.program import compile_text, measure, motion_goal, parse

INSTRUCTION = "把牛奶放进篮子里。"
TRIALS = [(seed, reverse) for seed in range(1, 7) for reverse in [False, True]]


def require(test, message):
    if not test:
        raise ValueError(message)


def plan(seed=None):
    if seed is None:
        return TRIALS
    require(type(seed) is int and 1 <= seed <= 6, "Unknown layout seed")
    return [(seed, False), (seed, True)]


def worker(threads, profile, folder):
    """Separate CPU model environment. Only the query and RGB files cross over."""
    from streamrua.model import TOKENS, decide, emit
    from PIL import Image
    import torch

    if profile == "35b":
        from experiments.models.qwen4 import cpu_model

        model, processor, info = cpu_model(threads, folder)
    else:
        from tools.attribution import cpu_model

        model, processor, info = cpu_model(threads, profile, folder)
    tok = processor.tokenizer
    choices = [tok.encode(t, add_special_tokens=False) for t in TOKENS]
    require(all(len(ids) == 1 for ids in choices), "Unexpected selection tokens")
    ids = [row[0] for row in choices]
    emit(info)
    with torch.inference_mode():
        for line in sys.stdin:
            query, paths = json.loads(line)
            frames = []
            for path in paths:
                with Image.open(path) as frame:
                    frames.append(frame.convert("RGB"))
            result = decide(model, processor, ids, query, frames)
            if motion_goal(query, result["selected"]) is not None:
                text = compile_text(processor, query, result["selected"])
                model.model.rope_deltas = None
                batch = tok(text, return_tensors="pt")
                start = time.monotonic_ns()
                output = model.generate(
                    **batch, do_sample=False, use_cache=True, max_new_tokens=240
                )
                generated = output[0, batch.input_ids.size(-1) :].tolist()
                result.update(
                    generation_ns=time.monotonic_ns() - start,
                    motion_prompt=text,
                    generated_ids=generated,
                    text=tok.decode(generated, skip_special_tokens=True),
                )
            emit(result)


@contextmanager
def predictor(threads, profile, folder):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    python = env["STREAMRUA_MODEL_PY"]
    if profile == "35b":
        python = env.get(
            "STREAMRUA_Q4_PY", str(Path(env["STREAMRUA_HOME"]) / "q4/bin/python")
        )
    if not Path(python).is_file():
        raise RuntimeError("Install the inference environment for this checkpoint")
    cmd = [python, "-Bu", __file__, "--worker", str(threads)]
    cmd.extend(["--model", profile])
    if folder is not None:
        cmd.extend(["--folder", str(folder.resolve())])
    with subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:

        def read():
            line = process.stdout.readline()
            require(line, "CPU model worker exited before sending a result")
            return json.loads(line)

        def infer(query, paths):
            print(json.dumps([query, paths]), file=process.stdin, flush=True)
            return read()

        try:
            yield read(), infer
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
        require(process.returncode == 0, "Model worker failed")


def execute(world, rows, proposals, prediction, commit):
    from streamrua.arm import Arm, Stream
    from streamrua.motion import decode
    from streamrua.runtime import observe_state

    selected = prediction["selected"]
    require(selected in ("1", "2"), "No movement selected")
    intent = decode(selected, proposals, None)
    stream = Stream(1)
    for line in prediction["text"].splitlines():
        if line.strip():
            stream.push(
                dict(
                    index=len(stream.lines), text=line.strip(), call=parse(line).data()
                )
            )
    require(stream.lines and stream.lines[-1]["text"] == "E", "Incomplete program")
    arm = Arm(rows[-1])
    arm.apply(intent, rows[-1], 1, stream)
    while arm.phase != "complete":
        require(world.step_count < 600, "Motion exceeded 600 steps")
        values = arm.control(world, rows[-1], False, 0.6)
        require(not arm.guard, f"Controller rejected action ({arm.guard})")
        source = arm.source()
        packet = dict(
            phase=arm.phase,
            action=values,
            arm=source,
            waypoint=list(arm.plan[0].xyz),
            grip=arm.grip,
        )
        world.step(values)
        row = observe_state(world, packet, rows[-1])
        commit(row)
        arm.advance(row)
    require(arm.index == len(stream.lines) - 1, "Did not reach the final instruction")


def trial(seed, reverse, *, folder=None, infer=None, replay=None, film=None):
    from streamrua.audit import physical_outcome
    from streamrua.evidence import Movie, encode, inputs, pixels_sha, save
    from streamrua.physics import World, SETTLE, MILK, JUICE, HZ
    from streamrua.runtime import observe_state

    rows = []
    with ExitStack() as stack:
        if folder:
            folder.mkdir()
            log = stack.enter_context((folder / "steps.jsonl").open("x"))
            movie = Movie(folder / "sim.mp4")
            stack.callback(movie.close)
        world = World(stream=True, seed=seed)
        stack.callback(world.close)

        def commit(row):
            rows.append(row)
            if folder:
                print(encode(row), file=log)
                movie.push(world.camera(), round(row["step"] * 1e9 / HZ))

        for i in range(SETTLE + 1):
            action = [0.0] * 6 + [-1.0] if i else None
            if action:
                world.step(action)
            commit(
                observe_state(
                    world,
                    dict(phase="settle" if i else "reset", action=action),
                    rows[-1] if i else None,
                )
            )
        proposals = world.candidates()
        if reverse:
            proposals.reverse()
        frames = inputs(world.camera(), proposals)
        origin = {k: v["pos"] for k, v in rows[-1]["objects"].items()}
        query = dict(
            seq=1,
            version=1,
            previous="",
            paused=False,
            held=None,
            instruction=INSTRUCTION,
            measurements=measure(rows[-1], proposals, origin),
        )
        data = dict(
            seed=seed,
            reverse=reverse,
            proposals=proposals,
            query=query,
            rgb_sha256=[pixels_sha(img) for img in frames],
        )
        if replay is not None:
            require(
                all(replay[k] == v for k, v in data.items()),
                "Reset, image or prompt mismatch",
            )
            prediction = replay["prediction"]
        else:
            paths = []
            for name, frame in zip(("scene", "first", "second"), frames, strict=True):
                paths.append(str(folder / f"{name}.png"))
                frame.save(paths[-1])
            save(folder / "input.json", data)
            response = infer(query, paths)
            save(folder / "response.json", response)
            require(
                response["rgb_sha256"] == data["rgb_sha256"], "Image transport error"
            )
            prediction = {
                k: response[k]
                for k in (
                    "selected",
                    "raw_top_text",
                    "logits",
                    "margin",
                    "text",
                    "generated_ids",
                )
                if k in response
            }
            for key in ("prompt", "motion_prompt"):
                if key in response:
                    prediction[key + "_sha256"] = hashlib.sha256(
                        response[key].encode()
                    ).hexdigest()
        error = None
        try:
            execute(world, rows, proposals, prediction, commit)
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
        milk = physical_outcome(rows, MILK)
        juice = physical_outcome(rows, JUICE)
        ok = (
            error is None
            and rows[-1]["libero_success"]
            and milk["lift_ok"]
            and milk["stable_in_basket"]
            and juice["untouched"]
        )
        digest = hashlib.sha256()
        for row in rows:
            # Bind every 7-D control and source instruction to its resulting MuJoCo state.
            record = [row.get("arm"), row["action"], row["state_sha256"]]
            digest.update((encode(record) + "\n").encode())
        if film is not None:
            starts = [
                i
                for i in range(SETTLE + 1, len(rows))
                if rows[i - 1].get("arm") != rows[i]["arm"]
            ]
            require(
                film["hz"] == HZ
                and film["frames"] == len(rows)
                and film["starts"] == starts
                and film["phases"] == [rows[i]["phase"] for i in starts],
                "Unexpected control-to-frame mapping",
            )
        data.update(
            prediction=prediction,
            steps=len(rows) - 1,
            error=error,
            trajectory_sha256=digest.hexdigest(),
            held_steps=milk["held_steps"],
            lift_mm=round(1000 * milk["lift_peak_m"], 2),
            stable=milk["stable_in_basket"],
            other_untouched=juice["untouched"],
            libero_success=rows[-1]["libero_success"],
            passed=ok,
        )
        if folder:
            save(folder / "result.json", data)
            world.camera().save(folder / "final.png")
        return data


def images(paths, recorded):
    """Bind lossless input files to the RGB bytes passed to the model."""
    from PIL import Image
    from streamrua.evidence import pixels_sha, inputs

    frames = []
    for path in paths:
        with Image.open(path) as img:
            require(img.format == "PNG" and img.mode == "RGB", "Expected RGB PNG")
            frames.append(img.copy())
    expected = recorded["rgb_sha256"]
    require(
        len(expected) == 3
        and list(map(pixels_sha, frames)) == expected
        and list(map(pixels_sha, inputs(frames[0], recorded["proposals"]))) == expected,
        "Layout RGB input mismatch",
    )
    return {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in zip(expected, paths, strict=True)
    }


def trial_digest(result):
    text = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def cpu_times(trial, response):
    """Retain intervals, never absolute host clocks, from the actual model reply."""
    require(
        response["instruction"] == trial["query"]["instruction"]
        and response["rgb_sha256"] == trial["rgb_sha256"],
        "Response from a different layout",
    )
    for key, expected in trial["prediction"].items():
        if key in ("prompt_sha256", "motion_prompt_sha256"):
            value = hashlib.sha256(
                response[key.removesuffix("_sha256")].encode()
            ).hexdigest()
        else:
            value = response[key]
        require(value == expected, f"Layout response mismatch in {key}")
    return dict(
        result_sha256=trial_digest(trial),
        visual_ns=round(response["inference_ms"] * 1_000_000),
        forward_ns=response["forward_end_ns"] - response["forward_start_ns"],
        generation_ns=response.get("generation_ns"),
    )


def timing_summary(trials, times):
    from tools.check_pairs import ranks

    visual, forward, generation = [], [], []
    for trial, item in zip(trials, times, strict=True):
        total, model, text = (
            item[k] for k in ("visual_ns", "forward_ns", "generation_ns")
        )
        require(
            item["result_sha256"] == trial_digest(trial)
            and type(total) is int
            and type(model) is int
            and 0 < model <= total,
            "Layout visual timing mismatch",
        )
        if "generated_ids" in trial["prediction"]:
            require(type(text) is int and text > 0, "Missing generation time")
            generation.append(text / 1e6)
        else:
            require(text is None, "Unexpected generation time")
        visual.append(total / 1e6)
        forward.append(model / 1e6)
    return dict(
        visual_ms=ranks(visual),
        forward_ms=ranks(forward),
        generation_ms=ranks(generation),
    )


def check_timing(study):
    times = study["cpu_times"]
    expected = timing_summary(study["trials"], times["rows"])
    require(
        study["device"] == "cpu" and times["summary"] == expected, "CPU timing summary"
    )


def gallery(folder, out=None):
    """Package the original films only once when both orders were identical."""
    from streamrua.evidence import encode, save
    from streamrua.physics import HZ, SETTLE

    doc = json.loads((folder / "layouts.json").read_text())
    out = out or folder / "gallery"
    out.mkdir()
    media, files, times = {}, {}, []
    pictures = out / "layout-inputs"
    pictures.mkdir()
    for (seed, rev), rec in zip(plan(doc.get("only_seed")), doc["trials"], strict=True):
        path = folder / f"{seed}-{'reversed' if rev else 'normal'}"
        require(json.loads((path / "result.json").read_text()) == rec, str(path))
        times.append(cpu_times(rec, json.loads((path / "response.json").read_text())))
        frames = [path / name for name in ("scene.png", "first.png", "second.png")]
        for (digest, file_sha), image in zip(
            images(frames, rec).items(), frames, strict=True
        ):
            if digest in files:
                require(files[digest] == file_sha, "Image encoding differs")
            else:
                files[digest] = file_sha
                shutil.copyfile(image, pictures / (digest + ".png"))
        rows = [
            json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()
        ]
        require(len(rows) == rec["steps"] + 1, "Missing state")
        starts, digest = [], hashlib.sha256()
        calls = rec["prediction"].get("text", "").strip().splitlines()
        for i, row in enumerate(rows):
            require(row["step"] == i, "Step out of order")
            arm = row.get("arm")
            digest.update(
                (encode([arm, row["action"], row["state_sha256"]]) + "\n").encode()
            )
            if i <= SETTLE:
                require(arm is None, "Unexpected command while settling")
                continue
            idx = arm["index"]
            if idx == len(starts):
                starts.append(i)
            require(idx == len(starts) - 1 and idx >= 0, "Skipped arm instruction")
            require(parse(calls[idx]).data() == arm["call"], "Arm source mismatch")
        key = digest.hexdigest()
        require(key == rec["trajectory_sha256"], "Trajectory digest mismatch")
        clip = path / "sim.mp4"
        sha = hashlib.sha256(clip.read_bytes()).hexdigest()
        if key in media:
            require(media[key]["starts"] == starts, "Inconsistent timing")
            # Reuse the existing recording only when the encoded video is identical.
            require(sha == media[key]["sha256"], "Recording differs")
            continue
        name = f"layout-{seed}" + ("-reverse" if rev else "") + ".mp4"
        shutil.copyfile(clip, out / name)
        media[key] = dict(
            file=name,
            sha256=sha,
            starts=starts,
            hz=HZ,
            frames=len(rows),
            phases=[rows[i]["phase"] for i in starts],
        )
    doc["media"] = media
    doc["images"] = files
    doc["cpu_times"] = dict(rows=times, summary=timing_summary(doc["trials"], times))
    label = {
        "Fast-RUA-4B-SFT": "layouts",
        "Fast-RUA-9B-SFT": "layouts9",
        "Fast-RUA-Qwen4-35B-A3B-SFT": "layouts35",
    }[doc["model"]]
    save(out / f"{label}.json", doc)
    (out / f"{label}.js").write_text(f"window.{label.upper()}=" + encode(doc) + ";\n")
    print(len(media), "unique films in", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--gallery", type=Path)
    parser.add_argument("--destination", type=Path, help="New directory for --gallery")
    parser.add_argument(
        "--model",
        choices=("4b", "9b", "35b"),
        default="4b",
        help="CPU inference only. Larger checkpoints are separate experiments.",
    )
    parser.add_argument("--folder", type=Path, help="Verified checkpoint directory")
    parser.add_argument(
        "--seed",
        type=int,
        choices=range(1, 7),
        help="Run just one pair of fresh layouts",
    )
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.worker:
        return worker(args.worker, args.model, args.folder)
    if not args.output and (args.model != "4b" or args.folder or args.seed):
        parser.error("Choose a model, seed or checkpoint folder only for new rollouts")
    if args.gallery:
        return gallery(args.gallery, args.destination)
    if args.destination:
        parser.error("--destination requires --gallery")
    from streamrua.evidence import save

    trials = []
    if args.verify:
        report = json.loads(args.verify.read_text())
        if "cpu_times" in report:
            check_timing(report)
        for (seed, reverse), recorded in zip(
            plan(report.get("only_seed")), report["trials"], strict=True
        ):
            if "images" in report:
                paths = [
                    args.verify.parent / "layout-inputs" / (k + ".png")
                    for k in recorded["rgb_sha256"]
                ]
                digests = images(paths, recorded)
                require(
                    all(report["images"][k] == v for k, v in digests.items()),
                    "Layout PNG file mismatch",
                )
            film = (
                report["media"][recorded["trajectory_sha256"]]
                if "media" in report
                else None
            )
            result = trial(seed, reverse, replay=recorded, film=film)
            check_profile(
                "Layout replay",
                recorded,
                result,
                detail=f" at seed {seed}, reverse {reverse}",
            )
            print(seed, reverse, "reproduced", result["steps"], result["passed"])
            trials.append(result)
    else:
        args.output.mkdir(exist_ok=False, parents=True)
        with predictor(args.threads, args.model, args.folder) as (info, infer):
            save(args.output / "model.json", info)
            if args.seed is not None:
                info["only_seed"] = args.seed
            for seed, reverse in plan(args.seed):
                folder = args.output / f"{seed}-{'reversed' if reverse else 'normal'}"
                result = trial(seed, reverse, folder=folder, infer=infer)
                print(
                    folder.name,
                    result["prediction"]["selected"],
                    result["steps"],
                    result["passed"],
                    result["error"],
                )
                trials.append(result)
        save(args.output / "layouts.json", dict(**info, trials=trials))
    print(sum(t["passed"] for t in trials), "/", len(trials), "physical passes")


if __name__ == "__main__":
    main()
