"""Measure the presentation delay of a CPU-only, fixed-control MuJoCo replay."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ("D01", "D05", "D07", "D01-late")
BUFFERS = (210, 175)
SHORT_BUFFERS = (175, 135)


class Viewer:
    def public(self):
        r = self.current
        return dict(
            ready=True,
            active=r["version"],
            requested=r["requested"],
            phase=r["phase"],
            step=r["step"],
            target=r["target"],
            commands=[],
            mode="replay",
            checkpoint="Replayed controls · display test only",
            can_send=False,
        )

    def submit(self, *args, **kwargs):
        raise ValueError("Read-only camera measurement")


@contextmanager
def start_client(folder, browser, port, settle, last):
    child = subprocess.Popen(
        [
            "node",
            str(browser / "display.mjs"),
            str(folder),
            str(port),
            str(settle),
            str(last),
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    try:
        deadline = time.monotonic() + 60
        while not (folder / "ready").exists():
            if child.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Browser failed to attach to the replay")
            time.sleep(0.05)
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def trial(folder, label, delay, browser):
    from streamrua.physics import World, SETTLE
    from streamrua.live import Server
    from streamrua.evidence import Ledger, Recorder, now
    from tools.traces import TRACE_DIR, load

    rows = load(label, TRACE_DIR)["steps"]
    folder.mkdir()
    with ExitStack() as stack:
        world = World(stream=True)
        stack.callback(world.close)
        ledger = stack.enter_context(closing(Ledger(folder)))
        viewer = Viewer()
        server = stack.enter_context(closing(Server(viewer, 0, None)))
        recorder = stack.enter_context(
            closing(Recorder(world, ledger, server.publish, display_ms=delay))
        )
        due = None
        for step, ref in enumerate(rows):
            if due is not None:
                time.sleep(max(0, (due - now()) / 1e9))
            begin = now()
            if step:
                world.step(ref["action"])
            end = now()
            if any(ref[k] != v for k, v in world.state().items()):
                raise ValueError(f"Physics differs at step {step}")
            row = dict(ref, begin_ns=begin, end_ns=end)
            for key in ("rgb_sha256", "render_ns", "display_ns"):
                row.pop(key, None)
            viewer.current = row
            frame = recorder.capture(world, row)
            if step == SETTLE:
                frame.image.result()
                process = stack.enter_context(
                    start_client(
                        folder, browser, server.http.server_port, SETTLE, len(rows) - 1
                    )
                )
                gc.collect()
                if gc.isenabled():
                    gc.disable()
                    stack.callback(gc.enable)
                due = now()
            elif step > SETTLE:
                due = max(due, begin - 10_000_000) + 50_000_000
        if process.wait(timeout=30):
            raise RuntimeError("Browser measurement failed")
    actual = [json.loads(s) for s in (folder / "steps.jsonl").read_text().splitlines()]
    if [r["rgb_sha256"] for r in rows] != [r["rgb_sha256"] for r in actual]:
        raise ValueError("Camera differs from recording")
    metrics = json.loads((folder / "metrics.json").read_text())
    sync = min(metrics["sync"], key=lambda x: x["after"] - x["at"])
    offset = sync["server"] - (sync["after"] + sync["at"]) / 2
    origin = actual[SETTLE + 1]["begin_ns"] / 1e6
    return dict(
        label=label,
        display_ms=delay,
        chromium=(folder / "ready").read_text(),
        trace=json.loads((TRACE_DIR / "manifest.json").read_text())[label],
        rtt_ms=sync["after"] - sync["at"],
        settle=SETTLE,
        begin_ms=[round(r["begin_ns"] / 1e6 - origin, 4) for r in actual[SETTLE + 1 :]],
        stages_ms=stage_times(actual[SETTLE + 1 :]),
        present_ms=[
            [f["step"], round(f["present"] + offset - origin, 4)]
            for f in metrics["frames"]
            if f["step"] > SETTLE and "present" in f
        ],
    )


STAGES = ("end", "scene", "render", "display")


def stage_times(rows):
    """Use the server clock throughout. Display means published to the frame queue."""
    origin = rows[0]["begin_ns"] / 1e6
    return {
        stage: [round(r[stage + "_ns"] / 1e6 - origin, 4) for r in rows]
        for stage in STAGES
    }


def check_stages(starts, clocks):
    if set(clocks) != set(STAGES):
        raise ValueError("Missing camera stage")
    previous = -math.inf
    for start, end, scene, render, sent in zip(
        starts, *(clocks[k] for k in STAGES), strict=True
    ):
        if not (start <= end <= scene <= render <= sent < math.inf and previous < sent):
            raise ValueError("Invalid camera stage order")
        previous = sent


def describe_gap(item, previous, step, elapsed):
    first = item["settle"] + 1
    i, j = previous - first, step - first
    result = dict(
        case=item["label"],
        from_step=previous,
        to_step=step,
        present_gap_ms=round(elapsed, 4),
        control_gap_ms=round(item["begin_ms"][j] - item["begin_ms"][i], 4),
    )
    if "stages_ms" in item:
        clocks = item["stages_ms"]
        for name in STAGES:
            result[name + "_gap_ms"] = round(clocks[name][j] - clocks[name][i], 4)
        result["render_age_ms"] = round(clocks["render"][j] - item["begin_ms"][j], 4)
    return result


def summarize(rows, cases, buffers=BUFFERS):
    if buffers not in (BUFFERS, SHORT_BUFFERS):
        raise ValueError("Unknown camera comparison")
    order = [
        (label, ms)
        for i, label in enumerate(cases)
        for ms in (buffers if i % 2 == 0 else buffers[::-1])
    ]
    if [(r["label"], r["display_ms"]) for r in rows] != order:
        raise ValueError("Unexpected test order")
    directory = ROOT / "docs/data/traces"
    hashes = json.loads((directory / "manifest.json").read_text())
    lengths = {}
    for label in cases:
        if label not in CASES:
            raise ValueError("Unrecognized camera replay")
        raw = (directory / f"{label}.json.gz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[label]:
            raise ValueError("Modified source recording")
        lengths[label] = len(json.loads(gzip.decompress(raw))["steps"])
    if len({item["chromium"] for item in rows}) != 1:
        raise ValueError("Mixed Chromium versions")
    result = {}
    for ms in buffers:
        ages, gaps, expected = [], [], 0
        longest, slowest = -math.inf, None
        for item in rows:
            if item["display_ms"] != ms:
                continue
            label = item["label"]
            first = item["settle"] + 1
            count = lengths[label] - first
            starts = item["begin_ms"]
            if "stages_ms" in item:
                check_stages(starts, item["stages_ms"])
            if (
                item["trace"] != hashes[label]
                or first != 13
                or not 0 <= item["rtt_ms"] < math.inf
                or len(starts) != count
                or not all(map(math.isfinite, starts))
                or not starts
                or starts[0] != 0
                or any(a >= b for a, b in zip(starts, starts[1:]))
            ):
                raise ValueError("Invalid replay clock or reference")
            expected += count
            prev, stamp = first - 1, None
            for step, t in item["present_ms"]:
                if not (
                    type(step) is int
                    and prev < step < first + count
                    and math.isfinite(t)
                    and t >= starts[step - first]
                ):
                    raise ValueError("Out-of-order frame")
                if stamp is not None:
                    if t < stamp:
                        raise ValueError("Non-monotonic presentation")
                    gap = round(t - stamp, 4)
                    gaps.append(gap)
                    if gap > longest:
                        longest = gap
                        slowest = describe_gap(item, prev, step, gap)
                ages.append(t - starts[step - first])
                prev, stamp = step, t
        if not gaps or not ages:
            raise ValueError("No frame pairs")

        def quantile(values, p):
            return round(sorted(values)[math.ceil(p * len(values)) - 1], 2)

        result[ms] = dict(
            expected=expected,
            frames=len(ages),
            missing=expected - len(ages),
            age_p50_ms=quantile(ages, 0.5),
            age_p95_ms=quantile(ages, 0.95),
            age_max_ms=quantile(ages, 1),
            gap_count=len(gaps),
            gap_p50_ms=quantile(gaps, 0.5),
            gap_p95_ms=quantile(gaps, 0.95),
            gap_max_ms=quantile(gaps, 1),
            over_100=sum(v > 100 for v in gaps),
            longest_gap=slowest,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--browser", type=Path, default=ROOT / "tools/browser")
    parser.add_argument("--short", action="store_true", help="Only run D01 twice")
    parser.add_argument(
        "--low-latency",
        action="store_true",
        help="Compare 175 and 135 ms instead of 210 and 175 ms",
    )
    args = parser.parse_args()
    buffers = SHORT_BUFFERS if args.low_latency else BUFFERS
    cases = CASES[:1] if args.short else CASES
    if args.verify:
        rows = json.loads(gzip.decompress(args.verify.read_bytes()))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.output.mkdir(parents=True)
        rows = []
        for i, label in enumerate(cases):
            for ms in buffers if i % 2 == 0 else buffers[::-1]:
                print(label, ms, flush=True)
                rows.append(
                    trial(args.output / f"{label}-{ms}", label, ms, args.browser)
                )
        with (args.output / "display.json.gz").open("xb") as out:
            out.write(
                gzip.compress(
                    json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(),
                    mtime=0,
                )
            )
    print(json.dumps(summarize(rows, cases, buffers), indent=2))
