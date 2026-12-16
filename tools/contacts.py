"""Compare the current Panda contact reader with robosuite on identical states.

Each measurement reads all contacts for both cartons. Alternate which reader
runs first. No rendering, model call or simulation step is included in the time.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import ranks, require


def reference(world):
    from streamrua.physics import BASKET, CARTONS

    env = world.env.env
    gripper = world.gripper
    groups = gripper.important_geoms
    contacts = {}
    for obj in CARTONS:
        target = env.get_object(obj)
        contacts[obj] = dict(
            left_pad=bool(env.check_contact(groups["left_fingerpad"], target)),
            right_pad=bool(env.check_contact(groups["right_fingerpad"], target)),
            any_gripper=bool(env.check_contact(gripper, target)),
            on_table=bool(env.check_contact("floor", target)),
            on_basket=bool(env.check_contact(env.get_object(BASKET), target)),
            grasp=bool(env._check_grasp(gripper, target)),
            in_basket=bool(env._eval_predicate(["in", obj, "basket_1_contain_region"])),
        )
    return contacts


def summarize(records):
    totals = [[], []]
    for name, times in records.items():
        for row in times:
            require(
                len(row) == 2 and all(type(ns) is int and ns > 0 for ns in row),
                "Invalid contact timings " + name,
            )
            for n in (0, 1):
                totals[n].append(row[n] / 1e6)
    return dict(robosuite_ms=ranks(totals[0]), indexed_ms=ranks(totals[1]))


def compare(label):
    from streamrua.physics import World
    from tools.traces import TRACE_DIR, load
    from streamrua.replay_profile import Series

    states = Series("Contact trajectory")

    rows = load(label, TRACE_DIR)["steps"]
    times = []
    with closing(World(stream=True)) as world:
        readers = [reference, World.contacts]
        for step, row in enumerate(rows):
            if step:
                world.step(row["action"])
            pair = [None, None]
            for n in (1, 0) if step % 2 else (0, 1):
                start = monotonic_ns()
                flags = readers[n](world)
                pair[n] = monotonic_ns() - start
                require(
                    flags == row["contacts"], f"Contact mismatch on {label} step {step}"
                )
            states.append(row["state_sha256"], world.state()["state_sha256"])
            times.append(pair)
    states.verify()
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Use a new output file")
    manifest = json.loads((ROOT / "docs/data/traces/manifest.json").read_text())
    names = args.names or list(manifest)
    require(
        len(set(names)) == len(names) and set(names) <= set(manifest),
        "Unknown or repeated trace",
    )
    rows = {}
    for name in names:
        rows[name] = compare(name)
        print(name, len(rows[name]), "snapshots verified", flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data = dict(
            traces={k: manifest[k] for k in names}, rows_ns=rows, summary=summary
        )
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(data, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
