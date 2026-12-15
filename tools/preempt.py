"""CPU diagnostic for a revision while the first Cartesian call is incomplete.

This exercises the actual 4B decoder and process boundary. The parent injects
a newer version at a specified checkpoint. No action reaches a simulator.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "docs/data"


def serve_cpu(threads):
    from streamrua.actor_cache import system_tokens
    from streamrua.model import TOKENS, emit, serve
    from tools.attribution import cpu_model

    model, processor, info = cpu_model(threads)
    model.actor_tokens = system_tokens(processor.tokenizer)
    ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in TOKENS]
    if not all(len(choice) == 1 for choice in ids):
        raise ValueError("Expected one token per choice")
    emit(dict(kind="ready", **info))
    serve(model, processor, [choice[0] for choice in ids])


def attempt(worker, command, at):
    from streamrua.program import CHECK_INTERVAL
    from tools.reproduce import images, require

    query = {
        key: command[key]
        for key in (
            "instruction",
            "previous",
            "version",
            "held",
            "paused",
            "measurements",
            "seq",
        )
    }
    checks = []

    def latest():
        n = 1 + (len(checks) - 1) * CHECK_INTERVAL if checks else 0
        checks.append(n)
        return 3 if at == n else query["version"]

    decision, _ = worker.infer(
        query, images(command), latest=latest if at != "line" else None
    )
    if "arm_first" in decision:
        worker.ack(query["seq"], superseded=at == "line")
        lines = [decision["arm_first"]]
        while True:
            event = worker.read(("arm_call", "arm_end"))
            require(event["seq"] == query["seq"], "Unexpected sequence")
            if event["kind"] == "arm_end":
                code = event["program"]
                break
            lines.append(event["fields"])
        require(lines == code["lines"], "Incomplete program transfer")
    else:
        code = decision["program"]
    require(code["error"] is None and not code["fallback"], "Decoder error")
    require(
        decision["prompt"] == command["prompt"]
        and code["prompt"] == command["program"]["prompt"],
        "Changed prompt",
    )
    return dict(
        version=query["version"],
        check_at=at,
        checked=checks,
        selected=decision["selected"],
        rgb_sha256=decision["rgb_sha256"],
        tokens=code["ids"],
        text=code["text"],
        stop=code["stop_reason"],
        cancelled_by=code.get("prefix_cancelled_by"),
        lines=len(code["lines"]),
        generated_ns=[v - code["start_ns"] for v in code["t_ns"]],
        backend=code["backend"],
        cache=code["cache"],
    )


def verify(report):
    from streamrua.program import CHECK_INTERVAL
    from tools.check_pairs import require

    recording = json.loads((DATA / "decisions.json").read_text())
    episode = recording["episodes"]["D08"]
    pairs = [
        row
        for row in json.loads((DATA / "stock.json").read_text())["pairs"]
        if row["run"] == episode["run"]
    ]
    require(
        report["info"]["weights_sha256"] == recording["weights_sha256"]
        and report["info"]["device"] == "cpu",
        "Wrong CPU model",
    )
    rows = report["rows"]
    # D08 v2 uses only digits, space-minus, space, newline and G. Decode
    # its saved prefix here without installing the checkpoint tokenizer.
    chars = {
        38: "G",
        471: " -",
        220: " ",
        198: "\n",
        **{15 + i: str(i) for i in range(10)},
    }
    require(
        [row["check_at"] for row in rows] == ["line", 1, 5, 9, 13, None],
        "Unexpected schedule",
    )
    for r in rows:
        n = r["check_at"]
        version = 3 if n is None else 2
        cmd = episode["commands"][version - 1]
        expected = next(row["saved_ids"] for row in pairs if row["seq"] == cmd["seq"])
        early = type(n) is int
        ids = expected[:n] if early else expected
        checks = (
            []
            if n == "line"
            else [
                0,
                *range(
                    1,
                    (n + 1 if early else cmd["program"]["lines"][0]["token_end"]),
                    CHECK_INTERVAL,
                ),
            ]
        )
        require(
            r["version"] == version
            and r["selected"] == cmd["selected"]
            and r["rgb_sha256"] == cmd["rgb_sha256"]
            and r["tokens"] == ids
            and r["checked"] == checks
            and len(r["generated_ns"]) == len(ids)
            and all(a < b for a, b in zip([0, *r["generated_ns"]], r["generated_ns"]))
            and r["cancelled_by"] == (3 if early else None)
            and r["lines"] == (0 if early else len(cmd["program"]["lines"]))
            and r["text"]
            == ("".join(chars[i] for i in ids) if early else cmd["program"]["text"]),
            "Incorrect cancellation or generated tokens",
        )
        if early:
            require(
                r["stop"] == "superseded_prefix" and "\n" not in r["text"],
                "Expected an incomplete first line",
            )
        else:
            require(
                r["stop"] == ("superseded" if n == "line" else "callback"),
                "Wrong first call or final program",
            )
    return dict(prefixes=len(rows) - 2, final_tokens=len(rows[-1]["tokens"]))


def run(threads):
    from streamrua.pool import Worker

    # Separate Python interpreters for MuJoCo and the model, as in a live run.
    worker = Worker.__new__(Worker)
    worker.timeout = 360
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    worker.launch(
        [
            env["STREAMRUA_MODEL_PY"],
            "-Bu",
            str(Path(__file__).resolve()),
            "--worker",
            "--threads",
            str(threads),
        ],
        env,
    )
    try:
        info = worker.read("ready")
        print(info)
        commands = json.loads((DATA / "decisions.json").read_text())["episodes"]["D08"][
            "commands"
        ]
        rows = []
        for n in ("line", 1, 5, 9, 13, None):
            start = monotonic_ns()
            record = attempt(worker, commands[2 if n is None else 1], n)
            print(
                n,
                record["stop"],
                record["lines"],
                len(record["tokens"]),
                round((monotonic_ns() - start) / 1e9, 2),
            )
            rows.append(record)
    finally:
        status = worker.close()
    if status:
        raise RuntimeError("Model worker failed")
    return dict(info=info, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.worker:
        serve_cpu(args.threads)
    else:
        if args.output:
            if args.output.exists():
                parser.error("Use a fresh output file")
            report = run(args.threads)
            with args.output.open("x") as f:
                print(json.dumps(report, ensure_ascii=False, indent=2), file=f)
        else:
            report = json.loads(args.verify.read_text())
        print(verify(report))
