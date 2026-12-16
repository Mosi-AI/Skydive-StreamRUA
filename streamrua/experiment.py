"""Rotate scheduling modes within each trial. Keep one fixed single-GPU reference."""

import contextlib
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

from .audit import CASES, evaluate, print_summary
from .devices import allocate, inventory
from .episode import episode, fingerprint
from .evidence import encode, save
from .pool import ROOT, Replicas
from .runtime import MODES


def new_run(label):
    base = Path(os.environ["STREAMRUA_RUNS"])
    base.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(prefix=f"{time.strftime('%Y%m%d-%H%M%S')}-{label}-", dir=base)
    )


def archive(folder):
    files = fingerprint()
    with tarfile.open(folder / "source.tar.gz", "x:gz") as tar:
        for f in files:
            tar.add(ROOT / f, arcname=f, recursive=False)
        tar.add(
            ROOT / "assets/zh-correction-01.wav", arcname="assets/zh-correction-01.wav"
        )
    return hashlib.sha256(encode(files).encode()).hexdigest()


def run_one(case, mode, **kwargs):
    d = new_run(case + "-" + mode)
    print("Recording", d, flush=True)
    archive(d)
    try:
        episode(d, case, mode, **kwargs)
        s = evaluate(d)
    except BaseException:
        (d / "error.log").write_text(traceback.format_exc())
        raise
    save(d / "summary.json", s)
    print_summary(s)
    return d, s


def order(trial):
    shift = (trial - 1) % len(MODES)
    return MODES[shift:] + MODES[:shift]


def schedule(trials):
    for trial in range(1, trials + 1):
        for mode in order(trial):
            for case in ("D10", "D08"):
                yield trial, mode, case


@contextlib.contextmanager
def pinned(cards):
    original = os.environ.get("STREAMRUA_GPUS")
    os.environ["STREAMRUA_GPUS"] = ",".join(c["uuid"] for c in cards)
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("STREAMRUA_GPUS", None)
        else:
            os.environ["STREAMRUA_GPUS"] = original


def revision():
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def check_resume(root, protocol, log):
    """Accept only an uninterrupted prefix of the exact same experiment.

    A failed trial is a completed slot. Never turn an incomplete ledger entry
    into a retry or replace any file from the prior execution.
    """
    digest = hashlib.sha256(encode(fingerprint()).encode()).hexdigest()
    trials = protocol["trials"]
    cards = protocol["cards"]
    if (
        type(trials) is not int
        or trials < 1
        or protocol["policy"] not in {"arm", "tools"}
        or protocol["sha256"] != digest
        or protocol["git_revision"] != revision()
        or protocol["kernel"] != platform.release()
        or protocol["system"] != platform.system()
        or protocol["cpu"] != platform.machine()
        or protocol["official"] != (trials == CASES["D10"]["trials_per_mode"])
        or protocol["order"] != [list(order(i + 1)) for i in range(trials)]
        or len(cards) != 4
        or len({c["uuid"] for c in cards}) != 4
        or protocol["reference"] != cards[2]
    ):
        raise ValueError("Source, hardware or scheduling protocol changed")
    log.seek(0)
    records = []
    for line in log:
        if not line.endswith("\n"):
            raise ValueError("Partial comparison ledger line")
        records.append(json.loads(line))
    plan = list(schedule(trials))
    if len(records) % 2 or len(records) > 2 * len(plan):
        raise ValueError(
            "Interrupted trial or invalid ledger size. Preserve this run for inspection."
        )
    completed = len(records) // 2
    for i, (trial, mode, case) in enumerate(plan):
        label = f"{trial:02}-{case}-{mode}"
        folder = root / label
        if i >= completed:
            if folder.exists() or folder.is_symlink():
                raise ValueError(f"Unexpected existing output for {label}")
            continue
        start, finish = records[2 * i : 2 * i + 2]
        if (
            start != dict(start=label, mode=mode, trial=trial, case=case)
            or set(finish) != {"finish", "success"}
            or finish["finish"] != label
            or type(finish["success"]) is not bool
            or folder.is_symlink()
            or not folder.is_dir()
        ):
            raise ValueError(f"Non-contiguous comparison ledger at {label}")
        path = folder / "summary.json"
        if path.exists():
            result = json.loads(path.read_text())
            if (
                result["case_pass"] != finish["success"]
                or result["case"] != case
                or result["mode"] != mode
            ):
                raise ValueError(f"Summary disagrees with ledger at {label}")
        elif finish["success"]:
            raise ValueError(f"Missing successful trial at {label}")
    if completed == len(plan):
        return completed
    current = inventory()
    for card in cards:
        uid = card["uuid"]
        if uid not in current or any(
            current[uid][k] != card[k] for k in ("index", "name", "driver")
        ):
            raise ValueError("The original GPUs or driver changed")
        for name in ("STREAMRUA_GPUS", "CUDA_VISIBLE_DEVICES"):
            if name in os.environ and not {card["index"], uid}.intersection(
                os.environ[name].split(",")
            ):
                raise ValueError(f"GPU outside current {name} selection")
    return completed


def resume_experiment(path, wait_s=36000):
    root = Path(path)
    if wait_s < 0:
        raise ValueError("Expected nonnegative wait")
    log_path = root / "trials.jsonl"
    if log_path.is_symlink() or not log_path.is_file():
        raise ValueError("Expected a local comparison ledger")
    with log_path.open("r+", buffering=1) as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = json.loads((root / "protocol.json").read_text())
        completed = check_resume(root, protocol, log)
        log.seek(0, os.SEEK_END)
        print("Comparison", root, "after", completed, "completed slots", flush=True)
        return run_schedule(root, protocol, log, wait_s, completed)


def experiment(trials=20, wait_s=36000, policy="arm"):
    if trials < 1 or wait_s < 0 or policy not in ("arm", "tools"):
        raise ValueError(
            "Expected positive trials, nonnegative wait and a known policy"
        )
    root = new_run("comparison")
    print("Comparison", root, flush=True)
    digest = archive(root)
    cards, samples = allocate(4)
    protocol = dict(
        trials=trials,
        policy=policy,
        git_revision=revision(),
        official=trials == CASES["D10"]["trials_per_mode"],
        order=[order(i + 1) for i in range(trials)],
        cards=cards,
        reference=cards[2],
        samples=samples,
        system=platform.system(),
        kernel=platform.release(),
        cpu=platform.machine(),
        sha256=digest,
    )
    save(root / "protocol.json", protocol)
    with (root / "trials.jsonl").open("x", buffering=1) as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_schedule(root, protocol, log, wait_s)


def run_schedule(root, protocol, log, wait_s, completed=0):
    trials, policy, cards, digest = (
        protocol[k] for k in ("trials", "policy", "cards", "sha256")
    )
    workers = None
    with contextlib.ExitStack() as cleanup:

        def close():
            nonlocal workers
            if workers is not None:
                codes = workers.close()
                workers = None
                print("Worker exits", codes, flush=True)
                if any(codes):
                    raise RuntimeError("Bad worker exit")

        cleanup.callback(close)
        for i, (trial, mode, case) in enumerate(schedule(trials)):
            if i < completed:
                continue
            if hashlib.sha256(encode(fingerprint()).encode()).hexdigest() != digest:
                raise RuntimeError("Source changed during benchmark")
            chosen = cards if mode == "stream-4" else [cards[2]]
            if workers is None or len(workers.workers) != len(chosen):
                close()
                with pinned(chosen):
                    deadline = time.monotonic() + wait_s
                    while True:
                        try:
                            workers = Replicas(len(chosen), policy)
                            break
                        except RuntimeError as exc:
                            if (
                                "unused RTX" not in str(exc)
                                or time.monotonic() > deadline
                            ):
                                raise
                            print(time.strftime("%T"), exc, flush=True)
                            time.sleep(10)
            label = f"{trial:02}-{case}-{mode}"
            folder = root / label
            folder.mkdir()
            print(time.strftime("%T"), label, flush=True)
            log.write(
                encode(dict(start=label, mode=mode, trial=trial, case=case)) + "\n"
            )
            ok = False
            try:
                episode(folder, case, mode, replicas=workers, trial=trial)
                summary = evaluate(folder)
                save(folder / "summary.json", summary)
                print_summary(summary)
                ok = summary["case_pass"]
            except Exception:
                (folder / "error.log").write_text(traceback.format_exc())
                traceback.print_exc()
                close()
            finally:
                log.write(encode(dict(finish=label, success=ok)) + "\n")
    return root
