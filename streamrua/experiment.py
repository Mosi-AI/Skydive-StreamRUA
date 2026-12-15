"""Rotate scheduling modes within each trial. Keep one fixed single-GPU reference."""

import contextlib
import hashlib
import os
import platform
import subprocess
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

from .audit import CASES, evaluate, print_summary
from .devices import allocate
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


def experiment(trials=20, wait_s=36000, policy="arm"):
    if trials < 1 or wait_s < 0 or policy not in ("arm", "tools"):
        raise ValueError(
            "Expected positive trials, nonnegative wait and a known policy"
        )
    root = new_run("comparison")
    print("Comparison", root, flush=True)
    digest = archive(root)
    cards, samples = allocate(4)
    save(
        root / "protocol.json",
        dict(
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
        ),
    )
    workers = None
    with (root / "trials.jsonl").open("x", buffering=1) as log:

        def close():
            nonlocal workers
            if workers is not None:
                codes = workers.close()
                workers = None
                print("Worker exits", codes, flush=True)
                if any(codes):
                    raise RuntimeError("Bad worker exit")

        try:
            for trial, mode, case in schedule(trials):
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
        finally:
            close()
    return root
