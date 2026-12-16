"""One world per episode. Nothing in the motion clock waits for a model in streaming modes."""

import gc
import hashlib
import os
import shutil
import threading
import time
import traceback
from pathlib import Path

from .arm import ARM_PROTOCOL
from .display import DISPLAY_MS
from .evidence import Ledger, Recorder, now, save
from .physics import HZ, SEED, SETTLE, TASK, World
from .pool import Replicas
from .runtime import Gate, observe_state
from .scenarios import Receiver, Script, stimuli


def reset(world, recorder, log):
    log.event("reset", step=0)
    previous = None
    for i in range(SETTLE + 1):
        action = [0.0] * 6 + [-1.0] if i else None
        stamp = now()
        if i:
            world.step(action)
        packet = dict(
            version=0,
            requested=0,
            phase="settle" if i else "reset",
            target=None,
            action=action,
            begin_ns=stamp,
            end_ns=now(),
            pending=False,
        )
        previous = observe_state(world, packet, previous)
        frame = recorder.capture(world, previous)
    frame.image.result(timeout=20)
    return frame


def drive(gate, world, recorder, script, timeout):
    due = None
    deadline = now() + timeout * 10**9
    while True:
        with gate.cv:
            if gate.error:
                raise RuntimeError(gate.error)
            if now() > deadline:
                raise TimeoutError("Episode deadline")
            if gate.boundary:
                raise RuntimeError("Safety boundary reached during revision")
            if not gate.ready:
                return
            if gate.pending is None and (
                not gate.active
                or (gate.mode == "serial-1" and gate.active != gate.requested)
            ):
                gate.cv.wait(0.2)
                continue
            if due is not None and now() < due:
                gate.cv.wait(max(0, (due - now()) / 1e9))
                continue
            row = gate.tick(world, recorder)
            if row:
                begin = row["begin_ns"]
                due = max(due or begin, begin - 10_000_000) + 1_000_000_000 // HZ
                script.check()
        if due is not None and now() >= due:
            # During overruns CPython can immediately reacquire the RLock for
            # many ticks in a row. Yield the GIL outside the commit lock so an
            # already runnable input/receiver thread gets its turn. No timeout,
            # model wait, extra control action or change to the deadline.
            time.sleep(0)


def fingerprint():
    base = Path(__file__).resolve().parents[1]
    files = [
        *sorted((base / "streamrua").glob("*.py")),
        *sorted((base / "streamrua").glob("*.html")),
        *sorted((base / "requirements").glob("*")),
        base / "cases.json",
    ]
    return {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.is_file()
    }


def episode(
    folder,
    case,
    mode,
    *,
    replicas=None,
    port=None,
    timeout=90,
    voice_enabled=False,
    display_ms=DISPLAY_MS,
    trial=None,
    policy=None,
):
    ledger = Ledger(folder)
    events, fault, live = stimuli(case)
    policy = policy or getattr(replicas, "policy", "arm")
    if policy != getattr(replicas, "policy", policy):
        raise ValueError("Worker pool does not match the control policy")
    gate = Gate(ledger, mode, live, case == "cut", policy, interactive=case == "live")
    receiver = Receiver(gate, fault)
    own = replicas is None
    world = rec = voice = server = None
    status = "error"
    failed = None
    start = now()
    profile = getattr(replicas, "profile", None)
    checkpoint = profile.name if profile else "Fast-RUA-4B-SFT"
    gate.checkpoint = checkpoint
    meta = dict(
        format=1,
        case=case,
        mode=mode,
        trial=trial,
        scene=TASK,
        seed=SEED,
        hz=HZ,
        settle=SETTLE,
        speed="live" if live else "auto",
        camera="agentview",
        display_ms=display_ms if port is not None else None,
        width=640,
        height=480,
        offsamples=0,
        method=(
            f"{checkpoint} visual decision and generated Cartesian and gripper calls, "
            "truth-assisted measurements and OSC_POSE"
            if policy == "arm"
            else "Fast-RUA-4B-SFT tool selection, truth-assisted crops and OSC_POSE"
        ),
        policy=policy,
        arm_protocol=ARM_PROTOCOL if policy == "arm" else None,
        source=fingerprint(),
        stimuli=len(events),
        start_ns=start,
        date=time.strftime("%FT%T%z"),
    )
    if profile:
        meta.update(experimental_model=checkpoint, adapter_source=profile.source())
    try:
        import mujoco
        import robosuite

        meta.update(
            mujoco=mujoco.__version__,
            robosuite=robosuite.__version__,
            libero=(Path(os.environ["SIM_HOME"]) / "LIBERO/REVISION")
            .read_text()
            .strip(),
        )
        save(folder / "metadata.json", meta)
        if own:
            replicas = Replicas(4 if mode == "stream-4" else 1, policy)
        world = World(stream=True)
        shutil.copyfile(world.bddl, folder / "task.bddl")
        if voice_enabled or any("audio_fixture" in e for e in events):
            from .voice import Voice

            voice = Voice(gate)
        if port is not None:
            from .live import Server

            server = Server(gate, port, voice)
            ledger.recent = server.recent
        rec = Recorder(
            world, ledger, server.publish if server else None, display_ms=display_ms
        )
        frame = reset(world, rec, ledger)
        cold = not replicas.meta
        if cold:
            replicas.warm(frame)
        save(
            folder / "replicas.json",
            dict(
                cold=cold,
                weight_check_ms=replicas.check_ms,
                weights_sha256=replicas.sha256,
                samples=replicas.samples,
                cards=replicas.cards,
                workers=replicas.meta,
                start_ns=replicas.start_ns,
                ready_ns=replicas.ready_ns,
            ),
        )
        ledger.event("ready", cold=cold, boot_ms=(now() - start) / 1e6)
        script = Script(gate, events, voice)
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            gate.start(frame, replicas)
            if case == "live":
                from .live import terminal

                threading.Thread(target=terminal, args=(gate,), daemon=True).start()
                print(
                    "准备就绪 · Enter to start · /pause to hold · text to revise",
                    flush=True,
                )
            else:
                script.check()
            drive(gate, world, rec, script, timeout)
        finally:
            if enabled:
                gc.enable()
        status = "complete" if script.index == len(events) else "untriggered"
    except (Exception, KeyboardInterrupt) as e:
        failed = e
        traceback.print_exc()
        ledger.event("failure", text=traceback.format_exc(), step=gate.step)
    finally:
        with gate.cv:
            gate.ready = False

        def finish(name, fn):
            nonlocal failed
            try:
                return fn()
            except BaseException as e:
                traceback.print_exc()
                failed = failed or e
                ledger.event(
                    "cleanup_error", component=name, text=traceback.format_exc()
                )

        if gate.dispatcher:
            finish("inference", gate.dispatcher.close)
        finish("receiver", receiver.close)
        if voice:
            finish("voice", voice.close)
        if own and replicas:
            ledger.event("released", codes=finish("workers", replicas.close))
        if rec:
            finish("recorder", rec.close)
        if world:
            finish("world", world.close)
        gate.result = "failed" if failed else status
        if server:
            finish("http", server.close)
        if gate.error and failed is None:
            failed = RuntimeError(gate.error)
        ledger.event("closed", step=gate.step, status="error" if failed else status)
        ledger.close()
    if failed:
        raise failed
