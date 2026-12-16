"""Execute only complete, versioned action lines. The simulator has a single owner."""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
import traceback
from collections import deque
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from pathlib import Path

from ..bench.client import Client
from ..bench.recorder import Writer, hashes, new_dir, save, snapshot
from .audit import assess, export_text
from .base import Move, Program, create, make_program, prompt, scoring_key
from .rua import Call, ToolProgram, resolve
from .speech import SOURCES, Speech, spoken_instruction

now = time.monotonic_ns


@dataclass
class Generation:
    seq: int
    version: int
    view: int
    started: int
    program: Program | ToolProgram
    ended: bool = False


@dataclass
class Action:
    seq: int
    index: int
    line: str
    move: Move | Call


class Session:
    def __init__(self, env, model, writer, opts):
        self.env, self.model, self.log, self.opts = env, model, writer, opts
        self.history, self.jobs, self.timing = [], {}, {}
        self.pending = deque()
        self.incoming = queue.Queue(24)
        self.owner = self.version = self.view = 0
        self.current = self.active = self.live = None
        self.speech = self.spoken_target = None
        self.done = self.paused = self.locked = False
        self.period = 1 / env.info["hz"]
        self.last_edit = self.due = 0
        self.initial, self.second = opts.pair or env.instructions
        if {self.initial, self.second} != set(env.instructions):
            raise ValueError("Invalid instruction pair")
        if opts.case == "reverse":
            self.initial, self.second = self.second, self.initial
        if opts.expect and opts.expect not in env.instructions:
            raise ValueError("Unknown independent scoring target")

    def event(self, kind, **data):
        self.log.event(kind, step=self.env.step, **data)

    def request(self, text, expected=None, source="script", queued=None):
        if not text or len(text) > 400 or not text.isprintable():
            raise ValueError("Invalid instruction")
        self.timing = {"received": now()}
        self.version += 1
        self.view = 0
        self.last_edit = self.env.step
        instruction = (
            spoken_instruction(self.opts.scene, text) if source in SOURCES else text
        )
        self.history.append({"text": instruction, "started": []})
        self.event(
            "request",
            text=text,
            expected=expected,
            owner=self.owner,
            version=self.version,
            source=source,
            queued=queued,
            received=self.timing["received"],
        )
        self.expected = expected
        print(f"step {self.env.step}  v{self.version}  {text}", flush=True)
        if self.current and not self.current.ended:
            self.model.send("cancel", id=self.current.seq)
            self.event("cancel", seq=self.current.seq, new=self.version)
        # Only an already-started, high, open-hand motion can continue.
        for cmd in self.pending:
            self.event("discard", seq=cmd.seq, index=cmd.index, line=cmd.line)
        self.pending.clear()
        self.dispatch()

    def dispatch(self):
        self.view += 1
        if self.view > self.opts.max_views:
            raise ValueError("Observation budget exhausted")
        job = Generation(
            len(self.jobs) + 1,
            self.version,
            self.view,
            now(),
            make_program(self.env.info, self.view == 1),
        )
        self.jobs[job.seq] = self.current = job
        observation = self.env.observe()
        text = prompt(
            self.env.info,
            observation,
            self.history,
            self.view == 1,
            edit_seconds=self.opts.edit_seconds,
            rua_prompt=getattr(self.opts, "rua_prompt", None),
            voice=bool(self.speech),
        )
        doc = {
            "seq": job.seq,
            "version": self.version,
            "step": self.env.step,
            "view": self.view,
            "observation": observation,
            "prompt": text,
        }
        path = self.log.prepare(self.env, doc)
        self.event(
            "dispatch",
            seq=job.seq,
            version=self.version,
            view=self.view,
            started=job.started,
        )
        self.model.submit(job.seq, text, path)
        self.refresh()

    def collect(self):
        for msg in self.model.poll():
            job = self.jobs[msg["id"]]
            kind = msg["event"]
            stale = job.version != self.version
            self.event("worker", version=job.version, stale=stale, **msg)
            if job.ended:
                raise ValueError("Output after generation finished")
            if kind not in ("begin", "delta", "finish", "fault") or (
                kind != "delta" and msg.get("text")
            ):
                raise ValueError("Only text deltas may contain model output")
            job.ended = kind in ("fault", "finish")
            if stale:
                continue
            if job is not self.current or kind == "fault" or msg.get("cancelled"):
                raise ValueError(msg.get("error", "Unexpected model response"))
            if kind == "begin":
                continue
            if kind == "delta":
                self.timing.setdefault("first_delta", msg["received"])
            delta = msg["text"] if kind == "delta" else ""
            for line, move in job.program.feed(delta, final=job.ended):
                index = len(job.program.lines) - 1
                if job.view == 1:
                    if index == 0:
                        if (
                            move is None
                            or isinstance(move, Move)
                            and (move.grip < 60 or move.z < 80)
                        ):
                            raise ValueError(
                                "First motion must keep the hand open and above the table"
                            )
                    elif job.program.stop != "OBSERVE":
                        raise ValueError(
                            "First view must request OBSERVE after one open move"
                        )
                self.event(
                    "line",
                    version=self.version,
                    seq=job.seq,
                    index=index,
                    line=line,
                    move=asdict(move) if move else None,
                    received=msg["received"],
                )
                if move is not None:
                    self.timing.setdefault("first_line", msg["received"])
                    self.pending.append(Action(job.seq, index, line, move))
            self.refresh()
        if (
            self.current
            and not self.current.ended
            and now() - self.current.started > self.opts.timeout * 1e9
        ):
            raise TimeoutError("Numeric action request timed out")

    def distance(self):
        # Only robot proprioception and the model's own command set the edit time.
        move = self.active.move
        return math.dist([move.x, move.y], [v * 1000 for v in self.state["eef"][:2]])

    def scripted_input(self, label, text=None):
        if self.speech:
            self.spoken_target = label
            self.speech.play(label)
        else:
            self.request(text or self.env.instructions[label], label)

    def inputs(self):
        if self.speech:
            result = self.speech.poll()
            if result:
                text, queued = result
                source = "microphone" if self.opts.case == "live" else "voice_fixture"
                self.request(text, self.spoken_target, source, queued)
                self.spoken_target = None
                return
            if self.speech.listening and self.opts.case != "live":
                return
        if self.opts.case == "live":
            while not self.incoming.empty():
                text, source, queued, version = self.incoming.get_nowait()
                if text == "/stop":
                    raise InterruptedError("Operator stopped episode")
                if self.locked or version not in (None, self.version):
                    self.event("rejected", reason="stale or locked")
                else:
                    self.request(text, None, source, queued)
            return
        if self.opts.case == "rapid" and self.version in (2, 3):
            elapsed = now() - self.timing["received"]
            if self.env.step - self.last_edit >= self.opts.gap or (
                self.done and elapsed >= self.period * self.opts.gap * 1e9
            ):
                key = self.initial if self.version == 2 else self.second
                self.scripted_input(key)
            return
        if not self.owner or self.owner != self.version or self.opts.case == "straight":
            return
        if self.version == 1 or (self.version == 2 and self.opts.case == "recall"):
            if self.done:
                raise ValueError("First model motion ended before the mid-flight edit")
            if self.origin_distance - self.distance() >= self.opts.trigger_mm:
                if self.version == 1:
                    self.scripted_input(self.second)
                else:
                    self.scripted_input(
                        self.initial, "Actually do the first request again."
                    )

    def start(self):
        cmd = self.pending.popleft()
        if self.jobs[cmd.seq].version != self.version:
            raise ValueError("Stale action in queue")
        cmd.move = resolve(
            cmd.move,
            self.env.info,
            self.state,
            self.active.move if self.active else None,
        )
        if self.jobs[cmd.seq].view == 1 and (cmd.move.grip < 60 or cmd.move.z < 80):
            raise ValueError("First motion must keep the hand open and above the table")
        self.env.start(cmd.move)
        self.active = cmd
        self.done = False
        self.locked = self.jobs[cmd.seq].view != 1
        if self.owner != self.version:
            self.owner = self.version
            self.origin_distance = self.distance()
        self.history[-1]["started"].append(cmd.line)
        self.event(
            "start",
            version=self.owner,
            seq=cmd.seq,
            index=cmd.index,
            line=cmd.line,
            stream_open=not self.jobs[cmd.seq].ended,
            target=asdict(cmd.move),
        )
        print(f"step {self.env.step + 1}  v{self.owner}  {cmd.line}", flush=True)

    def tick(self):
        if self.env.step >= self.opts.budget:
            raise ValueError("Physical step budget exhausted")
        if self.paused:
            self.paused = False
            self.event("resume")
        begin = now()
        if self.version == self.owner:
            self.timing.setdefault("control", begin)
        self.done = bool(self.env.tick())
        end = now()
        cmd = self.active
        self.state = self.log.capture(
            self.env,
            requested=self.version,
            owner=self.owner,
            seq=cmd.seq,
            index=cmd.index,
            line=cmd.line,
            done=self.done,
            begin=begin,
            end=end,
        )
        if self.env.step != self.log.count - 1:
            raise ValueError("Unexpected simulation step")
        self.refresh()
        if not self.opts.unpaced:
            self.due = max(self.due + self.period, begin / 1e9 + self.period - 0.002)

    def live_state(self, status=None):
        output = "\n".join(
            job.program.text
            for job in self.jobs.values()
            if job.version == self.version
        )
        phase = (
            "ready"
            if not self.version
            else "locked"
            if self.locked
            else "thinking"
            if self.owner != self.version
            else "holding"
            if self.done
            else "moving"
        )
        return {
            "scene": self.opts.scene,
            "model": Path(self.opts.model).name,
            "task": self.env.info["task"],
            "native": self.env.info["native"],
            "choices": list(self.env.instructions.values()),
            "backend": self.env.info["backend"],
            "step": self.env.step,
            "version": self.version,
            "owner": self.owner,
            "locked": self.locked,
            "message": self.history[-1]["text"] if self.history else "",
            "action": self.active.line if self.active else "",
            "output": output,
            "lines": output.splitlines(),
            "timing": {
                k: round((v - self.timing["received"]) / 1e6)
                for k, v in self.timing.items()
                if k != "received"
            },
            "frame": getattr(self.log, "latest", [-1])[0],
            "paused": self.paused,
            "staged": False,
            "policy": "actions",
            "voice": self.speech is not None,
            "listening": bool(self.speech and self.speech.listening),
            "subtitle": self.speech.subtitle if self.speech else "",
            "status": status or phase,
        }

    def refresh(self):
        if self.live:
            self.live.update()

    def run(self):
        if getattr(self.opts, "voice", False):
            with closing(Speech(self)) as self.speech:
                return self._run()
        return self._run()

    def _run(self):
        self.state = self.log.capture(
            self.env,
            requested=0,
            owner=0,
            line=None,
            seq=None,
            index=None,
            done=False,
            begin=now(),
            end=now(),
        )
        self.event("reset")
        if self.opts.port is not None:
            from ..bench.live import Live

            with closing(Live(self.opts.port, self)) as self.live:
                result = self.play()
                self.live.finish()
                return result
        if self.opts.case == "live":

            def read():
                with os.fdopen(os.dup(0), "r", encoding="utf-8") as source:
                    for line in source:
                        if line.strip():
                            self.incoming.put((line.strip(), "stdin", now(), None))

            threading.Thread(target=read, daemon=True).start()
        return self.play()

    def play(self):
        cfg = self.opts
        if self.live and not cfg.first:
            end = time.monotonic() + cfg.idle
            while not self.version:
                if time.monotonic() > end:
                    raise TimeoutError("Waiting for an initial request")
                self.inputs()
                self.refresh()
                time.sleep(0.02)
        elif self.speech and cfg.case != "live":
            self.scripted_input(self.initial)
            while not self.version:
                self.inputs()
                time.sleep(0.003)
        else:
            self.request(
                cfg.first or self.env.instructions[self.initial],
                None if cfg.case == "live" else self.initial,
            )
        while True:
            self.inputs()
            self.collect()
            job = self.current
            if self.state.get("terminal"):
                # Native early termination may occur partway through a MOVE.
                # Inference can finish, but no further actuator tick is legal.
                if job.ended:
                    break
                time.sleep(0.005)
                continue
            if job.ended and not self.pending and self.owner == self.version:
                if job.program.stop == "OBSERVE" and (self.done or job.view == 1):
                    self.dispatch()
                elif self.done and job.program.stop == "END":
                    break
            if (
                self.pending
                and not (self.speech and self.speech.listening)
                and (self.done or self.owner != self.version)
                and self.due <= time.monotonic()
            ):
                self.start()
                self.tick()
            elif self.active and not self.done:
                if self.due <= time.monotonic():
                    self.tick()
                else:
                    time.sleep(min(0.005, max(0, self.due - time.monotonic())))
            else:
                if (
                    self.active
                    and not self.paused
                    and not self.pending
                    and self.due <= time.monotonic()
                ):
                    self.paused = True
                    self.event("pause")
                    self.refresh()
                time.sleep(0.003)
        target = cfg.expect or self.expected
        score = self.env.score(target) if target else {"passed": None, "target": None}
        self.event("scored", expected=target, score=score)
        return score


def reproduce(config):
    """Return a portable argv. Never include endpoints, credentials or output paths."""
    invocation = ["./run.sh", "bench", config.get("mode", "run"), config["scene"]]
    for k in (
        "policy",
        "model",
        "provider",
        "action_format",
        "rua_frame",
        "rua_prompt",
        "backend",
        "device",
        "case",
        "seed",
        "max_views",
        "trigger_mm",
        "edit_seconds",
        "gap",
        "timeout",
        "budget",
        "idle",
        "expect",
        "first",
    ):
        value = config.get(k)
        if value is not None and not (k == "device" and config["provider"] != "hf"):
            invocation.append(f"--{k.replace('_', '-')}={value}")
    if config.get("pair"):
        invocation.extend(["--pair", *config["pair"]])
    if config.get("port") is not None:
        invocation.extend(["--port", "0"])
    if config.get("unpaced"):
        invocation.append("--unpaced")
    if config.get("voice"):
        invocation.append("--voice")
    return {
        "argv": invocation,
        "interactive": config["case"] == "live",
        "requires_isaac_worker": config.get("backend") == "isaac",
    }


def run_episode(args):
    root = new_dir(args.out, args.scene + "-actions-" + args.provider + "-" + args.case)
    print("Episode", root, flush=True)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    save(root / "config.json", dict(**config, schema=4, assessment=2))
    save(root / "reproduce.json", reproduce(config))
    snapshot(root, args.scene, actions=True)
    result = {"passed": False}
    try:
        if args.swap_labels:
            raise ValueError(
                "The actions policy has no visual labels. Use a new seed or --case reverse."
            )
        if not args.review:
            raise ValueError("The actions policy requires fresh observations")
        with ExitStack() as stack:
            env = stack.enter_context(
                closing(
                    create(
                        args.scene,
                        args.backend,
                        args.seed,
                        root,
                        expected=scoring_key(config),
                        action_format=args.action_format,
                        rua_frame=args.rua_frame,
                    )
                )
            )
            save(
                root / "environment.json",
                {"info": env.info, "instructions": env.instructions},
            )
            model = stack.enter_context(
                closing(
                    Client(args.provider, args.model, args.device, root, args.timeout)
                )
            )
            save(root / "model.json", model.meta)
            writer = stack.enter_context(closing(Writer(root)))
            try:
                Session(env, model, writer, args).run()
            except BaseException as exc:
                writer.event("abort", reason=str(exc))
                raise
        export_text(root)
        result = assess(root)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - keep all simulator failures
        result["error"] = f"{type(exc).__name__}: {exc}"
        with (root / "failure.log").open("x") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
        if (root / "events.jsonl").exists():
            export_text(root)
    save(root / "summary.json", result)
    hashes(root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Episode", root)
    return (
        0
        if result["passed"] or (args.case == "live" and result.get("passed") is None)
        else 1
    )
