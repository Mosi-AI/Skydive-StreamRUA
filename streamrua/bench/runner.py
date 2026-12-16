"""One physics owner. Remote and local inference never step the simulation."""

from __future__ import annotations

import os
import queue
import time
from dataclasses import dataclass
from pathlib import Path

from .protocol import Invalid, Program, prompt

now = time.monotonic_ns


@dataclass
class Job:
    seq: int
    version: int
    review: bool
    program: Program
    started: int
    folder: Path
    ended: bool = False


class Session:
    def __init__(self, env, model, writer, options):
        self.env, self.model, self.log, self.opts = env, model, writer, options
        self.staged = getattr(options, "staged", False)
        if self.staged and not options.review:
            raise Invalid("Staged actions need a second camera observation")
        self.history = []
        self.jobs = {}
        self.version = self.owner = 0
        self.plan = self.review = None
        self.index = -1
        self.done = False
        self.active = None
        self.before = {}
        self.incoming = queue.Queue(maxsize=20)
        self.live = None
        self.period = 1 / env.info["hz"]
        self.deadline = 0
        self.paused = False
        self.timing = {}
        self.initial, self.second = options.pair or env.info["labels"][:2]
        if self.initial == self.second or any(
            k not in env.instructions for k in [self.initial, self.second]
        ):
            raise ValueError("Select two distinct available labels")
        if options.case == "reverse":
            self.initial, self.second = self.second, self.initial
        if options.expect and options.expect not in env.info["labels"]:
            raise ValueError("Use a selectable label for independent scoring")
        self.wanted = []

    def event(self, name, **info):
        self.log.event(name, step=self.state["step"], **info)

    def request(self, text, expected=None, source="script", queued=None):
        if not text or len(text) > 400 or not text.isprintable():
            raise Invalid("Invalid instruction length or characters")
        received = now()
        self.timing = {"received": received}
        self.version += 1
        for job in self.jobs.values():
            if not job.ended:
                self.model.send("cancel", id=job.seq)
                self.event("cancel", seq=job.seq, version=job.version, new=self.version)
        self.history.append({"text": text, "started": []})
        self.wanted.append(expected)
        self.event(
            "request",
            version=self.version,
            owner=self.owner,
            text=text,
            source=source,
            received=received,
            expected=expected,
            previous_action=self.active,
            queued=queued,
        )
        print(f"step {self.state['step']}  v{self.version}  {text}", flush=True)
        self.review = None
        self.plan = self.dispatch(False)
        if self.live:
            self.live.update()

    def dispatch(self, review):
        seq = len(self.jobs) + 1
        folder = self.log.root / f"q{seq:02d}"

        job = Job(
            seq,
            self.version,
            review,
            Program(self.env.info, review, staged=self.staged),
            now(),
            folder,
        )
        self.jobs[seq] = job
        text = prompt(self.env, self.history, review, staged=self.staged)
        doc = {
            "seq": seq,
            "version": self.version,
            "step": self.state["step"],
            "review": review,
            "prompt": text,
        }
        path = self.log.prepare(self.env, doc)
        self.event(
            "dispatch",
            seq=seq,
            version=self.version,
            review=review,
            started=job.started,
        )
        self.model.submit(seq, text, path)
        return job

    def collect(self):
        for msg in self.model.poll():
            job = self.jobs[msg["id"]]
            name = msg["event"]
            stale = job.version != self.version
            self.event("worker", version=job.version, stale=stale, **msg)
            if job.ended:
                raise Invalid("Reply after inference ended")
            if name in ("finish", "fault"):
                job.ended = True
            if stale:
                if job.ended:
                    self.event("discard", seq=job.seq, version=job.version)
                continue
            if name == "fault" or msg.get("cancelled"):
                raise Invalid(msg.get("error", "Current generation was cancelled"))
            if name == "begin":
                continue
            if not job.review and name == "delta":
                self.timing.setdefault("first_delta", msg["received"])
            for line in job.program.feed(msg.get("text", ""), final=job.ended):
                if not job.review:
                    self.timing.setdefault("first_line", msg["received"])
                self.event(
                    "line",
                    version=job.version,
                    seq=job.seq,
                    line=line,
                    emitted=msg["at"],
                    received=msg["received"],
                )
            if self.live and (not job.review or self.staged):
                self.live.update()
            if job.ended and job.review:
                agree = job.program.label == self.plan.program.label
                self.event("check", version=self.version, seq=job.seq, agree=agree)
                if not agree:
                    raise Invalid("Fresh observation disagrees with the planned target")
        for job in (self.plan, self.review):
            if job and not job.ended and now() - job.started > self.opts.timeout * 1e9:
                raise TimeoutError("Model deadline exceeded")

    def instruction(self, index):
        if self.staged and index > 0:
            return self.review, self.review.program.lines[index - 1]
        return self.plan, self.plan.program.lines[index]

    def start(self, index):
        source, line = self.instruction(index)
        self.env.start(line)
        self.index = index
        self.active = line
        self.done = False
        self.history[-1]["started"].append(line)
        if index == 0:
            self.owner = self.version
            self.commit_step = self.state["step"]
            self.before = dict(self.state["distances"])
            self.event(
                "commit",
                version=self.version,
                seq=self.plan.seq,
                first=line,
                stream_open=not self.plan.ended,
            )
            print(
                f"step {self.commit_step + 1}  v{self.owner} takes control  {line}",
                flush=True,
            )
        self.event("start", version=self.owner, seq=source.seq, line=line, index=index)

    def input(self):
        if self.opts.case == "live":
            while not self.incoming.empty():
                text, source, queued, version = self.incoming.get_nowait()
                if text == "/stop":
                    self.event("stop", version=self.version)
                    raise InterruptedError("Stopped by operator")
                if version is not None and version != self.version:
                    self.event("rejected", reason="stale submission", text=text)
                elif self.index > 0:
                    self.event("rejected", reason="contact phase", text=text)
                    print(
                        "Contact already committed. Only /stop is available.",
                        flush=True,
                    )
                else:
                    self.request(text, None, source, queued)
            return
        if not self.owner:
            return
        if self.opts.case == "rapid" and self.version in (2, 3):
            if self.state["step"] - self.last_edit >= self.opts.gap:
                self.last_edit = self.state["step"]
                target = self.initial if self.version == 2 else self.second
                self.request(self.env.instructions[target], target)
            return
        if self.owner != self.version or self.opts.case == "straight":
            return
        if self.version == 1 or (self.opts.case == "recall" and self.version == 2):
            chosen = self.plan.program.label
            reduction = self.before[chosen] - self.state["distances"][chosen]
            if (
                reduction >= self.opts.trigger_mm / 1000
                and self.index == 0
                and not self.done
            ):
                self.last_edit = self.state["step"]
                if self.version == 1:
                    self.request(self.env.instructions[self.second], self.second)
                else:
                    self.request(
                        "Actually do the very first request again, for the original object.",
                        self.initial,
                    )
            elif self.done:
                raise Invalid("Approach ended before the measured edit trigger")

    def next_tick(self):
        # While a new request is pending only the already committed approach
        # can continue. No queued earlier action may start.
        if self.owner != self.version:
            if self.plan.program.lines:
                self.start(0)
        elif self.owner:
            if (
                self.opts.review
                and not self.review
                and self.index == 0
                and self.plan.ended
            ):
                self.review = self.dispatch(True)
            ready = not self.opts.review or (
                self.review and self.review.program.complete
            )
            if self.done and ready and self.plan.program.complete:
                if self.instruction(self.index + 1)[1] == "END":
                    return False
                self.start(self.index + 1)
        if not self.owner:
            time.sleep(0.002)
            return True
        hold = self.done
        if self.owner != self.version and self.index != 0:
            raise Invalid("Stale contact command")
        if hold and getattr(self.env, "reserve_motion", lambda: False)():
            if not self.paused:
                self.event(
                    "pause", reason="reserve native action budget", version=self.version
                )
                self.paused = True
            time.sleep(0.002)
            return True
        if self.paused:
            self.event("resume", version=self.version)
            self.paused = False
        if self.state["step"] >= self.opts.budget:
            raise Invalid("Tick budget exhausted")
        started = now()
        if self.owner == self.version:
            self.timing.setdefault("control", started)
        if hold:
            self.env.hold()
        else:
            self.done = bool(self.env.tick())
        ended = now()
        step = self.state["step"]
        self.state = self.log.capture(
            self.env,
            requested=self.version,
            owner=self.owner,
            line="HOLD" if hold else self.active,
            done=self.done,
            begin=started,
            end=ended,
        )
        if self.state["step"] != step + 1:
            raise Invalid("Simulation step discontinuity")
        if self.done and not hold:
            self.event("reached", version=self.owner, line=self.active)
        if self.live:
            self.live.update()
        if not self.opts.unpaced:
            self.deadline = max(
                self.deadline + self.period, started / 1e9 + self.period - 0.002
            )
            time.sleep(max(0, self.deadline - time.monotonic()))
        return True

    def run(self):
        self.state = self.log.capture(
            self.env,
            requested=0,
            owner=0,
            line=None,
            done=False,
            begin=now(),
            end=now(),
        )
        self.event("reset")
        if self.opts.port is not None:
            from contextlib import closing

            from .live import Live

            with closing(Live(self.opts.port, self)) as self.live:
                outcome = self.play()
                self.live.finish()
                return outcome
        if self.opts.case == "live":
            import threading

            print(
                "Type an instruction during approach. /stop ends this episode.",
                flush=True,
            )

            def read():
                # Read an independent descriptor. A blocked daemon must not
                # hold the interpreter's stdin lock during shutdown.
                with os.fdopen(os.dup(0), "r", encoding="utf-8") as source:
                    for line in source:
                        if line.strip():
                            self.incoming.put((line.strip(), "stdin", now(), None))

            threading.Thread(target=read, daemon=True).start()
        return self.play()

    def play(self):
        if self.live and not self.opts.first:
            deadline = time.monotonic() + self.opts.idle
            while not self.version:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Idle before first web instruction")
                self.input()
                self.live.update()
                time.sleep(0.025)
        else:
            self.request(
                self.opts.first or self.env.instructions[self.initial],
                None if self.opts.case == "live" else self.initial,
            )
        # The final completed tick may equal the budget. Consume END without
        # issuing an extra hold or treating the completed plan as a timeout.
        while True:
            self.input()
            self.collect()
            if not self.next_tick():
                break
        target = self.opts.expect or self.wanted[-1] or self.plan.program.label
        score = self.env.score(target)
        self.event("scored", score=score, expected=target, version=self.version)
        return score
