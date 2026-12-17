"""A versioned conversation with one simulation and one persistent Python kernel."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from time import monotonic_ns as now
from time import sleep

from rua_harness.kernel.host import CallFailed, Kernel, Stop, brief

from . import dialogue, pose
from .arguments import ValueTrace
from .gripper_view import GripperView
from .recall import Readings
from .validation import HOME_ERROR, SPEED_ERROR, SPEED_TOOLS, speed_record, valid_speed
from .world import World


@dataclass
class Job:
    seq: int
    version: int
    step: int
    dispatch: int
    phase: str = "robot"
    ids: list = field(default_factory=list)
    prefix: str | None = None
    reply: dict | None = None
    ran: bool = False
    superseded: bool = False
    gripper: bool = False
    partial: str = ""
    outputs: list = field(default_factory=list)
    images: list = field(default_factory=list)
    error: bool = False
    refused: bool = False
    rejection_stop: bool = False
    review_data: str | None = None

    @property
    def ready(self):
        return self.prefix is not None or self.reply is not None


class Session:
    def __init__(self, args, root, model, sam_url, voice, log):
        if args.require_speed is not True or args.historical_speed_hint:
            raise ValueError("v0.4 requires explicit model-selected speeds")
        self.opts, self.root = args, root
        self.model, self.voice, self.log = model, voice, log
        self.world = World(
            root,
            log,
            args.seed,
            args.budget,
            sam_url,
            self.attach,
            args.prefetch,
            args.layout,
            cpu_sam=args.sam3_device == "cpu",
            parallel_cameras=args.parallel_cameras,
            background_wrist=args.background_wrist,
        )
        self.kernel = Kernel(
            root / "workspace",
            self.dispatch,
            proxy=self.world.proxy,
            log=self.log.event,
            cpu_s=15,
            idle_s=60,
            total_s=180,
        )
        self.conv = dialogue.conversation(
            args.historical_speed_hint,
            require_speed=args.require_speed,
            require_pose=args.require_pose,
            verify_separation=args.verify_separation,
        )
        self.tools = dialogue.tools()
        self.history, self.jobs = [], {}
        self.observations = []
        self.readings = Readings()
        self.trace = ValueTrace() if getattr(args, "trace_values", False) else None
        self.masks = None
        self.frame_masks = None
        self.version = self.cells = self.calls = self.submitted = 0
        self.current = self.running = self.console = None
        self.resume_pending = None
        self.gripper_view = None
        self.closing = False
        self.start_xyz = None
        self.clips = (
            ()
            if args.command == "live"
            else (
                ["milk-first", "juice-edit", "recall"]
                if args.reverse
                else ["juice", "milk", "recall"]
            )
        )

    def event(self, kind, **kwargs):
        self.log.event(
            {"kind": kind, "version": self.version, "step": self.world.step, **kwargs}
        )

    def play(self):
        self.voice.play(self.clips[self.version])
        self.submitted += 1
        self.event("speech_start", speech=self.submitted)

    def ask(self, phase="robot", *, review_data=None):
        if len(self.jobs) >= self.opts.turns:
            raise TimeoutError("Model-turn budget exhausted")
        dropped = self.conv.trim()
        if dropped:
            self.event("trim", pictures=dropped)
        if phase == "robot" and getattr(self.opts, "pose_signatures", False):
            dialogue.remind_pose(self.conv)
        wire = {
            "messages": self.conv.wire(),
            "tools": self.tools,
            "stream": self.opts.stream,
            "limit": self.opts.limit,
        }
        if phase == "interpret":
            wire = dialogue.interpret(self.history, self.opts.focus)
        elif phase == "review":
            if review_data is None:
                review_data = "\n".join(self.current.outputs)
            if self.opts.review_motion and (
                self.gripper_view is None or self.gripper_view.owner != self.version
            ):
                raise RuntimeError("Missing or superseded gripper observation")
            wire = dialogue.review(
                self.world,
                self.history,
                review_data,
                check_release=self.opts.check_release,
                review_tokens=self.opts.review_tokens,
                review_camera_only=self.opts.review_camera_only,
                gripper_view=self.gripper_view,
                verify_separation=self.opts.verify_separation,
            )
        wire["live"] = self.console is not None
        if getattr(self.opts, "session_prefix", False):
            wire["cache_owner"] = self.version
        if self.masks:
            self.masks.discard("next query")
            if phase == "robot":
                wire["anticipate_sam"] = True
        before = now()
        seq = self.model.submit(wire)
        self.current = self.jobs[seq] = Job(
            seq, self.version, self.world.step, before, phase, review_data=review_data
        )
        self.log.request(
            seq,
            dict(
                wire,
                seq=seq,
                version=self.version,
                step=self.world.step,
                dispatch=before,
                phase=phase,
            ),
        )
        self.event("dispatch", seq=seq, dispatch=before, phase=phase)

    def cancel(self, job, onset_ns=None):
        before = now()
        self.model.cancel(job.seq)
        sent = now()
        if self.masks:
            self.masks.discard("cancelled")
        self.event(
            "cancel",
            seq=job.seq,
            previous=job.version,
            onset_ns=onset_ns,
            requested_ns=before,
            sent_ns=sent,
        )

    def accept(self, text, final_ns, source="fixture"):
        if not text.strip():
            raise ValueError("ASR returned an empty final transcript")
        old = self.current
        self.resume_pending = None
        self.gripper_view = None
        self.version += 1
        self.history.append(text)
        if self.console:
            self.submitted = self.version
            with self.voice.lock:
                self.voice.session.version = self.version
        self.event(
            "request",
            received=now(),
            asr_final=final_ns if source != "web" else None,
            queued=final_ns,
            source=source,
            text=text,
        )
        print(f"v{self.version} at {self.world.step}: {text}", flush=True)
        if old is not None:
            if old.reply is None and not (old.superseded or old.rejection_stop):
                self.cancel(old)
            self.event("supersede", seq=old.seq, previous=old.version)
        world = self.world
        world.host.facts["instruction"] = world.facts["instruction"] = text
        if self.version == 1:
            dialogue.first(world, self.conv, require_pose=self.opts.require_pose)
        elif self.opts.interpret:
            self.ask("interpret")
            if self.opts.prefetch:
                # No further control step can follow the current tick under
                # this owner. Capture the same frame concurrently with ASR
                # interpretation and reuse it through the native view cache.
                world.host.pictures()
            return
        else:
            dialogue.update(
                world,
                self.conv,
                self.history,
                world.step,
                require_pose=self.opts.require_pose,
            )
        self.ask()

    def poll(self):
        while (packet := self.model.get()) is not None:
            seq = packet["seq"]
            job = self.jobs[seq]
            stale = job.version != self.version or job.superseded
            if job.reply is not None:
                raise RuntimeError("Model output after terminal event")
            if packet["kind"] == "token":
                if not job.ids:
                    self.event(
                        "first_token", seq=seq, emitted=packet["ns"], stale=stale
                    )
                job.ids.append(packet["token"])
            elif packet["kind"] == "partial":
                job.partial = packet["raw"]
                if (
                    self.masks
                    and not stale
                    and not self.closing
                    and not job.ran
                    and job.phase == "robot"
                    and job is self.current
                    and self.world.latest_images is not None
                ):
                    step, images = self.world.latest_images
                    if step == job.step == self.world.step:
                        self.masks.offer(
                            job.partial,
                            job.version,
                            job.seq,
                            step,
                            len(job.ids),
                            images,
                        )
            elif packet["kind"] == "prefix":
                if job.phase != "robot":
                    raise ValueError(
                        "Unexpected executable prefix outside a robot turn"
                    )
                if job.prefix is not None or packet["tokens"] != len(job.ids):
                    raise ValueError("Misordered prefix")
                job.prefix = packet["code"]
                self.event(
                    "prefix",
                    seq=seq,
                    emitted=packet["ns"],
                    code=job.prefix,
                    count=len(job.ids),
                    stale=stale,
                )
            elif packet["kind"] == "reply":
                received = now()
                job.reply = packet
                self.log.response(packet)
                if job.ids != packet["ids"]:
                    raise ValueError("Worker and session token histories disagree")
                if packet["cancelled"] and not (
                    stale or self.closing or job.rejection_stop
                ):
                    raise RuntimeError("Unexpected cancellation")
                self.event(
                    "reply",
                    seq=seq,
                    stale=stale,
                    cancelled=packet["cancelled"],
                    emitted=packet["report"]["done_ns"],
                    count=len(job.ids),
                    cancel_seen_ns=packet["report"].get("cancel_seen_ns"),
                    received_ns=received,
                )
            else:
                raise ValueError(f"Bad worker message {packet['kind']}")

    def pump(self):
        if now() > self.deadline:
            raise TimeoutError("Episode deadline reached")
        if self.console:
            self.console.pump()
            if self.console.stopped:
                return
        job = self.current
        if (
            self.opts.cancel_on_voice
            and self.voice.listening
            and job is not None
            and not job.superseded
            and self.submitted > self.version
        ):
            onset = self.voice.speech_onset_ns
            if onset:
                # Only observed, non-silent samples may suspend an active turn.
                # By default the in-flight call continues to ASR final.
                job.superseded = True
                self.event("voice_activity", seq=job.seq, onset_ns=onset)
                if job.reply is None and not job.rejection_stop:
                    self.cancel(job, onset)
        result = self.voice.poll()
        if result:
            self.accept(*result, source="microphone" if self.console else "fixture")
        elif (
            self.console and self.submitted > self.version and not self.voice.listening
        ):
            self.event("empty_audio", speech=self.submitted)
            self.submitted = self.version
            if job and job.superseded:
                self.current = None
                if self.opts.pause_on_voice:
                    self.resume_pending = job
        self.poll()
        if (
            self.resume_pending is not None
            and self.running is None
            and self.current is None
            and not self.voice.listening
        ):
            self.resume_after_empty()

    def resume_after_empty(self):
        """No new transcript. Ask again on the active history, never run a stale suffix."""
        previous = self.resume_pending
        self.resume_pending = None
        if previous.version != self.version:
            raise RuntimeError("Cannot resume a superseded instruction")
        self.event("resume_after_empty", seq=previous.seq, phase=previous.phase)
        if previous.phase == "robot" and (previous.ran or previous.outputs):
            current = self.world.sim.proprio()
            pictures = [
                self.conv.picture(
                    image, f"{camera} at step {self.world.step}", kind=camera
                )
                for camera, image in self.world.host.pictures().items()
            ]
            self.conv.user(
                "Audio input ended without a new instruction. The previous Python call "
                "may have run partially. Inspect the current scene and decide what to do. "
                f"Step {self.world.step}. Hand XYZ {current['tcp'][:3, 3].round(4).tolist()} m, "
                f"opening {current['width']:.4f} m.",
                pictures,
            )
        self.ask(previous.phase, review_data=previous.review_data)

    def tick(self, step, xyz):
        job = self.running
        distance = math.dist(self.start_xyz, xyz)
        if (
            self.version < len(self.clips)
            and self.submitted == self.version
            and not self.voice.listening
            and job.version == self.version
            and distance >= self.opts.trigger_mm / 1000
        ):
            self.play()
        return self.interrupted()

    def interrupted(self):
        job = self.running
        self.pump()
        if (
            self.opts.pause_on_voice
            and job is self.current
            and job.superseded
            and self.voice.listening
            and not (self.console and self.console.stopped)
        ):
            self.wait_for_transcript(job)
        if self.console and self.console.stopped:
            return True
        if job.version == self.version:
            return False
        self.event("yield", seq=job.seq, next_seq=self.current.seq, owner=job.version)
        return True

    def wait_for_transcript(self, job):
        """Freeze the simulator at the last authorized step, without synthesizing a hold."""
        ref = {"owner": job.version, "seq": job.seq, "index": self.calls}
        self.event("motion_pause", **ref)
        outcome = "error"
        try:
            while (
                self.voice.listening
                and job is self.current
                and self.version == job.version
                and not (self.console and self.console.stopped)
            ):
                sleep(0.004)
                self.pump()
            if self.console and self.console.stopped:
                outcome = "stopped"
            elif self.version != job.version:
                outcome = "replaced"
            else:
                # The active call is still authorized. Only this already-issued
                # call may finish. Dispatch rejects the cancelled cell's suffix.
                outcome = "empty"
        finally:
            self.event("motion_pause_end", **ref, outcome=outcome)

    def attach(self, kind, image, caption):
        self.running.images.append((kind, image, caption))

    def dispatch(self, name, args, kwargs):
        job = self.running
        self.pump()
        # Do not start another move across the boundary of an utterance.
        if name in {"goto", "arc", "home", "gripper", "wait"}:
            while (
                self.voice.listening
                and self.version == job.version
                and not (self.console and self.console.stopped)
            ):
                sleep(0.004)
                self.pump()
        if (
            job.version != self.version
            or job.superseded
            or (self.console and self.console.stopped)
        ):
            self.event("discard", seq=job.seq, owner=job.version, method=name)
            raise Stop("The user interrupted this cell")
        job.gripper |= name == "gripper"
        self.active = name
        self.calls += 1
        self.start_xyz = self.world.sim.tcp()[:3, 3].copy()
        ref = {
            "owner": job.version,
            "seq": job.seq,
            "cell": self.cells,
            "index": self.calls,
            "line": f"robot.{name}({brief(args, kwargs)})",
        }
        checked = name in SPEED_TOOLS or name == "home"
        detail = {"speed_request": speed_record(kwargs)} if checked else {}
        reason = None
        if name in SPEED_TOOLS and getattr(self.opts, "require_pose", False):
            info = pose.record(name, args, kwargs)
            detail["pose_request"] = info
            reason = pose.error(name, info)
        self.event("tool_start", **ref, name=name, **detail)
        field = "pose"
        if name == "home" or (checked and not valid_speed(kwargs.get("speed"))):
            field = "speed"
            reason = HOME_ERROR if name == "home" else SPEED_ERROR
        if reason:
            job.refused = True
            if self.trace is not None:
                self.trace.start(self.calls, name, False)
            self.event("validation_rejected", **ref, name=name, field=field)
            self.event("tool_end", index=self.calls, name=name, seq=job.seq)
            raise CallFailed("ValueError", reason)
        if name == "gripper" and getattr(self.opts, "review_motion", False):
            self.gripper_view = GripperView.capture(self.world, job.version)
        if name in {"goto", "arc", "home", "gripper", "wait"} and not kwargs.get(
            "dry_run"
        ):
            # Unrounded numeric inputs alongside the concise display line.
            self.event("motion", **ref, name=name, args=args, kwargs=kwargs)
            self.world.owner = ref
        if self.trace is not None:
            self.trace.start(self.calls, name, self.world.owner is not None)
        try:
            sampler = self.masks or getattr(self, "frame_masks", None)
            with (
                sampler.measure(job.version, job.seq, self.world.step, self.calls)
                if sampler and name == "measure"
                else nullcontext()
            ):
                value = self.world.dispatch(name, args, kwargs)
            if job.version != self.version or (self.console and self.console.stopped):
                raise Stop("The user interrupted this cell")
            if self.trace is not None and name == "measure":
                self.trace.measure(self.calls, value)
            if self.opts.observations_only:
                entry = self.readings.remember(
                    dict(ref, name=name, step=self.world.step), value
                )
                if entry:
                    self.event("reading", reading=entry)
            return value
        finally:
            self.world.owner = None
            self.event("tool_end", index=self.calls, name=name, seq=job.seq)

    def execute(self, job, code):
        if not code.strip():
            return
        if job is not self.current or job.version != self.version:
            raise RuntimeError("Attempt to execute stale Python")
        self.running = job
        self.cells += 1
        begin = now()
        before = self.world.step
        print(f"q{job.seq} cell {self.cells} at {before}:\n{code}", flush=True)
        result = self.kernel.run(code)
        self.log.cell(
            {
                "cell": self.cells,
                "seq": job.seq,
                "owner": job.version,
                "code": code,
                "begin": begin,
                "end": now(),
                "before": before,
                "after": self.world.step,
                "calls": result.calls,
                "stopped": result.stopped,
                "restarted": result.restarted,
                "error": result.error,
                "output": result.output,
            }
        )
        if self.trace is not None:
            self.log.submit(
                "values.jsonl",
                self.trace.finish(self.cells, code, result.restarted),
            )
        if (
            self.opts.memory
            and before == self.world.step
            and result.output
            and not (result.error or result.stopped or result.restarted)
        ):
            # Verbatim perception history. Never recover a plan or synthesize
            # a command from object identities or named simulator states.
            self.observations.append((job.seq, before, code, result.output))
        self.running = None
        if self.world.fault:
            raise RuntimeError("Simulation failed") from self.world.fault
        job.outputs.append(result.output)
        if result.error:
            job.outputs.append(result.error)
        job.error |= bool(result.error or result.stopped or result.restarted)
        print((result.error or result.output)[:400], flush=True)

    def stop_rejected_prefix(self, job):
        """A dead Python suffix cannot change the failed call. Retain it for review."""
        job.rejection_stop = True
        before = now()
        self.model.cancel(job.seq)
        sent = now()
        if self.masks:
            self.masks.discard("cancelled")
        self.event(
            "rejection_stop",
            seq=job.seq,
            cell=self.cells,
            index=self.calls,
            requested_ns=before,
            sent_ns=sent,
        )

    def advance(self):
        job = self.current
        if job.superseded:
            sleep(0.004)
            return False
        if job.prefix is not None and not job.ran:
            if job.phase != "robot":
                raise ValueError("Non-robot turn cannot execute Python")
            job.ran = True
            self.execute(job, job.prefix)
            if (
                getattr(self.opts, "return_on_rejection", False)
                and job.refused
                and job.error
                and job is self.current
                and job.version == self.version
                and job.reply is None
                and not job.superseded
                and not self.voice.listening
            ):
                self.stop_rejected_prefix(job)
            return False
        if job.reply is None:
            sleep(0.004)
            return False
        msg = job.reply["message"]
        if job.rejection_stop and job.reply["cancelled"]:
            # A cancelled envelope is not a tool call. Report only the bytes
            # already sent to Python and their actual result. The full raw
            # token stream, including the discarded suffix, stays on disk.
            if not (job.error and job.ran and job.refused and job.prefix):
                raise RuntimeError("Early stop without a rejected Python prefix")
            result = "\n".join(job.outputs).strip()[-16000:]
            self.conv.user(
                "Your streamed Python stopped at a rejected command. "
                "No further code from this reply ran. Executed source:\n"
                f"{job.prefix}\nKernel response:\n{result}\n"
                f"Step {self.world.step} of {self.opts.budget}. "
                "Choose your next tool call."
            )
            self.ask("robot")
            return False
        if job.phase == "review":
            choice = msg["content"].strip()
            self.event(
                "review",
                seq=job.seq,
                text=choice,
                raw=job.reply["raw"],
                token_count=len(job.reply["ids"]),
                complete=job.reply["complete"],
                cancelled=job.reply["cancelled"],
            )
            print(f"q{job.seq} review: {choice}", flush=True)
            clean = (
                job.reply["complete"]
                and not job.reply["cancelled"]
                and not msg.get("tool_calls")
                and "envelope_error" not in job.reply["report"]
            )
            if clean and choice == "FINISH":
                self.event("finish", seq=job.seq, detail=choice)
                return True
            continuation = (
                choice.startswith("CONTINUE")
                if self.opts.review_tokens is None
                else choice.split(maxsplit=1)[:1] == ["CONTINUE"]
            )
            if self.opts.check_release and clean and continuation:
                dialogue.feedback(self.world, self.conv, choice)
                self.event("review_feedback", seq=job.seq, text=choice)
            self.ask()
            return False
        if job.phase == "interpret":
            if (
                not job.reply["complete"]
                or not msg["content"].strip()
                or msg.get("tool_calls")
                or "envelope_error" in job.reply["report"]
            ):
                raise ValueError("Model did not provide a complete text instruction")
            resolution = msg["content"]
            self.event("resolution", seq=job.seq, text=resolution)
            print(f"q{job.seq} resolved: {resolution}", flush=True)
            self.world.host.facts["instruction"] = self.world.facts["instruction"] = (
                resolution
            )
            self.conv = dialogue.resume(
                self.world,
                self.history,
                resolution,
                self.observations,
                self.opts.focus,
                self.opts.historical_speed_hint,
                readings=self.readings.context(),
                require_speed=self.opts.require_speed,
                require_pose=self.opts.require_pose,
                verify_separation=self.opts.verify_separation,
            )
            self.ask()
            return False
        calls = msg.get("tool_calls", [])
        if not calls:
            self.conv.assistant(msg["content"], [])
            error = "\n".join(job.outputs).strip()[-16000:] if job.error else ""
            self.conv.user(
                (error + "\n" if error else "")
                + "Submit one complete python or finish tool call."
            )
        else:
            for i, call in enumerate(calls):
                fn = call["function"]
                if fn["name"] == "finish":
                    # A pre-generated finish cannot resolve a Python failure
                    # that the model has not seen yet.
                    if job.error:
                        break
                    self.event("finish", seq=job.seq, detail=fn["arguments"])
                    return True
                code = json.loads(fn["arguments"])["code"]
                if i == 0 and job.ran:
                    if code != job.prefix and not code.startswith(job.prefix + "\n"):
                        raise ValueError("Model rewrote a streamed Python prefix")
                    code = code[len(job.prefix) :]
                if not job.error:
                    self.execute(job, code)
                if (
                    job.version != self.version
                    or self.world.over
                    or job.superseded
                    or (self.console and self.console.stopped)
                ):
                    return False
            self.conv.assistant(msg["content"], calls)
            result = "\n".join(job.outputs).strip() or "(no output)"
            self.conv.tool(
                calls[0]["id"],
                (result[-16000:] if job.error else result[:16000])
                + f"\n— step {self.world.step} of {self.opts.budget}",
            )
            for call in calls[1:]:
                self.conv.tool(call["id"], "See combined tool output above.")
            reminder = (
                "Live control. No completion signal. When done and the hand is clear, end the session "
                "using the separate finish tool (status keep_partial). There is no Python function "
                "named finish. Otherwise continue with a concise python call."
            )
            photos = [
                self.conv.picture(image, caption, kind=kind)
                for kind, image, caption in job.images[-6:]
            ]
            if self.opts.inspect_result and job.gripper:
                dialogue.inspect_result(self.world, self.conv, photos)
                self.event("inspection", seq=job.seq)
            elif photos:
                self.conv.user(f"{reminder} Pictures from robot.look():", photos)
            else:
                self.conv.user(reminder)
        # A gripper change can be followed by a rejected move in the same
        # cell. Let the actor see the error before any independent stop vote.
        self.ask(
            "review" if self.opts.review and job.gripper and not job.error else "robot"
        )
        return False

    def run(self):
        try:
            self.world.start()
            if getattr(self.opts, "sam_frame_cache", False):
                from .sam_frame import FrameMasks

                scene = self.world.host.scene
                self.frame_masks = FrameMasks(
                    scene.sam, self.log.event, lambda: self.world.latest_images
                )
                scene.sam = self.frame_masks
            if self.opts.anticipate_sam:
                from rua_harness.vision.rgbd import CANDIDATE_MIN_SCORE, TEXT_MAX

                from .anticipation import Anticipation

                scene = self.world.host.scene
                self.masks = Anticipation(
                    scene.sam, self.log.event, score=CANDIDATE_MIN_SCORE, masks=TEXT_MAX
                )
                scene.sam = self.masks
            self.world.before_tick = self.interrupted
            self.world.after_tick = self.tick
            self.kernel.start()
            note = self.kernel.sandbox_note
            if "landlock ABI " not in note or "instructions (no network" not in note:
                raise RuntimeError(f"Isolated Fast-RUA worker required: {note}")
            self.deadline = now() + self.opts.timeout * 1_000_000_000
            self.event("ready")
            if self.opts.command == "live":
                from .console import Console

                self.console = Console(self)
            else:
                self.play()
            reason = "finish"
            while not self.world.over:
                self.pump()
                if self.console and self.console.stopped:
                    reason = "live stop"
                    break
                if self.current is None:
                    sleep(0.005)
                    continue
                if self.advance():
                    if not self.console:
                        break
                    self.current = None
            self.event("end", reason="step limit" if self.world.over else reason)
        finally:
            self.closing = True
            if self.console:
                self.console.close()
            self.kernel.close()
            if self.masks:
                self.masks.stop()
            self.world.close()
            for job in self.jobs.values():
                if job.reply is None:
                    self.model.cancel(job.seq)
                    self.event("cancel_on_close", seq=job.seq)
            until = now() + 20_000_000_000
            while (
                any(job.reply is None for job in self.jobs.values()) and now() < until
            ):
                self.poll()
                sleep(0.005)
