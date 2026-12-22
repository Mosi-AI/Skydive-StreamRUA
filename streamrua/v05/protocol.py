"""Bounded line-oriented actions and append-only episodic memory."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    version: int
    seq: int
    index: int
    line: str
    move: object


class Lines:
    def __init__(self, parse):
        self.stops = ("OBSERVE", "END")
        self.parse = parse
        self.tail = ""
        self.count = 0
        self.stop = None

    def feed(self, delta, *, final=False):
        if not isinstance(delta, str):
            raise TypeError("Not an action stream")
        self.tail += delta
        if len(self.tail) > 8192:
            raise ValueError("Overlong input")
        rows = self.tail.split("\n")
        self.tail = "" if final else rows.pop()
        for row in rows:
            line = row.strip(" \t\r")
            if not line:
                continue
            if (
                self.stop
                or len(line) > 384
                or not line.isascii()
                or not line.isprintable()
            ):
                raise ValueError(
                    "Invalid characters, overlong line or command after termination"
                )
            if line in self.stops:
                self.stop = line
                yield self.count, line, None
            else:
                if self.count >= 32:
                    raise ValueError("Program too long")
                move = self.parse(line)
                if move is None:
                    raise ValueError("An action needs all its numeric fields")
                self.count += 1
                yield self.count - 1, line, move
        if final and not self.stop:
            raise ValueError("Missing final " + " or ".join(self.stops))


class Program:
    """Parse complete directives only. Incomplete lines confer no permission."""

    def __init__(self, parse):
        self.mode = None
        self.lines = Lines(parse)
        self.lines.stops = ("NEXT", "OBSERVE", "END")
        self.header = ""

    def feed(self, text, *, final=False):
        if self.mode is None:
            self.header += text
            if len(self.header) > 8192:
                raise ValueError("Oversized policy stream")
            first, newline, text = self.header.lstrip().partition("\n")
            if not newline and not final:
                return
            self.mode = first.strip()
            if self.mode not in ("REPLACE", "APPEND", "KEEP", "HOLD", "OBSERVE"):
                raise ValueError(
                    "Expected REPLACE, APPEND, KEEP, HOLD or OBSERVE first"
                )
            yield -1, self.mode, None
        if self.mode in ("HOLD", "KEEP", "OBSERVE"):
            if text.strip():
                raise ValueError("Single-word directive has trailing content")
            return
        yield from self.lines.feed(text, final=final)
        if final and not self.lines.count and self.lines.stop != "OBSERVE":
            raise ValueError("An empty block cannot move the robot")


RULES = """You have sole control of the simulated robot. Follow the latest spoken instruction in context. Resolve references using prior speech, the first view and actual motions. Use only sensor evidence. Never presume a planned line ran. Choose the object, hands, contact points, rotations, paths, speed, timing, grasp pressure, observation times and recovery yourself.
Stream executable lines as soon as decided. Every motion is literal. One or more lines can be sent together. Finish each reply with a separate OBSERVE line to request fresh RGB-D and encoders after the moves, or END only when you decide the request is fulfilled. OBSERVE alone can request new measurements. No prose, tools, markup or comments. No positional correction, grasp assistance or automatic release exists. An interrupted motion leaves the last drive applied. The simulation keeps advancing as you think."""


class Memory:
    """A causally ordered context. Full history is retained by the event sink."""

    rules = RULES
    ending = "Reply in the numeric line language. Finish with OBSERVE or END."

    def __init__(self, *, retain=None):
        if retain is not None and (type(retain) is not int or retain < 1):
            raise ValueError("Invalid context size")
        self.retain = retain
        self.first_version = 1
        self.utterances = []
        self.begun = []
        self.status = "Initial drive. No prior motion."
        self.problem = ""

    def hear(self, version, text):
        if version != self.first_version + len(self.utterances):
            raise RuntimeError("Non-monotonic speech")
        self.utterances.append(text)
        if self.retain and len(self.utterances) > self.retain:
            self.first_version += 1
            self.utterances.pop(0)
        self.problem = ""

    def started(self, action):
        self.begun.append(action)
        if self.retain:
            del self.begun[: -self.retain]
        self.status = f"Started {action.line}"

    def prompt(self, *, instructions, picture, original, previous, warm=False):
        restore = previous is None
        parts = [self.rules, instructions] if restore else []
        if restore and original is not None:
            parts += [
                "First image and first sensor reading (history only):",
                original.sensors,
            ]
        if restore or warm:
            parts += ["Earlier speech and commands that began, oldest first:"]
            for i, utterance in enumerate(self.utterances, self.first_version):
                parts.append(f"User {i}: {utterance}")
                parts.extend(m.line for m in self.begun if m.version == i)
        else:
            recent = [m.line for m in self.begun if m.seq == previous.seq]
            if recent:
                parts.append("Started from preceding response:\n" + "\n".join(recent))
        parts.append(self.status)
        if self.problem:
            parts.append("Rejected, no replacement was made. Reassess: " + self.problem)
        reused = previous and previous.picture.rgb == picture.rgb
        if reused:
            parts.append("RGB identical to your previous view. Fresh readings below.")
        elif original is not None:
            parts.append("Second image is current.")
        else:
            parts.append("Image is current.")
        parts.extend([picture.sensors, picture.encoders])
        if warm:
            parts.append(
                "Observation prefill only. No speech decision yet. Read the scene; reply with the single word READY. Do not output motion."
            )
        else:
            parts.append(
                f"Current user {self.first_version + len(self.utterances) - 1} (verbatim ASR): {self.utterances[-1]}"
            )
            parts.append(self.ending)
        return "\n".join(parts)
