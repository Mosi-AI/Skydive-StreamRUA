"""The policy sees the current labelled picture and a bounded task history only."""

from __future__ import annotations

import json
import re


class Invalid(ValueError):
    pass


class Program:
    """Stream a validated prefix. Never fill in a missing action, label or END."""

    def __init__(self, info, review=False, *, staged=False):
        self.labels = info["labels"]
        commands = list(info["commands"])
        if not (
            2 <= len(self.labels) <= 26
            and len(set(self.labels)) == len(self.labels)
            and all(re.fullmatch("[A-Z]", k) for k in self.labels)
        ):
            raise Invalid("Expected distinct one-letter visual labels")
        if len(commands) < 2 or commands[0] != "APPROACH {id}":
            raise Invalid("Expected reversible approach followed by a task")
        if len(commands) > 24 or any(
            not re.fullmatch(r"[A-Z_]+ \{id\}", s) for s in commands
        ):
            raise Invalid("Bad task schema")
        if staged:
            self.spec = commands[1:] if review else commands[:1]
        else:
            self.spec = ["CHECK {id}"] if review else commands
        self.text = ""
        self.pending = ""
        self.lines = []
        self.label = None
        self.complete = False

    def feed(self, text, *, final=False):
        self.text += text
        if len(self.text) > 2048:
            raise Invalid("Model response too long")
        parts = (self.pending + text).split("\n")
        self.pending = "" if final else parts.pop()
        for part in parts:
            line = part.strip(" \t\r")
            if not line:
                continue
            n = len(self.lines)
            if n == len(self.spec) and line == "END":
                self.lines.append("END")
            elif n < len(self.spec) and line[-1] in self.labels:
                item = line[-1]
                if line != self.spec[n].format(id=item) or (
                    self.label and item != self.label
                ):
                    raise Invalid(f"Wrong action or changing ID: {line!r}")
                self.label = item
                self.lines.append(line)
            else:
                raise Invalid(f"Unknown or out-of-order action: {line!r}")
            yield line
        if final:
            if not self.lines or self.lines[-1] != "END":
                raise Invalid("Truncated model program")
            self.complete = True


def prompt(env, history, review=False, *, staged=False):
    program = Program(env.info, review, staged=staged)
    spec = "\n".join(t.format(id="X") for t in program.spec) + "\nEND"
    latest = history[-1]["text"]
    # Do not pass the evaluation ID, other candidate instructions or old proposals.
    context = [
        {"user": h["text"], "executed": h["started"][-3:]} for h in history[-4:-1]
    ]
    earlier = (
        ""
        if not context
        else (
            "Earlier requests (superseded, do NOT repeat): "
            + json.dumps(context, ensure_ascii=False)
            + "\n"
        )
    )
    rule = (
        "Independently check the requested object in this new image."
        if review
        else "Select the requested object and issue its actions."
    )
    if staged:
        rule = (
            "The arm has started approaching. Identify the requested object independently "
            "in this new image and issue only the remaining actions, starting with grasp."
            if review
            else "Only issue the approach action for now. A new camera observation "
            "will be available for the remaining actions."
        )
    return (
        env.prompt.strip()
        + "\n"
        + earlier
        + "Current request: "
        + json.dumps(latest, ensure_ascii=False)
        + "\n"
        + rule
        + " Use the image labels ("
        + ", ".join(program.labels)
        + "). "
        "Replace every X with the SAME one-letter label of the current target. "
        "Return exactly these lines, without explanation, quotes or markdown:\n" + spec
    )
