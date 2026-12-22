"""Read-only RGB-D review. The physics owner alone consumes a report."""

from __future__ import annotations

import base64
import hashlib
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from io import BytesIO
from time import monotonic_ns as now

from ...bench.recorder import save
from ..evidence import Payload, Picture, materialize
from ..model import CameraThread
from .config import EFFORT, LUNA, UNLIMITED
from .physical import Physical

MAX_AGE_NS = 6_000_000_000
VERDICTS = {
    "transition": ("CONSISTENT", "SLIP"),
    "grip": ("CONSISTENT", "SLIP"),
    "approach": ("SHIFT", "ALIGNED"),
    "result": ("SATISFIED", "UNSATISFIED"),
    "semantic": ("CONSISTENT", "CONFLICT", "DEVIATION"),
}


@dataclass(frozen=True)
class Owner:
    episode: str
    version: int
    epoch: int
    owner: int
    seq: int
    index: int
    phase: str
    transition: str


@dataclass(frozen=True)
class Exposure:
    picture: Picture
    sampled_step: int
    gap_mm: float
    tcp_z_mm: float
    surfaces: tuple
    pixels: tuple = ()
    hand: Physical | None = None
    contacts: str = ""

    @classmethod
    def read(cls, camera, env, *, hand=None, depth=False):
        # Anonymous tabletop patches are meaningful only in a calibrated frame.
        patches = getattr(camera.frame, "patches", ()) if depth else ()
        if hand is None or hand.step != env.step:
            hand = env.read_hand()
        return cls(
            camera.sense(env),
            env.step,
            float(hand.gap_mm),
            float(hand.tcp_mm[2]),
            tuple((p["x"], p["y"], p["dx"], p["dy"], p["high"]) for p in patches),
            tuple(p.get("uv") for p in patches),
            hand if isinstance(hand, Physical) else None,
            env.contact_readings() if hasattr(env, "contact_readings") else "",
        )

    def focus(self, xy):
        for surface, uv in zip(self.surfaces, self.pixels):
            if uv and math.dist(surface[:2], xy) <= 8:
                return tuple(uv)

    def gap_change(self, other):
        """Compare the same load on the same sensor, never adjacent channels."""
        if not self.hand or not other.hand or not hasattr(self.hand, "effectors"):
            return self.gap_mm - other.gap_mm
        current = other.hand.parts()
        return max(
            (
                old.gap_mm - current[k].gap_mm for k, old in self.hand.parts().items()
                if k in current and old.grasp and old.grasp == current[k].grasp
                and old.drive == current[k].drive
            ),
            default=0.0,
        )

    def describe(self):
        p = self.picture
        return {
            "step": p.step,
            "captured_ns": p.ns,
            "rgb": p.rgb,
            "sensors": p.sensors,
            "encoder_step": self.sampled_step,
            "encoders": p.encoders,
            "contact_readings": self.contacts,
        }


def review_prompt(window, *, local):
    """Pair only public sensor readings with their actual encoder and image ticks."""
    prompt = window.prompt(local=local)
    packets = [
        f"Image tick {v.picture.step}, encoder tick {v.sampled_step}: {v.contacts}"
        for v in (window.first, window.last)
        if getattr(v, "contacts", "")
    ]
    if not packets:
        return prompt
    return "\n".join((
        "Anonymous contact readings. Pressure alone cannot prove identity or support.",
        *packets,
        prompt,
    ))


@dataclass(frozen=True)
class Window:
    key: Owner
    intent: tuple[str, ...]
    line: str
    first: Exposure
    last: Exposure
    physical: Physical
    target: str
    change: tuple | None = None
    stage: str = ""
    recheck: bool = False
    history: tuple[str, ...] = ()
    upcoming: tuple[str, ...] = ()
    trigger: str = ""
    hand_pixels: tuple = (None, None)
    outcomes: tuple[str, ...] = ()

    @property
    def purpose(self):
        if self.stage in ("semantic", "result"):
            return self.stage
        if self.key.transition == "prior_load":
            return "transition"
        if self.stage:
            return self.stage
        return "approach" if self.change else "result"

    @property
    def expected_load(self):
        return ""

    @property
    def focus(self):
        return (None, None)

    @property
    def split(self):
        return False

    @property
    def verdicts(self):
        return VERDICTS[self.purpose]

    def packets(self, folder):
        """Keep the entire field of view, including odd-width and single images."""
        from PIL import Image

        with Image.open(folder / "first.png") as a, Image.open(folder / "last.png") as b:
            canvas = Image.new("RGB", (max(a.width, b.width), a.height + b.height))
            canvas.paste(a, (0, 0))
            canvas.paste(b, (0, a.height))
            buf = BytesIO()
            canvas.save(buf, format="PNG")
            return {"review.png": buf.getvalue()}

    def prompt(self, *, local=False):
        p = self.physical
        measurements = (
            f"Measured gap {self.first.gap_mm:g} to {self.last.gap_mm:g} mm, "
            f"TCP height {self.first.tcp_z_mm:g} to {self.last.tcp_z_mm:g} mm."
        )
        if hasattr(p, "effectors") and self.first.hand and self.last.hand:
            measurements = "\n".join(
                f"{key} measured gaps {a.gap_mm:g} to {b.gap_mm:g} mm, "
                f"TCP {a.tcp_mm} to {b.tcp_mm} mm, {a.contact} to {b.contact}."
                for key, a in self.first.hand.parts().items()
                if (b := self.last.hand.parts().get(key)) is not None
            )
        question = {
            "semantic": (
                "Compare actual execution with the latest intent and any continuing physical "
                "obligations. A goal edit cannot erase contact. Incomplete work is normal. "
                "CONFLICT means an incompatible objective, DEVIATION a clear execution fault, "
                "CONSISTENT compatible execution."
            ),
            "approach": "Assess whether the requested contact moved (SHIFT) or remains ALIGNED.",
            "transition": "Check for visible loss of an earlier grip during the transition.",
            "grip": "Check for visible unexpected loss of contact during transport.",
            "result": "Does the observed outcome satisfy the whole current request?",
        }[self.purpose]
        return "\n".join(
            (
                (
                    "Read-only review of two observations, earlier above later. "
                    "A model's plan is not evidence of execution."
                ),
                (
                    f"Instructions in order {self.intent}. Started {self.history}. "
                    f"Last started {self.line}. Phase {self.key.phase}. Only queued {self.upcoming}."
                ),
                f"Execution outcomes {self.outcomes}.",
                p.describe(self.target),
                measurements,
                f"Visible sensor changes {self.change}.",
                question,
                f"Reply with one of {self.verdicts} only with support at both times, otherwise UNKNOWN.",
            )
        )


@dataclass(frozen=True)
class Report:
    number: int
    window: Window
    sent: int
    received: int
    verdict: str
    error: str = ""
    scores: tuple[tuple[str, float], ...] = ()

    def reject_reason(self, key, previous_ns, stamp, *, previous_step=-1):
        w = self.window
        a, b = w.first.picture, w.last.picture
        if w.key != key:
            return "owner_changed"
        if not (
            previous_ns < a.ns < b.ns <= self.sent <= self.received <= stamp
            and previous_step < a.step < b.step
        ):
            return "duplicate_or_out_of_order"
        if stamp - a.ns > MAX_AGE_NS:
            return "expired"
        if self.error:
            return "unavailable"
        if self.verdict not in (*w.verdicts, "UNKNOWN"):
            return "wrong_verdict"
        return ""


class Luna(CameraThread):
    instructions = (
        "Read-only robot vision. Output exactly one requested label. "
        "No explanation, punctuation, markdown, action or tool use."
    )

    def __init__(self, *, fast=False, model=LUNA, effort=EFFORT):
        self.service_tier = "priority" if fast else None
        self.spare = None
        super().__init__(model=model, effort=effort, timeout=5, reuse=False)

    def prewarm(self):
        # Prepare an empty ephemeral thread on the reviewer worker, with no turn.
        try:
            self.spare = self._start()
        except (OSError, RuntimeError):
            self.spare = None  # Normal request startup still validates the tier.

    def _inputs(self, prompt, image):
        inputs = [{"type": "text", "text": prompt}]
        for packet in image if isinstance(image, tuple) else (image,):
            raw = packet.read_bytes()
            mime = "png" if raw.startswith(b"\x89PNG") else "jpeg"
            encoded = base64.b64encode(raw).decode("ascii")
            inputs.append(
                {"type": "image", "url": f"data:image/{mime};base64," + encoded, "detail": "low"}
            )
        return inputs

    def review(self, number, prompt, image, cancel):
        self.first_token_ns = None
        self.prepare_request(number, None)
        if self.spare:
            self._thread, self.spare = self.spare, None
        parts = []
        for delta in self.stream(prompt, image, cancel):
            if delta and self.first_token_ns is None:
                self.first_token_ns = now()
            parts.append(delta)
        return "".join(parts).strip()


class Monitor:
    """One worker and one replaceable pending window, regardless of request quota."""

    def __init__(self, root, reviewer, *, local=False, limits=UNLIMITED):
        self.limit = limits.allowance("reviews")
        self.reserve = limits.reserve_reviews
        self.local = local
        self.folder = root / ("semantic" if local else "reviews")
        self.folder.mkdir()
        self.reviewer = reviewer
        self.source = getattr(reviewer, "model", type(reviewer).__name__)
        self.pool = ThreadPoolExecutor(1, "jev-vision" if local else "luna")
        self.job = self.pending = None
        self.count = 0
        self.cancel = threading.Event()

    def _review(self, number, window):
        started = now()
        directory = self.folder / f"{number:02d}"
        directory.mkdir()
        prompt = review_prompt(window, local=self.local)
        first, last = window.first, window.last
        materialize(first.picture, directory / "first.png")
        materialize(last.picture, directory / "last.png")
        packets = window.packets(directory)
        for name, data in packets.items():
            (directory / name).write_bytes(data)
        payload = tuple(Payload(data, now() - started) for data in packets.values())
        sent = now()
        expired = sent - first.picture.ns > MAX_AGE_NS
        skipped = expired or self.cancel.is_set()
        raw = error = ""
        try:
            if expired:
                raise TimeoutError("Expired before dispatch")
            if skipped:
                raise RuntimeError("Superseded before dispatch")
            raw = self.reviewer.review(
                number,
                prompt,
                payload if window.split else payload[0],
                self.cancel,
                **(
                    {"expected": window.expected_load}
                    if self.local and window.expected_load
                    else {}
                ),
            )
            if self.cancel.is_set():
                raise RuntimeError("Superseded during review")
            allowed = window.verdicts
            if not isinstance(raw, str):
                raw = ""
                raise TypeError("Expected a textual review verdict")
            if raw not in (*allowed, "UNKNOWN"):
                raise ValueError("Unrecognized review response")
            scores = getattr(self.reviewer, "scores", None)
            if scores is None:
                scores = {}
            if (
                not isinstance(scores, dict)
                or scores
                and (
                    any(
                        label not in (*allowed, "UNKNOWN")
                        or type(value) not in (float, int)
                        or not 0 <= value <= 1
                        for label, value in scores.items()
                    )
                    or scores.get(raw) != max(scores.values())
                    or sum(scores.values()) > 1.005
                )
            ):
                raise ValueError("Invalid reviewer confidence")
        except Exception as exc:  # noqa: BLE001 - reviewer failures are abstentions
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            scores = {}
        received = now()
        result = Report(
            number,
            window,
            sent,
            received,
            "UNKNOWN" if error else raw,
            error,
            tuple(scores.items()),
        )
        save(
            directory / "review.json",
            {
                "window_id": number,
                "model": self.source,
                "effort": getattr(self.reviewer, "metadata", {}).get("effort"),
                "scores": scores,
                "assessments": getattr(self.reviewer, "assessments", None) if not error else None,
                "trigger": window.trigger,
                "history": window.history,
                "upcoming": window.upcoming,
                "expected_load": window.expected_load,
                "service_tier": getattr(self.reviewer, "service_tier", None),
                "focus": window.focus,
                "split": window.split,
                "recheck": window.recheck,
                "wire_sha256": hashlib.sha256(b"".join(packets.values())).hexdigest(),
                "wire_bytes": sum(map(len, packets.values())),
                "prepared_ns": sent - started,
                "first_token_ns": None
                if skipped
                else getattr(self.reviewer, "first_token_ns", None),
                "key": asdict(window.key),
                "purpose": window.purpose,
                "physical": asdict(window.physical),
                "first": first.describe(),
                "last": last.describe(),
                "prompt": prompt,
                "raw": raw,
                "sent_ns": sent,
                "received_ns": received,
                "error": error,
                "usage": None if skipped else getattr(self.reviewer, "turn", {}).get("usage"),
            },
        )
        return result

    def offer(self, window):
        limit = (
            self.limit if self.local or window.purpose == "result" else self.limit - self.reserve
        )
        if self.local and (window.purpose != "semantic" or self.job is not None):
            return False
        if self.count >= limit:
            return False
        if self.job is not None:
            self.pending = window
        else:
            self.count += 1
            # The preceding job must have returned and been polled. Never
            # clear a token still held by a superseded network operation.
            self.cancel = threading.Event()
            self.job = self.pool.submit(self._review, self.count, window)
        return True

    def poll(self):
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            result = job.result()
            if (
                not self.local
                and self.count < self.limit
                and result.window.purpose != "result"
                and hasattr(self.reviewer, "prewarm")
            ):
                self.pool.submit(self.reviewer.prewarm)
            return result

    def continue_if_current(self, key, previous_ns):
        if self.job is None and self.pending:
            w, self.pending = self.pending, None
            if w.key == key and w.first.picture.ns > previous_ns:
                self.offer(w)

    def close(self):
        self.cancel.set()
        self.pool.shutdown()
        if self.job is not None:
            self.job.result()
        if hasattr(self.reviewer, "close"):
            self.reviewer.close()
