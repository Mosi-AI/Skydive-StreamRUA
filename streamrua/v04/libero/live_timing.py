"""Read-only timing display derived from the same events as offline verification."""

from __future__ import annotations


class LiveTiming:
    def __init__(self):
        self.version = 0
        self.origin = None
        self.emissions = {}
        self.values = {}

    def _first(self, name, stamp):
        if self.origin is not None and stamp is not None and stamp >= self.origin:
            self.values.setdefault(name, round((stamp - self.origin) / 1e6))

    def event(self, row):
        kind = row.get("kind")
        if kind == "request":
            self.version = row["version"]
            self.origin = row.get("asr_final")
            if self.origin is None:
                self.origin = row["queued"]
            self.emissions.clear()
            self.values.clear()
            return
        if row.get("version") != self.version or row.get("stale"):
            return
        if kind == "first_token":
            self._first("first_delta", row["emitted"])
        elif kind in ("prefix", "reply"):
            self.emissions.setdefault(row["seq"], row["emitted"])
        elif kind == "motion" and row["owner"] == self.version:
            # Keep the original worker emission timestamp for first_line.
            # The host invocation can follow later, even in the same cell.
            self._first("first_line", self.emissions.get(row["seq"]))
            self._first("first_motion", row.get("ns"))

    def step(self, row):
        if (
            row["owner"] == self.version
            and row["action"] is not None
            and not row.get("hold", False)
        ):
            self._first("control", row["begin"])


def live_output(version, current, jobs):
    """Keep the latest real reply visible after FINISH or before the next token."""
    if current and current.version == version and not current.superseded:
        if current.reply:
            return current.reply["raw"]
        if current.partial:
            return current.partial
    for job in reversed(jobs.values()):
        if job.version != version:
            break
        if job.reply and not job.superseded and not job.reply["cancelled"]:
            return job.reply["raw"]
    return ""
