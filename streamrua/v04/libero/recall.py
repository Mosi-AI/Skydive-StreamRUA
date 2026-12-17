"""Optional carry-over of past camera and depth tool results across speech edits."""

from __future__ import annotations

from collections import deque


def arguments(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--memory",
        action="store_true",
        help="Experimental. Include prior nonmoving Python cells and their output on an edit.",
    )
    modes.add_argument(
        "--no-memory",
        dest="memory",
        action="store_false",
        help="Keep dialogue, Python state and current views without quoting old code (default).",
    )
    modes.add_argument(
        "--observations-only",
        action="store_true",
        help="Quote only prior perception tool results with source steps on an edit.",
    )
    parser.set_defaults(memory=False)


class Readings:
    """Store only the public return value from a successful sensor call."""

    def __init__(self):
        self.entries = deque(maxlen=4)

    def remember(self, source, value):
        if source["name"] not in {"find", "measure", "to_world", "to_pixel"}:
            return None
        # Do not parse strings from stdout. They may include old commands,
        # the old robot.task, or arbitrary text printed by the policy.
        data = str(value)
        if len(data) > 960:
            data = data[:960] + " [truncated]"
        entry = {key: source[key] for key in ("owner", "seq", "step", "index", "name")}
        entry["result"] = data
        self.entries.append(entry)
        return entry

    def context(self):
        if not self.entries:
            return ""
        return (
            "Historical sensor readings only. These are from earlier requests and may be stale. "
            "Use the current cameras to decide whether they are still relevant.\n"
            + "".join(
                "Request {owner}, step {step}, query {seq}, tool {index} ({name}): {result}\n".format(
                    **entry
                )
                for entry in self.entries
            )
            + "End of historical readings.\n"
        )
