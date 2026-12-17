"""Read-only provenance for motion arguments. No model program is evaluated here.

After each Python cell completes, identify simple uses of actual public measure
results. Only selected scalar inputs to a dispatched motion go into the optional
log. Nothing in this module selects an action, touches the simulator or feeds
the Python kernel. Unknown syntax loses coverage and never changes execution.
"""

from __future__ import annotations

import ast
import math
from collections import defaultdict
from time import monotonic_ns

MOTIONS = frozenset(("goto", "arc", "gripper", "home", "wait"))


def field(node, bindings):
    """Resolve a direct assigned measurement field or tuple element."""
    component = None
    if isinstance(node, ast.Subscript):
        key = node.slice
        if not (
            isinstance(key, ast.Constant)
            and type(key.value) is int
            and 0 <= key.value < 3
        ):
            return None
        component, node = key.value, node.value
    if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
        return None
    source = bindings.get(node.value.id)
    allowed = ("top", "grip_yaw") if component is None else ("center", "size")
    if source is not None and node.attr in allowed:
        return source, node.attr, component
    return None


def reads(node, bindings, depth=0):
    """Only traverse eagerly evaluated, plain expression forms."""
    if depth > 32:
        return
    if isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from reads(item, bindings, depth + 1)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        yield from reads(node.left, bindings, depth + 1)
        yield from reads(node.right, bindings, depth + 1)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        yield from reads(node.operand, bindings, depth + 1)
    elif ref := field(node, bindings):
        yield ref


def common_prefix(body, candidates, count):
    """Disambiguate a truncated cell only if every reachable prefix agrees."""

    def paths(statements):
        result = {()}
        for stmt in statements:
            if isinstance(stmt, ast.If):
                if any(n in candidates for n in ast.walk(stmt.test)):
                    raise ValueError
                options = paths(stmt.body) | paths(stmt.orelse)
            elif isinstance(stmt, (ast.Assign, ast.Expr)):
                if any(
                    isinstance(
                        n, (ast.BoolOp, ast.IfExp, ast.Lambda, ast.comprehension)
                    )
                    for n in ast.walk(stmt)
                ):
                    raise ValueError
                here = tuple(n for n in ast.walk(stmt) if n in candidates)
                if len(here) > 1:
                    raise ValueError
                options = {here}
            else:
                raise TypeError
            if len(result) * len(options) > 64:
                raise ValueError
            result = {(a + b)[:count] for a in result for b in options}
        return result

    try:
        valid = {p for p in paths(body) if len(p) == count}
    except (ValueError, TypeError, RecursionError):
        return ()
    return valid.pop() if len(valid) == 1 else ()


def sites(code, calls, bindings):
    """Pair direct source sites with actual tool indices, never by their values."""
    try:
        tree = ast.parse(code) if len(code) <= 32768 else None
    except (SyntaxError, RecursionError, ValueError):
        tree = None
    if tree is None:
        bindings.clear()
        return {}

    # A single cell can contain both a dry run and a dispatched command.
    # Pair them using all calls of that method, including previews.
    nodes, starts = defaultdict(list), defaultdict(list)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "robot"
        ):
            nodes[node.func.attr].append(node)
    for index, name in calls:
        starts[name].append(index)
    matched = {}
    for name, indices in starts.items():
        candidates = nodes[name]
        if len(indices) == len(candidates):
            ordered = sorted(candidates, key=lambda n: (n.lineno, n.col_offset))
        elif len(indices) < len(candidates):
            ordered = common_prefix(tree.body, set(candidates), len(indices))
        else:
            continue
        if ordered:
            matched.update(zip(ordered, indices, strict=True))

    statements = [s for s in ast.walk(tree) if isinstance(s, ast.stmt)]
    simple = all(
        isinstance(stmt, (ast.Expr, ast.If))
        or (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        )
        for stmt in statements
    ) and not any(
        isinstance(n, (ast.NamedExpr, ast.Lambda, ast.comprehension))
        for n in ast.walk(tree)
    )
    if not simple:
        # No dataflow through loops, definitions or variable mutations.
        bindings.clear()
    result = {}
    for stmt in sorted(statements, key=lambda n: (n.lineno, n.col_offset)):
        # Source order is also execution order within the chosen branches.
        # Unexecuted assignments have no tool start and cannot add a binding.
        if isinstance(stmt, ast.If):
            continue
        for n in ast.walk(stmt):
            if n in matched and n.func.attr in MOTIONS:
                result[matched[n]] = (n, bindings.copy())
        if simple and isinstance(stmt, ast.Assign):
            name = stmt.targets[0].id
            value = stmt.value
            if (
                isinstance(value, ast.IfExp)
                and isinstance(value.test, ast.Constant)
                and type(value.test.value) is bool
            ):
                value = value.body if value.test.value else value.orelse
            if value in nodes["measure"] and not starts["measure"]:
                # An untaken branch with no measurement call cannot rebind it.
                continue
            bindings.pop(name, None)
            if value in matched and value.func.attr == "measure":
                bindings[name] = matched[value]
    return result


def references(plan, motions):
    for index, (call, bindings) in plan.items():
        if index not in motions:
            continue
        args = [*call.args, *(k.value for k in call.keywords)]
        seen = set()
        for node in args:
            for key in reads(node, bindings):
                if key not in seen:
                    seen.add(key)
                    yield (index, *key)


class ValueTrace:
    """Keep just public numeric fields in RAM until a name is reassigned."""

    def __init__(self):
        self.bindings = {}
        self.values = {}
        self.calls = []
        self.motions = set()
        self.elapsed = 0

    def start(self, index, name, motion):
        then = monotonic_ns()
        self.calls.append((index, name))
        if motion:
            self.motions.add(index)
        self.elapsed += monotonic_ns() - then

    def measure(self, index, thing):
        then = monotonic_ns()
        if getattr(thing, "found", False) and thing.center_xyz is not None:
            self.values[index] = {
                "center": thing.center_xyz,
                "size": thing.size,
                "top": thing.top,
                "grip_yaw": thing.grip_yaw,
            }
        self.elapsed += monotonic_ns() - then

    def finish(self, cell, code, reset):
        then = monotonic_ns()
        plan = sites(code, self.calls, self.bindings)
        found = []
        expected = 0
        for motion, source, key, component in references(plan, self.motions):
            expected += 1
            data = self.values.get(source)
            if data is None:
                continue
            value = data[key]
            if component is not None:
                if not isinstance(value, (tuple, list)) or component >= len(value):
                    continue
                value = value[component]
            if value is None or not math.isfinite(value):
                continue
            found.append(
                {
                    "motion": motion,
                    "source": source,
                    "field": key,
                    "component": component,
                    "value": float(value),
                }
            )
        if reset:
            self.bindings.clear()
        keep = set(self.bindings.values())
        self.values = {i: v for i, v in self.values.items() if i in keep}
        self.calls.clear()
        self.motions.clear()
        elapsed = self.elapsed + monotonic_ns() - then
        self.elapsed = 0
        return {
            "cell": cell,
            "capture_ns": elapsed,
            "reads": found,
            "unavailable": expected - len(found),
        }


def plans(cells, events, traces):
    """Reconstruct the source associations without loading the simulator."""
    starts = defaultdict(list)
    motions = defaultdict(dict)
    for event in events:
        if event["kind"] == "tool_start":
            starts[event["cell"]].append((event["index"], event["name"]))
        elif event["kind"] == "motion":
            motions[event["cell"]][event["index"]] = event
    bindings = {}
    if traces is not None and len(traces) != len(cells):
        raise ValueError("Missing or extra measurement trace")
    for offset, cell in enumerate(cells):
        index = cell["cell"]
        calls = motions[index]
        plan = sites(cell["code"], starts[index], bindings)
        values = {}
        if traces is not None:
            row = traces[offset]
            if (
                set(row) != {"cell", "capture_ns", "reads", "unavailable"}
                or row["cell"] != index
                or type(row["capture_ns"]) is not int
                or row["capture_ns"] < 0
                or type(row["unavailable"]) is not int
                or row["unavailable"] < 0
            ):
                raise ValueError("Invalid measurement trace")
            expected = set(references(plan, calls))
            for entry in row["reads"]:
                key = tuple(
                    entry[k] for k in ("motion", "source", "field", "component")
                )
                value = entry["value"]
                if (
                    set(entry) != {"motion", "source", "field", "component", "value"}
                    or key not in expected
                    or key in values
                    or type(value) is not float
                    or not math.isfinite(value)
                ):
                    raise ValueError("Unexpected measurement reading")
                values[key] = value
            if len(values) + row["unavailable"] != len(expected):
                raise ValueError("Missing measurement reading")
        if cell["restarted"]:
            bindings.clear()
        for i, event in calls.items():
            yield event, plan.get(i), values


def check_trace(root, config, events, cells):
    from .audit import rows

    path = root / "values.jsonl"
    if not config.get("trace_values"):
        if path.exists():
            raise ValueError("Unexpected measurement trace")
        return {}
    traces = rows(root, path.name) if cells or path.exists() else []
    for _ in plans(cells, events, traces):
        pass
    return {
        "measurement_reads": sum(len(row["reads"]) for row in traces),
        "measurement_unavailable": sum(row["unavailable"] for row in traces),
        "measurement_trace_ns": sum(row["capture_ns"] for row in traces),
    }
