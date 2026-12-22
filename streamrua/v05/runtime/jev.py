"""Local text arbitration and a separate read-only visual reviewer. No motion channel."""

from __future__ import annotations

import http.client
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns as now

from .monitor import Owner
from .physical import Physical
from .semantic import ANOMALIES, MIN_SCORE

MODEL = "Sage-Decision-1.5-27B"
QUEUE_AGE_NS = 1_200_000_000
MAX_AGE_NS = 5_000_000_000
MIN_CONFIDENCE = 0.65
# The label is the joint Jev turn / plan-edit protocol. No word lists,
# language-specific segmentation or fixture identities enter the interpreter.
CHOICES = {
    "REPLACE": "首次下达任务、变更目标、改口纠正已有计划，需按新要求重新安排。",
    "KEEP": "希望继续或确认原来任务，计划保持有效。",
    "APPEND": "保留原有工作，接着追加动作或步骤。",
    "HOLD": "要求暂停、取消或停止操作。",
}
INTENTS = {
    **CHOICES,
    "QUESTION": "仅询问状态、闲聊或请求回答，无需改变任务或暂停。",
    "CLARIFY": "缺少必要信息、指代不清或目标歧义，需要用户澄清。",
}
SCOPE = {
    "CURRENT": "直接操作的仍是此前的物品，要求的动作或目的地可以变化。",
    "NEW": "明确首次指定或更换了被操作的外部物品，能从最新原话提取名称。",
    "ACTION": "用户要求机器人自身运动，不需要确定任何外部操作物品。",
    "NONE": "必须知道操作哪个物品才能执行，但结合上下文仍不能确定。",
}

# A request to plan is a different permission from inheriting a running plan.
# The model may understand a goal even when it cannot name a unique referent.
ROUTES = {
    "PLAN": "用户明确要求机器人执行或继续工作，允许结合历史、视觉和物理状态重新规划。",
    "SPEAK": "用户仅在询问或对话，无需新的运动计划。",
    "STOP": "用户要求中止、暂停或取消。",
    "UNCLEAR": "无法确定是否应执行，或者仍需要用户说明才能安全理解要求。",
}


def references(text):
    """Two independent character pointers keep the option count linear."""
    if not text.strip() or len(text) > 128:
        raise ValueError("Utterance outside the short speech protocol")
    return {f"P{i}": f"第{i + 1}个字「{char}」" for i, char in enumerate(text)} | {
        "CURRENT": "沿用此前操作的同一物品，未更换操作对象",
        "NONE": "仅机器人自身动作，或没有明确、唯一的操作物品",
    }


def resolve(text, prior_goal, reference):
    if tuple(reference) == ("CURRENT", "CURRENT"):
        return prior_goal
    if len(reference) != 2 or any(not k.startswith("P") for k in reference):
        return ""
    first, last = (int(k[1:]) for k in reference)
    if not 0 <= first <= last < len(text):
        return ""
    return text[first : last + 1].strip()


@dataclass(frozen=True)
class Context:
    turn: int
    key: Owner
    ns: int
    text: str
    prior_goal: str
    previous: str
    history: tuple[str, ...]
    hand: Physical
    outstanding: bool
    paused: bool
    queued: tuple[str, ...] = ()
    conversation: tuple[str, ...] = ()
    outcomes: tuple[str, ...] = ()

    def prompt(self):
        hand = asdict(self.hand)
        if "effectors" in hand:
            # Avoid duplicating a representative hand as if it were a third arm.
            # Keep the actual grasp origin, actuator state and release on each side.
            hand = {
                side: {k: v for k, v in part.items() if v is not None}
                for side, part in hand["effectors"].items()
            }
        facts = {
            "prior_speech": self.conversation,
            "phase": self.key.phase,
            "started": self.history,
            "observed_outcomes": self.outcomes,
            "queued": self.queued,
            "outstanding": self.outstanding,
            "paused": self.paused,
            "hand": hand,
        }
        return (
            f"机器人正在和用户对话。上一条有效要求：{self.previous or '暂无'}。"
            f"此前操作对象：{self.prior_goal or '暂无'}。\n"
            f"实际执行与当前状态（queued 尚未执行，物品身份为推断）：{json.dumps(facts, ensure_ascii=False)}\n"
            f"用户最新原话：{self.text}"
        )


@dataclass(frozen=True)
class Decision:
    context: Context
    sent: int
    received: int
    label: str
    scores: tuple[tuple[str, float], ...]
    reference: tuple[str, ...] = ()
    confidence: float = 0.0
    boundary_scores: tuple[tuple[tuple[str, float], ...], ...] = ()
    scope: str = ""
    scope_scores: tuple[tuple[str, float], ...] = ()
    error: str = ""
    route: str = ""
    route_scores: tuple[tuple[str, float], ...] = ()

    @property
    def plan_only(self):
        """Send a fresh observation to the planner, without granting queue access."""
        scores = dict(self.scores)
        return bool(
            self.route == "PLAN"
            and dict(self.route_scores).get("PLAN", 0) >= 0.80
            and self.label in ("KEEP", "APPEND", "REPLACE")
            and sum(scores.get(k, 0) for k in ("KEEP", "APPEND", "REPLACE")) >= 0.85
            and (
                self.confidence < MIN_CONFIDENCE
                or scores.get(self.label, 0) < MIN_CONFIDENCE
                or (self.label == "KEEP" and self.target != self.context.prior_goal)
            )
        )

    @property
    def choice(self):
        return {"QUESTION": "KEEP", "CLARIFY": "HOLD"}.get(self.label, self.label)

    @property
    def intent(self):
        return {"QUESTION": "progress", "CLARIFY": "clarify", "HOLD": "pause"}.get(
            self.label, "task"
        )

    @property
    def target(self):
        if self.intent != "task":
            return self.context.prior_goal
        if self.confidence < MIN_CONFIDENCE:
            return ""
        return resolve(self.context.text, self.context.prior_goal, self.reference)

    def reject_reason(self, key, turn, stamp):
        if (
            self.context.turn != turn
            or self.context.key.episode != key.episode
            or self.context.key.version != key.version
        ):
            return "owner_changed"
        if not self.context.ns <= self.sent <= self.received <= stamp:
            return "out_of_order"
        if stamp - self.context.ns > MAX_AGE_NS:
            return "expired"
        if self.error:
            return "unavailable"
        if self.route and self.intent == "task" and self.route != "PLAN":
            return "disputed_intent"
        if self.route and self.label == "QUESTION" and self.route != "SPEAK":
            return "disputed_intent"
        if self.plan_only:
            return ""
        if dict(self.scores).get(self.label, 0) < MIN_CONFIDENCE:
            return "low_confidence"
        if self.intent == "task" and (
            (not self.target and self.scope != "ACTION")
            or self.confidence < MIN_CONFIDENCE
        ):
            return "unresolved_reference"
        # KEEP cannot transfer the old queue to a different target. Jev can
        # identify a paraphrase as CURRENT. Do not guess which field was wrong.
        if self.label == "KEEP" and self.target != self.context.prior_goal:
            return "inconsistent_keep"
        return ""


def _home():
    return Path(
        os.environ.get(
            "V05_JEV_HOME", Path(__file__).resolve().parents[4] / "sage-decision-27b"
        )
    ).resolve()


class _LocalSlot:
    """The loopback server serializes inference. Give live speech the next slot."""

    def __init__(self):
        self.available = threading.Condition()
        self.busy = False
        self.waiting = 0

    @contextmanager
    def claim(self, urgent):
        with self.available:
            self.waiting += int(urgent)
            try:
                if not self.available.wait_for(
                    lambda: not self.busy and (urgent or self.waiting == 0),
                    timeout=1.65 if urgent else 0.8,
                ):
                    raise TimeoutError("Local decision worker occupied")
                self.busy = True
            finally:
                self.waiting -= int(urgent)
        try:
            yield
        finally:
            with self.available:
                self.busy = False
                self.available.notify_all()


_slot = _LocalSlot()


def _ask(state, questions, *, images=()):
    with _slot.claim("intent" in questions):
        return _request(state, questions, images)


def _request(state, questions, images):
    """Only loopback, no redirects or proxy. Never log token, headers or raw errors."""
    token = (_home() / "api.key").read_text().strip()
    if not token:
        raise ValueError("Missing local token")
    body = json.dumps(
        {
            "state": state,
            "questions": questions,
            **({"images": list(images)} if images else {}),
        },
        ensure_ascii=False,
    ).encode()
    client = http.client.HTTPConnection(
        "127.0.0.1",
        int(os.getenv("V05_JEV_PORT", "18527")),
        timeout=3.0 if "intent" in questions else 1.65,
    )
    try:
        client.request(
            "POST",
            "/predict",
            body,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        response = client.getresponse()
        if response.status != 200:
            raise OSError(f"Local decision HTTP {response.status}")
        packet = json.loads(response.read(131072))
        return packet["answers"]
    finally:
        client.close()


def _question(instruction, options):
    return {"type": "choice", "instructions": instruction, "criteria": options}


def with_images(state, questions, images):
    """The local service accepts only paths below its private media root."""
    root = _home() / "images"
    with TemporaryDirectory(dir=root) as temp:
        refs = []
        for number, image in enumerate(images):
            data = image.read_bytes()
            ext = "png" if data.startswith(b"\x89PNG") else "jpg"
            path = Path(temp) / f"view-{number}.{ext}"
            path.write_bytes(data)
            refs.append(str(path.relative_to(root)))
        return _ask(state, questions, images=tuple(refs))


def predict(context, *, contextual=False):
    options = references(context.text)

    def boundary(position):
        return _question(
            "判断机器人直接操作的外部物品，区分物品本身、目的地与空间参照。"
            "沿用此前物品选 CURRENT。仅要求机器人自身运动或无法确定物品选 NONE。"
            f"只有首次指定或改换物品时，选择最新原话中完整物品名称的{position}字符。",
            options,
        )

    questions = {
        "intent": _question("结合上下文判断用户最新这句话的意图。", INTENTS),
        "scope": _question(
            "结合实际持物状态与对话，判断直接被操作的外部物品是否改变。"
            "区分被操作物、空间参照和机器人本体。",
            SCOPE,
        ),
        "first": boundary("起始"),
        "last": boundary("最后一个"),
    }
    if contextual:
        questions["route"] = _question(
            "只根据最新用户话语和确实发生的对话判断该话语是否请求一个操作。"
            "允许由规划模型结合视觉、初始场景和真实执行历史进一步辨认物品。"
            "请求规划不等于批准动作。",
            ROUTES,
        )
    return _ask(context.prompt(), questions)


def distribution(answer, options):
    choice, scores = answer["decision"], answer["probabilities"]
    if (
        not isinstance(scores, dict)
        or scores.keys() != options.keys()
        or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in scores.values())
        or not math.isclose(sum(scores.values()), 1, abs_tol=0.005)
        or choice not in options
        or scores[choice] != max(scores.values())
    ):
        raise ValueError("Invalid decision distribution")
    return choice, scores


def reference_confidence(text, prior, bounds, scope, scores):
    """Reusing a referent requires agreement. Only a named item has span boundaries."""
    reference = tuple(pos for pos, _ in bounds)
    if scope == "ACTION":
        if reference != ("NONE", "NONE"):
            return 0.0
        return min(scores[scope], *(probs[pos] for pos, probs in bounds))
    target = resolve(text, prior, reference)
    if not target or scope == "NONE" or (target != prior) != (scope == "NEW"):
        return 0.0
    if reference == ("CURRENT", "CURRENT"):
        return scores[scope]
    return min(scores[scope], *(probs[pos] for pos, probs in bounds))


def decide(context, provider=predict):
    sent = now()
    try:
        answer = provider(context)
        label, scores = distribution(answer["intent"], INTENTS)
        scope, scope_scores = distribution(answer["scope"], SCOPE)
        options = references(context.text)
        bounds = [distribution(answer[k], options) for k in ("first", "last")]
        route, votes = (
            distribution(answer["route"], ROUTES) if "route" in answer else ("", {})
        )
        return Decision(
            context,
            sent,
            now(),
            label,
            tuple(scores.items()),
            tuple(pos for pos, _ in bounds),
            reference_confidence(
                context.text, context.prior_goal, bounds, scope, scope_scores
            ),
            tuple(tuple(probs.items()) for _, probs in bounds),
            scope,
            tuple(scope_scores.items()),
            route=route,
            route_scores=tuple(votes.items()),
        )
    except Exception as error:  # noqa: BLE001 - a provider failure grants no authority
        return Decision(context, sent, now(), "", (), error=type(error).__name__)


VISUAL_CHOICES = {
    "CONSISTENT": "The observed action, transition or waiting is compatible with the task.",
    "CONFLICT": "Both observations clearly show pursuit of an incompatible goal or item.",
    "DEVIATION": "Both observations show an unintended physical outcome or execution error.",
    "UNKNOWN": "There is not enough visible evidence to judge.",
}


def visual_evidence(answers, held):
    """One observation per pair of images. Never count two questions as two votes."""
    if set(answers) != ({"identity", "execution"} if held else {"execution"}):
        raise ValueError("Incomplete observation")
    readings = [distribution(answer, VISUAL_CHOICES) for answer in answers.values()]

    # Item identity and execution are different questions. A correct item
    # cannot overrule a clear action fault, or vice versa. Either needs a
    # subsequent independent window before a challenge is possible.
    def rank(item):
        label, scores = item
        high = scores[label] >= MIN_SCORE
        return high and label in ANOMALIES, scores[label]

    return max(readings, key=rank)


class VisualReviewer:
    """The local service accepts images only as paths beneath its private media root."""

    model = MODEL
    scores = None

    def review(self, number, prompt, image, cancel, *, expected=""):
        self.scores = self.assessments = None
        if cancel.is_set():
            return "UNKNOWN"
        questions = {}
        if expected:
            questions["identity"] = _question(
                f"Is the item between the fingers {expected}? Check both observations.",
                {
                    "CONSISTENT": f"The held item is {expected}.",
                    "CONFLICT": "The fingers hold another item.",
                    "DEVIATION": "Nothing is held or a physical error is visible.",
                    "UNKNOWN": "Occluded or unclear.",
                },
            )
        questions["execution"] = _question(
            "对照两次真实观测与已执行记录，判断当前动作与最新用户意图是否相容。"
            "根据持物与接触历史判断是否仍需处理旧任务留下的物理状态。"
            "尚未执行的计划、单帧歧义、正常等待或任务尚未完成不能证明偏离。"
            "仅当两次观察都支持同一明确异常才判断冲突或执行错误。"
            "视野不清、证据不充分选 UNKNOWN。",
            VISUAL_CHOICES,
        )
        try:
            answers = with_images(prompt, questions, (image,))
            choice, self.scores = visual_evidence(answers, bool(expected))
            self.assessments = {
                k: {"decision": v["decision"], "probabilities": v["probabilities"]}
                for k, v in answers.items()
            }
        except (KeyError, TypeError, http.client.HTTPException, OverflowError) as exc:
            raise ValueError("Invalid local visual response") from exc
        return choice

    def close(self):
        pass


class Arbiter:
    """At most one request in flight and one replaceable snapshot."""

    def __init__(self, mode, provider=predict):
        if mode not in ("shadow", "active", "off"):
            raise ValueError("Unknown Jev mode")
        self.mode, self.provider = mode, provider
        self.pool = ThreadPoolExecutor(1, "jev")
        self.job = self.pending = None

    def offer(self, snapshot):
        if self.job is not None:
            self.pending = snapshot
        else:
            self.job = self.pool.submit(decide, snapshot, self.provider)

    def poll(self):
        if self.job is None or not self.job.done():
            return None
        job, self.job = self.job, None
        if self.pending:
            item, self.pending = self.pending, None
            self.offer(item)
        return job.result()

    def close(self):
        self.pending = None
        self.pool.shutdown(cancel_futures=True)
