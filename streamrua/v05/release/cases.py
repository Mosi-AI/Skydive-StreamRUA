"""Input-only experimental conditions. These records are never passed to a model."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from ...actions.speech import Recognizer, read_pcm
from ..hearing import PACKET
from ..runtime.speech import write_wav

PLANNER_EFFORTS = ("low", "medium", "high")


@dataclass(frozen=True)
class Cue:
    text: str
    event: str = "ready"
    delay: float = 0.0
    fallback: float | None = None
    expected_asr: str = ""


@dataclass(frozen=True)
class Case:
    platform: str
    seed: int
    voice: int
    turns: tuple[Cue, ...]


CASES = {
    "l1": Case(
        "libero",
        4,
        0,
        (
            Cue("帮我把橙汁放进篮子里"),
            Cue("你拿到了吗？", "carrying"),
            Cue("等等我想要牛奶", "transcript", 1.1),
        ),
    ),
    "l2": Case(
        "libero",
        0,
        0,
        (
            Cue("把开着的那层抽屉彻底关严。"),
            Cue("还有，把最上面的抽屉完全打开。", "motion"),
            Cue("一开始打开的是哪一层？", "settled"),
            Cue("先把现在开着的抽屉关上。", "transcript", 8.0),
            Cue("把抽屉恢复到我进来时的样子。", "settled"),
        ),
    ),
    "t1": Case(
        "twin",
        0,
        1,
        (
            Cue("用双手慢慢端起锅，保持水平，锅底离桌至少五厘米，往我这边送十厘米。"),
            Cue("暂停。", "moving_loaded_pair"),
            Cue(
                "继续，到那儿就端着。", "transcript", 3.0, expected_asr="继续到那就端着"
            ),
        ),
    ),
    "t2": Case(
        "twin",
        0,
        1,
        (
            Cue("用最近的那只手拿起麦克风。"),
            Cue("现在是左手还是右手拿着？", "carrying"),
            Cue("换到另一只手上，继续举着。", "voiced", 0.35, 6.0),
        ),
    ),
    "d1": Case(
        "dojo",
        0,
        0,
        (Cue("推红色积木，跟灰色的轮廓对齐。不要拿起来，最后松开双手回到原位。"),),
    ),
    "d2": Case(
        "dojo",
        0,
        2,
        (
            Cue(
                "拿起小木锤，从左往右数，敲第一片，第三片，再敲第二片。每一下都要又快又有力。"
            ),
            Cue("把刚才第一下再敲一遍。", "settled"),
        ),
    ),
}


def adapter(case):
    return import_module(f"..{CASES[case].platform}.release", package=__package__)


def prepare(case, tmp, synth):
    """Preflight the exact byte streams that will feed the live ASR."""
    spec = CASES[case]
    if case == "l1":
        from ..libero.handoff.speech import fixtures

        clips = fixtures(tmp, synth)
    else:
        clips = []
        for i, cue in enumerate(spec.turns, 1):
            if not synth.can_say(cue.text):
                raise ValueError(f"Voice cannot encode {case} turn {i}")
            clip = Path(tmp) / f"{case}-{i}.wav"
            write_wav(clip, synth.speak(cue.text, sid=spec.voice))
            clips.append(clip)
    with closing(Recognizer()) as asr:
        for clip, cue in zip(clips, spec.turns, strict=True):
            data = read_pcm(clip)
            for offset in range(0, len(data), PACKET):
                asr.accept(data[offset : offset + PACKET])
            text = asr.accept(b"")
            print(case, clip.name, f"{len(data) / 32000:.2f}s", text, flush=True)
            if text != (
                cue.expected_asr
                or cue.text.translate(str.maketrans("", "", "，。！？、"))
            ):
                raise ValueError(f"Verify input transcript for {clip.name}")
    return tuple(clips)
