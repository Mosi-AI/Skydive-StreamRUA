"""Reconstruct the two pinned non-thinking templates without a model install."""

from streamrua.model import prompt_for
from streamrua.program import prompt
from tools.check_pairs import require

ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def rendered_prompt(original, profile):
    """Wrap the exact same user content in the corresponding chat template."""
    if profile in ("4b", "9b"):
        return original
    suffix = "<think>\n\n</think>\n\n"
    require(profile == "35b" and original.endswith(suffix), "Unexpected chat template")
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        + original.removesuffix(suffix)
        + "<think></think>"
    )


def visual(query, profile="4b"):
    question, tools = prompt_for(query)
    prefix = "<|im_start|>user\n" + "".join(
        label + "<|vision_start|><|image_pad|><|vision_end|>"
        for label in ("场景全图", "候选1", "候选2")
    )
    return rendered_prompt(
        prefix + question + "<|im_end|>\n" + ASSISTANT, profile
    ), tools


def motion(query, selected, profile="4b"):
    turns = "".join(
        f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n"
        for turn in prompt(query, selected)
    )
    return rendered_prompt(turns + ASSISTANT, profile)
