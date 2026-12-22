"""Presentation of paired overhead/side RGB-D frames and legacy wire labels."""

from io import BytesIO

from PIL import Image

from ..runtime.monitor import VERDICTS as COMMON_VERDICTS
from ..runtime.monitor import Window

VERDICTS = {**COMMON_VERDICTS, "result": ("PLACED", "NOT_PLACED")}


def _detail(image, center):
    x = max(0, min(image.width - 224, round(center[0]) - 112))
    y = max(0, min(image.height - 224, round(center[1]) - 112))
    return image.crop((x, y, x + 224, y + 224))


def panel(folder, focus):
    """Two rows in exposure order. Keep the overhead view and a side view per row."""
    image = Image.new("RGB", (512, 512))
    for row, (name, center) in enumerate(zip(("first", "last"), focus, strict=True)):
        with Image.open(folder / f"{name}.png") as src:
            w, h = src.width // 2, src.height
            left = src.crop((0, 0, w, h))
            right = src.crop((w, 0, w * 2, h))
            if center and min(w, h) >= 224:
                right = _detail(right, center)
            for col, view in enumerate((left, right)):
                image.paste(
                    view.resize((256, 256), Image.Resampling.LANCZOS), (256 * col, 256 * row)
                )
    data = BytesIO()
    image.save(data, format="JPEG", quality=93, subsampling=0)
    return data.getvalue()


def review_images(folder, focus, details=False, *, overview=False, split=False):
    if split:
        # Each camera gets its native field of view and full spatial resolution.
        # Cropping around the release would hide a misplaced or fallen item.
        packets = {}
        for name in ("first", "last"):
            with Image.open(folder / f"{name}.png") as src:
                w = src.width // 2
                if w < 1 or w * 2 != src.width:
                    raise ValueError("Expected two equal camera views")
                for i, view in enumerate(("overhead", "side")):
                    buffer = BytesIO()
                    src.crop((i * w, 0, (i + 1) * w, src.height)).save(buffer, format="PNG")
                    packets[f"{name}-{view}.png"] = buffer.getvalue()
        return packets
    if not details:
        return {"review.jpg": panel(folder, focus)}
    # Historical localized views are reconstructed only by the archive audit.
    packets = {}
    for name, center in zip(("first", "last"), focus, strict=True):
        with Image.open(folder / f"{name}.png") as src:
            side = src.crop((src.width // 2, 0, src.width, src.height))
            buffer = BytesIO()
            _detail(side, center).save(buffer, format="PNG")
            packets[f"{name}-detail.png"] = buffer.getvalue()
    if overview:
        packets["context.jpg"] = panel(folder, (None, None))
    return packets


class PairedWindow(Window):
    @property
    def verdicts(self):
        return VERDICTS[self.purpose]

    def packets(self, folder):
        return review_images(folder, self.focus, split=self.split)

    @property
    def expected_load(self):
        p = self.physical
        if (
            self.purpose == "semantic"
            and all(self.hand_pixels)
            and p.grasp
            and p.contact in ("carrying", "contact")
        ):
            return p.grasp.item
        return ""

    @property
    def focus(self):
        if self.expected_load:
            return self.hand_pixels
        if self.change:
            return tuple(v.focus(self.change[1]) for v in (self.first, self.last))
        return (None, None)

    @property
    def split(self):
        return self.purpose == "result"

    def prompt(self, *, local=False):
        p = self.physical
        if self.expected_load:
            description = "\n".join(
                (
                    "连续两次相机观测，每行一个时刻，左边俯视，右边是夹爪局部。核对机械爪实际拿着的物品。",
                    "查看物体外观、文字和图案。不要用预期身份代替观察结果。",
                    f"用户指令按时间排序 {self.intent}，当前目标 {self.target}。",
                    f"夹持推断 {p.contact}，实测开度从 {self.first.gap_mm:.1f} 到 {self.last.gap_mm:.1f} 毫米。",
                    f"实际已启动动作 {self.history}，实测结果 {self.outcomes}，当前状态 {self.key.phase}。未执行的后续计划 {self.upcoming}。",
                    f"实测末端 {p.tcp_mm} 毫米，当前夹持始于 v{p.grasp.action[0]}，当时的夹持对象是推断。意图更新时物理接触仍会持续。",
                )
            )
            if local:
                return description
            return description + (
                f"\n请独立判断夹爪是否持有预期的{self.expected_load}，动作是否符合当前阶段。"
                "两次均明显拿错或追求冲突目标答 CONFLICT，明显抓空或执行偏差答 DEVIATION。"
                "符合目标和过渡阶段答 CONSISTENT。看不清或证据矛盾答 UNKNOWN。"
            )
        if self.purpose == "semantic":
            return "\n".join(
                (
                    (
                        "Read-only execution check. Two consecutive observations, one per row. "
                        "Overhead at left, side at right."
                    ),
                    f"User goals in order: {self.intent}. Latest item: {self.target}.",
                    f"Actually started, oldest first: {self.history}. Outcomes {self.outcomes}.",
                    f"Current phase: {self.key.phase}. Last started command: {self.line}.",
                    f"Queued only, not executed: {self.upcoming}.",
                    (
                        "MOVE units: TCP x y z in mm, orientation, speed, jaw opening percent. "
                        "GUARD is a conditional motion."
                    ),
                    p.describe(self.target),
                    (
                        f"Measured gap {self.first.gap_mm:.1f} to {self.last.gap_mm:.1f} mm, "
                        f"TCP Z {self.first.tcp_z_mm:.1f} to {self.last.tcp_z_mm:.1f} mm."
                    ),
                    (
                        "Assess what is actually happening, including unexpected changes. "
                        "A changed request does not empty the hand. Judge compatibility from "
                        "actual execution, physical commitments and the latest intent. "
                        "The grasp identity is an inference. Check it against the images."
                    ),
                    (
                        "Reply CONFLICT for clear pursuit of an incompatible goal, DEVIATION for "
                        "a clear execution error, CONSISTENT if compatible, UNKNOWN if unclear. "
                        "Require visible support at both times. Incomplete progress alone is normal."
                    ),
                )
            )
        if self.purpose == "result":
            return (
                f"任务指令按时间顺序 {self.intent}。结合上下文核对最新意图要求的全部结果。"
                f"当前操作对象「{self.target}」，物品身份是推断。\n"
                "前后两个时刻的观测，每两张为一组，分别为同一时刻的俯视和侧视。\n"
                f"{p.describe(self.target)} 实际已启动 {self.history}。"
                "根据实际要求核对物体外观、空间关系及接触状态。"
                "两次都能看到要求已达成答 PLACED，两次都能明确看到未达成答 NOT_PLACED。"
                "看不清或不确定答 UNKNOWN。只输出一个标签。"
            )
        parts = [
            "Two exposures, top then bottom row. Left overhead, right side.",
            " / ".join(self.intent),
            (
                f"Current request {self.target}. Transition {self.key.transition}. "
                f"Last started: {self.line}. Now {self.key.phase}."
            ),
            f"TCP {p.tcp_mm} mm. Drive {p.drive:g}%. Contact {p.contact}.",
        ]
        if p.grasp:
            parts.append(f"Item hypothesis {p.grasp.item} from executed grasp {p.grasp.action}.")
        for view in (self.first, self.last):
            parts.append(
                f"Image {view.picture.step}, encoder {view.sampled_step}: "
                f"gap {view.gap_mm:.1f}, Z {view.tcp_z_mm:.1f} mm."
            )
        if self.purpose == "transition":
            parts.append(
                "The grasp originated under a different goal. Assess the continuity "
                "of physical contact using both observations. Check for visible "
                "loss during expected grip. Reply CONSISTENT, SLIP or UNKNOWN."
            )
        elif self.purpose == "grip":
            parts.append(
                "Check the actual load during transport. Reply SLIP only on visible "
                "unexpected loss of grip in both views, CONSISTENT if held, otherwise UNKNOWN."
            )
        else:
            old, new = (tuple(round(n, 1) for n in xy) for xy in self.change)
            if all(self.focus):
                parts.append("Both right panels zoom in on the new depth surface.")
            parts.append(
                f"Anonymous depth surface moved from XY {old} to {new} mm BEFORE both rows. "
                "Identify the object at the new position. Reply SHIFT if it is the requested "
                "item in both rows, ALIGNED if the requested item is still at the old "
                "position, UNKNOWN if unsure."
            )
        return "\n".join(parts)
