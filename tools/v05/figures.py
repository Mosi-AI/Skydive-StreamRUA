"""Rebuild the two README diagrams from the immutable playback and matched samples."""

from __future__ import annotations

import argparse
from functools import lru_cache
from html import escape

from streamrua.v05.audit import demand, load

from .paired import OUT, compute

INK = "#132c31"
MUTED = "#466166"
GREEN = "#007a60"
MINT = "#75e5bd"
VIOLET = "#b3b2ff"
AMBER = "#ffbd76"
BEFORE = "#aec2c4"
PAPER = "#f4f7f6"
LINE = "#d1dfdc"
WHITE = "#ffffff"

NAMES = {
    "juice": ("橙汁", "Orange juice"),
    "milk": ("牛奶", "Milk"),
    "redirect": ("持物改向", "Redirect"),
    "team": ("双臂分工", "Two arms"),
    "car": ("放回玩具车", "Return car"),
    "shampoo": ("放回洗发水", "Return bottle"),
}
ORDER = tuple(NAMES)


def box(x, y, w, h, color, r=0, stroke="none"):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
        f'rx="{r}" fill="{color}" stroke="{stroke}"/>'
    )


@lru_cache(maxsize=2)
def typeface(han):
    from fontTools.ttLib import TTFont

    name = "SkydiveHan.ttf" if han else "DM-Sans.ttf"
    font = TTFont(OUT.parents[1] / "fonts" / name)
    demand(font["head"].unitsPerEm == 1000, "Unexpected type metrics")
    return font.getBestCmap(), font.getGlyphSet()


def outline(x, y, words, size, fill, weight, align):
    """Portable CJK outlines from the two OFL typefaces bundled with the player."""
    from fontTools.pens.svgPathPen import SVGPathPen

    glyphs = []
    advance = 0
    for ch in words:
        code = ord(ch)
        cmap, glyphset = typeface(code in typeface(True)[0])
        glyph = glyphset[cmap[code]]
        drawing = SVGPathPen(glyphset)
        glyph.draw(drawing)
        if ch != " ":
            glyphs.append(
                f'<path transform="translate({advance})" d="{drawing.getCommands()}"/>'
            )
        advance += glyph.width
    scale = size / 1000
    offset = {"start": 0, "middle": 0.5, "end": 1}[align]
    left = x - advance * scale * offset
    stroke = 25 if weight >= 650 else 8
    return (
        f'<g transform="translate({left:.2f} {y}) scale({scale} -{scale})" '
        f'aria-label="{escape(words)}" fill="{fill}" stroke="{fill}" '
        f'stroke-width="{stroke}" stroke-linejoin="round">' + "".join(glyphs) + "</g>"
    )


def label(x, y, words, size, fill=INK, weight=500, align="start", mono=False):
    if any(ord(c) > 0x3000 for c in words):
        return outline(x, y, words, size, fill, weight, align)
    family = ' font-family="ui-monospace,Consolas,monospace"' if mono else ""
    return (
        f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}"{family}>{escape(words)}</text>'
    )


def path(d, color=MUTED, width=2, arrow=False):
    end = ' marker-end="url(#arrow)"' if arrow else ""
    return (
        f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" '
        f'stroke-linejoin="round" stroke-linecap="round"{end}/>'
    )


def surface(h, title, body):
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {h}" width="1280" height="{h}" role="img">',
            "<title>" + escape(title) + "</title>",
            '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path fill="'
            + GREEN
            + '" d="M0 0L6 3 0 6z"/></marker></defs>',
            '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif">',
            box(0, 0, 1280, h, PAPER, 22),
            *body,
            "</g></svg>\n",
        ]
    )


def architecture(en):
    def tr(zh, english):
        return english if en else zh

    title = tr(
        "在当前动作结束之前，规划下一段",
        "Plan the next motion before the current one ends",
    )
    art = [
        label(44, 60, title, 34, INK, 730),
        label(1235, 55, "STREAMRUA  /  0.5", 18, GREEN, 650, "end", True),
        box(44, 99, 287, 103, WHITE, 16, LINE),
        box(44, 225, 287, 103, WHITE, 16, LINE),
        label(68, 139, tr("实时语音", "Speech"), 25, INK, 700),
        label(
            68, 175, tr("40 ms 音频包 · 最终转写", "40 ms PCM · final ASR"), 20, MUTED
        ),
        label(68, 266, tr("视觉与关节反馈", "Robot sensors"), 25, INK, 700),
        label(
            68, 301, tr("RGB-D 缓存 · 实时编码器", "RGB-D · live encoders"), 20, MUTED
        ),
        path("M331 151 H393", GREEN, 3, True),
        path("M331 277 H393", GREEN, 3, True),
        box(395, 99, 319, 229, INK, 16),
        label(420, 142, tr("视觉语言模型", "Vision policy"), 26, WHITE, 720),
        label(
            420,
            178,
            tr("已听到的对话与当前观测", "Heard speech + latest view"),
            20,
            "#c8d9dc",
        ),
        path("M420 201 H688", "#486267"),
        label(420, 239, "APPEND  /  REPLACE", 21, MINT, 640, mono=True),
        label(420, 271, "KEEP    /  HOLD", 21, MINT, 640, mono=True),
        label(420, 306, tr("逐行输出完整动作", "Complete motion lines"), 18, WHITE),
        path("M714 213 H751", GREEN, 3),
        box(778, 99, 458, 100, WHITE, 16, LINE),
        box(778, 226, 458, 102, WHITE, 16, LINE),
        label(802, 138, tr("动作队列", "Action queue"), 25, INK, 700),
        label(
            802,
            173,
            tr(
                "逐条校验 · 计算还可执行多久", "Validate each line · estimate time left"
            ),
            20,
            MUTED,
        ),
        label(802, 265, tr("仿真控制循环", "Simulation control loop"), 25, INK, 700),
        label(
            802,
            300,
            tr(
                "姿态与夹爪控制 · 相容段平滑衔接",
                "Pose, grip and compatible velocity joins",
            ),
            20,
            MUTED,
        ),
        path("M751 213 V150 H776", GREEN, 3, True),
        path("M1006 199 V224", GREEN, 3, True),
        path("M1006 328 V376 H188 V330", GREEN, 3, True),
        box(288, 351, 635, 49, PAPER, 7),
        label(
            605,
            382,
            tr(
                "NEXT 在执行时再看一眼   /   OBSERVE 等动作结束再观察",
                "NEXT during motion   /   OBSERVE after execution",
            ),
            21,
            GREEN,
            640,
            "middle",
        ),
        box(22, 417, 1236, 268, INK, 19),
        label(
            52,
            465,
            tr("早餐实测 · 三条时间线", "Breakfast · measured activity"),
            26,
            WHITE,
            670,
        ),
        label(
            1220,
            464,
            "LIBERO   /   1×   /   20 – 44 s",
            19,
            "#d2e0e1",
            540,
            "end",
            True,
        ),
    ]
    x0 = 205
    x1 = 1210
    start, finish = 20, 44

    def x(t):
        return round(x0 + (x1 - x0) * (t - start) / (finish - start), 2)

    trace = load(OUT.parent / "breakfast/trace.json")
    for i in range(start, finish + 1, 4):
        u = x(i)
        art.extend(
            [
                path(f"M{u} 497V636", "#3c5559", 1),
                label(u, 661, str(i) + "s", 17, "#bdd0d1", 500, "middle", True),
            ]
        )
    for i, (name, color) in enumerate(
        (("voice", MINT), ("model", VIOLET), ("motion", AMBER))
    ):
        y = 515 + 51 * i
        art.extend(
            [
                label(52, y + 7, name.title(), 21, color, 650),
                path(f"M{x0} {y} H{x1}", "#40595c", 2),
            ]
        )
        for a, b in trace[name]:
            lo, hi = x(max(start, a)), x(min(finish, b))
            if hi > lo:
                art.append(
                    box(lo, y - 8, round(hi - lo, 2), 16, color, min(6, (hi - lo) / 2))
                )
    return surface(707, title, art)


def chart(data, en):
    def tr(zh, english):
        return english if en else zh

    title = tr(
        "推理期间，机械臂有多少时间在运动？",
        "How often was the arm moving during inference?",
    )
    results = {r["key"]: r for r in data["episodes"]}
    keys = [key for key in ORDER if key in results]
    height = 228 + len(keys) * 95
    art = [
        label(44, 57, title, 33, INK, 730),
        box(47, 89, 30, 13, BEFORE, 5),
        label(89, 104, "main  ·  7d99668", 21, MUTED, 590),
        box(313, 89, 30, 13, GREEN, 5),
        label(355, 104, "v0.5", 21, GREEN, 680),
        label(888, 104, tr("改口接管时间", "Takeover after ASR"), 22, INK, 680),
        label(1226, 104, tr("秒", "seconds"), 18, MUTED, 500, "end"),
    ]
    for i in range(0, 101, 25):
        x = 280 + 5 * i
        art.extend(
            [
                path(f"M{x} 151 V{height - 69}", LINE, 1.6),
                label(x, 140, str(i) + "%", 16, MUTED, 500, "middle"),
            ]
        )
    for i, key in enumerate(keys):
        r = results[key]
        y = 152 + i * 95
        art.extend(
            [
                label(45, y + 36, NAMES[key][int(en)], 24, INK, 700),
                label(
                    45,
                    y + 66,
                    (
                        "LIBERO *"
                        if key in ("juice", "milk")
                        else "RoboTwin"
                        if key in ("redirect", "team")
                        else "RoboDojo"
                    ),
                    18,
                    MUTED,
                ),
                path(f"M43 {y + 87}H1233", LINE, 1),
            ]
        )
        for j, (side, color) in enumerate((("before", BEFORE), ("after", GREEN))):
            v = r[side]["overlap_pct"]
            w = round(5 * v, 2)
            art.extend(
                [
                    box(280, y + 16 + j * 32, w, 18, color, 6),
                    label(
                        291 + w,
                        y + 32 + j * 32,
                        f"{v:.1f}%",
                        20,
                        MUTED if not j else GREEN,
                        670,
                    ),
                ]
            )
            value = r[side]["takeover_ms"]
            stamp = f"{value / 1000:.2f}" if value is not None else "—"
            art.append(
                label(
                    959 + j * 229,
                    y + 52,
                    stamp,
                    27,
                    INK if j else MUTED,
                    660 if j else 500,
                    "middle",
                    True,
                )
            )
        art.append(path(f"M1030 {y + 43}h82m-8 -7l8 7l-8 7", MUTED, 2))
    art.append(
        label(
            43,
            height - 27,
            tr(
                "* LIBERO 更换了模型。各任务每版各一条记录，非官方评测。",
                "* LIBERO changed models. One recording per task and version. Custom tasks.",
            ),
            20,
            MUTED,
        )
    )
    return surface(height, title, art)


def diagrams():
    data = compute()
    for lang in ("zh", "en"):
        yield f"architecture.{lang}.svg", architecture(lang == "en")
        yield f"performance.{lang}.svg", chart(data, lang == "en")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, svg in diagrams():
        path_ = OUT / name
        if args.check:
            demand(path_.read_text(encoding="utf8") == svg, name)
        else:
            path_.write_text(svg, encoding="utf8")
