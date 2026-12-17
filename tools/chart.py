"""Rebuild the GitHub charts directly from paired takeover times."""

import json
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / "docs"
GROUPS = ("serial", "stream")
PEACH, MINT = "#ffb785", "#8ff4ca"
INK, SOFT, LINE = "#f3f8f8", "#adbdc1", "#284044"
OUTLINES = Path(__file__).with_name("chart-han.json")


def export_outlines():
    # Optional build step only, needed if changing Chinese chart labels.
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont

    font = TTFont(DOCS / "fonts/SkydiveHan.ttf")
    glyphs = font.getGlyphSet()
    table = font.getBestCmap()
    paths = {}
    for label in (
        "开口到新动作接管",
        "串行",
        "流式",
        "十二组配对布局的中位数",
        "逐组接管时间",
    ):
        pen = SVGPathPen(glyphs)
        offset = 0
        for char in label:
            glyph = glyphs[table[ord(char)]]
            glyph.draw(TransformPen(pen, (1, 0, 0, 1, offset, 0)))
            offset += glyph.width
        paths[label] = pen.getCommands()
    OUTLINES.write_text(
        json.dumps(
            {"em": font["head"].unitsPerEm, "paths": paths},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def chart(pairs, zh):
    def label(en, cn):
        return cn if zh else en

    times = [[p[group]["control"] / 1000 for p in pairs] for group in GROUPS]
    medians = list(map(median, times))
    change = (1 - medians[1] / medians[0]) * 100
    title = label("Speech to control", "开口到新动作接管")
    names = [label("Serial", "串行"), label("Streaming", "流式")]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 342" role="img">',
        f"<title>{title} · RoboTwin · {medians[0]:.3f} s → {medians[1]:.3f} s</title>",
        '<rect width="1200" height="342" rx="22" fill="#0b171b"/>',
        '<g font-family="Arial, Helvetica, PingFang SC, Noto Sans CJK SC, sans-serif">',
    ]

    han = json.loads(OUTLINES.read_text(encoding="utf-8")) if zh else None

    def text(x, y, message, size=23, color=INK, weight=500, anchor="start"):
        # SVG images do not inherit the README viewer's installed webfonts.
        if zh and message in han["paths"]:
            scale = size / han["em"]
            out.append(
                f'<path transform="translate({x} {y}) scale({scale} {-scale})" '
                f'fill="{color}" d="{han["paths"][message]}"><title>{escape(message)}</title></path>'
            )
            return
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
            f'font-size="{size}" text-anchor="{anchor}">{escape(message)}</text>'
        )

    def line(x, y, x2, y2, color=LINE, width=1):
        out.append(
            f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    text(42, 51, "ROBOTWIN  2.0     /     GPT-6.3 ASTRA", 19, MINT, 600)
    text(42, 102, title, 34, INK, 650)
    text(678, 104, f"−{change:.2f}%", 41, MINT, 700, "end")
    for i, (name, color) in enumerate(zip(names, (PEACH, MINT))):
        y = 158 + i * 74
        text(42, y, name, 24, color, 600)
        text(678, y, f"{medians[i]:.3f} s", 27, INK, 650, "end")
        out.append(
            f'<rect x="42" y="{y + 12}" width="636" height="13" rx="6" fill="{LINE}"/>'
        )
        out.append(
            f'<rect x="42" y="{y + 12}" width="{medians[i] * 636 / 9:.2f}" height="13" rx="6" fill="{color}"/>'
        )
    text(
        42,
        305,
        label("Medians across 12 matched layouts", "十二组配对布局的中位数"),
        21,
        SOFT,
    )
    line(721, 36, 721, 306)
    text(760, 57, label("Paired runs by seed", "逐组接管时间"), 25, INK, 600)
    for seconds in (0, 3, 6, 9):
        y = 261 - seconds * 19
        text(795, y + 6, f"{seconds} s", 17, SOFT, 500, "end")
        line(806, y, 1167, y)
    for i, pair in enumerate(pairs):
        x = 821 + i * 30
        a, b = [round(261 - group[i] * 19, 2) for group in times]
        line(x, a, x, b, "#729796", 3)
        out.append(f'<circle cx="{x}" cy="{a}" r="6" fill="{PEACH}"/>')
        out.append(
            f'<rect x="{x - 5.5}" y="{b - 5.5}" width="11" height="11" rx="1" fill="{MINT}"/>'
        )
        text(x, 297, str(pair["seed"]), 17, SOFT, 500, "middle")
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-font",
        action="store_true",
        help="Rebuild Chinese labels with fontTools",
    )
    if parser.parse_args().refresh_font:
        export_outlines()
    pairs = json.loads((DOCS / "data/comparison.json").read_text(encoding="utf-8"))[
        "pairs"
    ]
    for lang in ("en", "zh"):
        (DOCS / f"ui/comparison.{lang}.svg").write_text(chart(pairs, lang == "zh"))
