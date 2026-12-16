"""Rebuild the local Han fallback with fonttools 4.65.0. See THIRD_PARTY.md."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

SOURCE = "a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da"
ROOT = Path(__file__).resolve().parents[1]


def required():
    # GB 2312 levels 1 and 2 include words a user might type into the console.
    text = "".join(
        bytes((row, col)).decode("gb2312", errors="ignore")
        for row in range(0xB0, 0xF8)
        for col in range(0xA1, 0xFF)
    )
    paths = [
        "docs/*.js",
        "docs/*.html",
        "docs/data/*.js",
        "streamrua/live.html",
        "experiments/models/utterances.json",
        "cases.json",
    ]
    text += "！、。「」『』【】《》〈〉？；：，（）［］～％＃＆＊＋／"
    text += "".join(
        p.read_text(encoding="utf-8") for glob in paths for p in ROOT.glob(glob)
    )
    return {
        ord(c) for c in text if "\u3000" <= c <= "\u9fff" or "\uff01" <= c <= "\uffef"
    }


def build(source: Path, dest: Path) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected source font")
    font = TTFont(source, recalcTimestamp=False)
    codes = required()
    missing = codes.difference(font.getBestCmap())
    if missing:
        raise ValueError(f"Missing code points: {sorted(missing)}")
    options = subset.Options()
    options.hinting = False
    options.layout_features = []
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 13, 14]
    options.drop_tables += ["STAT"]
    cut = subset.Subsetter(options)
    cut.populate(unicodes=codes)
    cut.subset(font)
    instantiateVariableFont(font, {"wght": 430}, inplace=True)
    names = {
        1: "Skydive Han",
        2: "Regular",
        3: "1.0;SkydiveHan-Regular",
        4: "Skydive Han Regular",
        6: "SkydiveHan-Regular",
    }
    for record in font["name"].names:
        if record.nameID in names:
            record.string = names[record.nameID].encode(record.getEncoding())
    font.save(dest)
    print(len(codes), "code points", hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python tools/build_font.py SOURCE.ttf OUTPUT.ttf")
    build(Path(sys.argv[1]), Path(sys.argv[2]))
