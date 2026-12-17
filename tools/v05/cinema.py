"""Typography for a short, time-labelled edit. No synthetic action frames."""

from __future__ import annotations

from functools import lru_cache
from math import cos, pi

from PIL import Image, ImageDraw

from .display import (
    AMBER,
    GRAY,
    INK,
    MINT,
    WHITE,
    H,
    W,
    fade,
    logo,
    stamp,
    text,
    waveform,
)
from .encode import FPS


def smooth(x):
    return (1 - cos(pi * min(1, max(0, x)))) / 2


@lru_cache(maxsize=1)
def shade():
    mask = Image.new("L", (W, 1))
    mask.putdata([round(210 * (1 - smooth((x + 90) / 1410))) for x in range(W)])
    return mask.resize((W, H))


def identity(d, x=64, y=72):
    logo(d, x, y - 14, 1.08)
    text(d, x + 67, y, "Skydive StreamRUA", 36, weight=750)
    text(d, x + 426, y, "0.5", 25, MINT, weight=700)


def clock(d, cut, t, skipped):
    x = 1856
    rate = f"{cut.rate:g}×"
    text(d, x - 105, 59, "SOURCE  " + stamp(t), 27, WHITE, right=True, weight=650)
    text(d, x, 59, rate, 37, MINT if cut.rate == 1 else AMBER, right=True, weight=810)
    label = "EDIT"
    if skipped > 0.099:
        label += f"   /   {skipped:.1f} s CUT"
    width = text(d, x, 106, label, 25, WHITE, right=True, weight=640)
    text(d, x - width - 17, 106, "剪辑", 25, WHITE, right=True, family="han")


def subtitles(d, voice, t, scene):
    """Editorial translations over the actual PCM. Kept separate from ASR data."""
    accent = MINT if voice["v"] == 1 else AMBER
    zh = voice["zh"]
    en = voice["en"]
    if scene == "twin" and voice["v"] == 1:
        zh = "…" + zh.split("，")[-1]
        en = "…then put it in the blue tray."
    waveform(d, voice, t, (65, 856), accent)
    text(
        d,
        228,
        856,
        f"VOICE   {voice['v']:02d}    /    SUBTITLES",
        24,
        accent,
        weight=750,
    )
    text(d, 60, 928, zh, 57, WHITE, family="han", width=919)
    text(d, 63, 997, en, 32, GRAY, weight=535, width=925)


def heading(d, scene, engine, n, insert):
    logo(d, 65, 55, 1.12)
    text(d, 137, 72, n, 30, MINT, weight=790)
    width = text(d, 197, 72, scene, 39, weight=760)
    text(
        d,
        223 + width,
        74,
        engine + ("   /   CAM 02" if insert else ""),
        25,
        GRAY,
        weight=570,
    )


def lead(d, tag, title, subtitle, progress=1, accent=MINT):
    y = round(18 * (1 - smooth(progress)))
    d.line((66, 858 + y, 105, 858 + y), fill=accent, width=5)
    text(d, 125, 859 + y, tag, 25, accent, weight=720, width=795)
    text(d, 62, 927 + y, title, 60, WHITE, family="han", width=920)
    text(d, 65, 997 + y, subtitle, 30, GRAY, weight=510, width=928)


def chapter(im, d, zh, en, sub, age):
    # An optical mask under typesetting only. Camera pixels and times remain intact.
    im.paste(INK, (0, 0, W, H), shade())
    shift = round(24 * (1 - smooth(age * 2.55)))
    x = 72
    d.line((x, 304, x + 53, 304), fill=MINT, width=6)
    text(d, x + 74, 305, sub, 30, MINT, weight=720)
    for k, row in enumerate(zh):
        text(
            d,
            x - 3,
            414 + 126 * k + shift,
            row,
            110,
            WHITE if k == 0 else MINT,
            family="latin" if row.isascii() else "han",
            weight=775,
            width=796,
        )
    text(d, x, 391 + 126 * len(zh) + shift, en, 40, WHITE, weight=620, width=830)


def rail(d, film, frame):
    start = 64
    width = W - 2 * start
    for a, b in film.spans:
        at = round(start + width * a / film.total)
        to = round(start + width * b / film.total) - 9
        d.line((at, 1042, to, 1042), fill=(91, 105, 109), width=4)
        if frame >= a:
            fill = round(at + (to - at) * min(1, (frame - a + 1) / (b - a)))
            d.line((at, 1042, fill, 1042), fill=MINT, width=4)


def information(scene, name, evidence):
    p = evidence["physics"]
    t = evidence["timing"]
    if scene == "libero":
        g = p["grasp"]
        return {
            "track": (
                f"NEW DRIVE   /   {t[1]['final_to_physics_ms'] / 1000:.2f} s AFTER ASR",
                "追上移动的牛奶盒",
                "A fresh view changes the next reach.",
            ),
            "pinch": (
                "RGB-D   /   MOVING TARGET",
                "滑台还在动",
                "The gripper closes on a moving carton.",
            ),
            "lift": (
                f"GRASP   /   TRAY SPEED {g['first_grasp_tray_speed_mm_s']:.1f} mm/s",
                "夹住，再抬起",
                "Two fingertips hold the carton as it rises.",
            ),
        }[name]
    if scene == "twin":
        hand = p["handoff"]
        dest = p["edit"]
        return {
            "raise": (
                "TWO ARMS   /   ONE LOAD",
                "先交给另一只手",
                "The second hand meets the load in midair.",
            ),
            "reject": (
                "INVALID LINE   /   Q06",
                "一行被拒绝，重新观察",
                "One invalid line. The model looks again.",
            ),
            "transfer": (
                "HANDOFF   /   PHYSICAL CONTACT",
                "在空中换手",
                "The first grip opens only after the second closes.",
            ),
            "clear": (
                "NEW DESTINATION   /   01",
                "空手先让路",
                "The empty hand clears the path.",
            ),
            "redirect": (
                f"CARRYING HAND   /   {dest['receiver_after_final_ms'] / 1000:.2f} s AFTER ASR",
                "持物手转向橙色托盘",
                "The carrying hand turns toward orange.",
            ),
            "place": (
                f"FOUR-PAD CONTACT   /   {hand['four_pad_ms'] / 1000:.2f} s SIM TIME",
                "放下，松手",
                "The red bar comes to rest in the orange tray.",
            ),
        }[name]
    return {
        "undo": (
            "UNDO   /   RETURN",
            "放回刚才的位置",
            "Return the car to its original place.",
        ),
        "next": (
            "NEW REQUEST   /   REGRASP",
            "换一件，再拿起",
            "The next request switches objects.",
        ),
        "tidy": (
            "CONTEXT   /   PLACEMENT",
            "把它放在笔和我之间",
            "Place it between the pen and me.",
        ),
        "remember": (
            "MEMORY   /   TURN 05",
            "回到最初的请求",
            "Resume the original request without a name.",
        ),
    }[name]


def paint(film, frame):
    shot, n, src = film.locate(frame)
    section = film.takes[shot.scene]
    take = section.take
    t = src / FPS
    index = film.shots.index(shot)
    last = film.shots[index - 1] if index else None
    skip = (shot.start - last.stop) / FPS if last and shot.scene == last.scene else 0
    im = section.expose(shot, src)
    fade(im, top=195, bottom=368)
    d = ImageDraw.Draw(im)
    code, scene, engine, _, _ = take.title
    key, voice, job, move, badge = take.at(t)
    if shot.theme == "opening":
        chapter(
            im,
            d,
            ["拿到一半，", "也能改主意。"],
            "Change your mind mid-motion.",
            "01    /    LIBERO   +   MuJoCo",
            n / FPS,
        )
        identity(d)
        subtitles(d, voice, t, shot.scene)
    elif shot.theme == "close":
        chapter(
            im,
            d,
            ["Skydive", "StreamRUA"],
            "github.com/Mosi-AI/Skydive-StreamRUA",
            "V0.5   /   STREAMING ROBOT AGENTS",
            n / FPS,
        )
        identity(d)
        text(
            d, 72, 972, "原速全片、语音与模型记录可逐帧复核。", 38, WHITE, family="han"
        )
    else:
        heading(d, scene, engine, code, shot.angle)
        if shot.theme in ("edit", "voice", "handoff", "desk"):
            subtitles(d, voice, t, shot.scene)
        else:
            args = information(shot.scene, shot.theme, take.trace)
            lead(
                d,
                *args,
                progress=n / 10 if not last or last.theme != shot.theme else 1,
                accent=AMBER if shot.theme == "reject" else MINT,
            )
        take.telemetry(d, t, key, voice, job, move, badge)
    clock(d, shot, t, skip)
    rail(d, film, frame)
    return im
