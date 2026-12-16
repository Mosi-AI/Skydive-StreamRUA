"""Locate the two cartons and basket once, using only calibrated camera pixels."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from ...camera.sensors import FONT, Exposure, regions
from ...physics import JUICE, MILK


def locate(shot: Exposure, seed: int):
    """Return the visual addresses for control and a separate scoring key."""
    cartons = {}
    baskets = []
    for region in regions(shot, shuffle=seed).values():
        x, y, right, bottom = region["rect"]
        # The two upright cartons and basket rim are the only tall components.
        if not 125 <= region["center"][2] <= 155:  # mm above the floor
            continue
        if right - x >= 80:
            baskets.append(region)
            continue
        if bottom - y < 1.5 * (right - x):
            continue

        # Distinguish the orange print from red print for the instruction and
        # score keys. Neither the simulator's body poses nor masks are used.
        r, g, b = shot.color[y:bottom, x:right].astype(float).transpose(2, 0, 1)
        orange = (r > 60) & (r > 1.35 * g) & (g > 1.5 * b) & (g > 0.30 * r)
        red = (r > 60) & (r > 3 * g) & (r > 2 * b)
        if orange.mean() > 0.25:
            cartons[JUICE] = region
        elif red.mean() > 0.10 and orange.mean() < 0.15:
            cartons[MILK] = region
    if len(baskets) != 1 or len(cartons) != 2:
        raise ValueError("RGB-D could not distinguish both cartons and one basket")

    names = (MILK, JUICE) if seed % 2 else (JUICE, MILK)
    key = dict(zip(("A", "B"), names))
    book = {label: cartons[name] for label, name in key.items()}
    book["C"] = baskets[0]  # internal Drive address, never a selectable label
    return book, key


class Markers:
    """Show initial RGB close-ups even when the wrist occludes the live view."""

    def __init__(self, first: Image.Image, book: dict):
        self.font = ImageFont.truetype(str(FONT), 27)
        self.crops = {}
        # Position the close-ups in the left and right corners by image order.
        for label in sorted(("A", "B"), key=lambda k: book[k]["rect"][0]):
            x, y, r, b = book[label]["rect"]
            box = (x - 4, y - 4, r + 4, b + 7)
            crop = first.crop(box)
            crop = crop.resize((round(crop.width * 144 / crop.height), 144))
            self.crops[label] = box, crop

    def draw(self, frame: Image.Image, moved: str | None):
        draw = ImageDraw.Draw(frame)
        ink = "#101720"
        for side, (label, (box, crop)) in enumerate(self.crops.items()):
            x, y, r, b = box
            # Put each magnified crop on the same side as its source.
            u = 12 if side == 0 else frame.width - 12 - crop.width
            v = frame.height - 12 - crop.height
            draw.rectangle(
                (u - 3, v - 35, u + crop.width + 2, v + crop.height + 2),
                ink,
                "white",
                2,
            )
            frame.paste(crop, (u, v))
            draw.text(
                (u + crop.width // 2, v - 17), label, "white", self.font, anchor="mm"
            )
            if label == moved:
                continue
            draw.rectangle(box, outline=ink, width=4)
            draw.rectangle((x + 1, y + 1, r - 1, b - 1), outline="white", width=2)
            draw.rectangle((x - 34, y, x, y + 34), ink, "white", 2)
            draw.text((x - 17, y + 16), label, "white", self.font, anchor="mm")
        return frame
