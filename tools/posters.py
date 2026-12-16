"""Actual video samples for the task selector. No synthetic imagery."""

from pathlib import Path

import av


def posters(media):
    for n, index in enumerate([49, 68, 56, 145, 122, 45, 185, 119, 30, 86], 1):
        with av.open(str(media / f"D{n:02}.mp4")) as clip:
            frame = next(f for k, f in enumerate(clip.decode(video=0)) if k == index)
            frame.reformat(width=448, height=336).to_image().save(
                media / f"D{n:02}.webp", quality=85, method=5
            )


if __name__ == "__main__":
    posters(Path(__file__).resolve().parents[1] / "docs/media")
