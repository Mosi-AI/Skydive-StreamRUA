"""Index H.264 sample boundaries for precise manual inspection of VFR recordings."""

import base64
import json
from pathlib import Path

import av


def index(media):
    result = {}
    for path in sorted(media.glob("D??.mp4")):
        with av.open(str(path)) as src:
            stream = src.streams.video[0]
            config = stream.codec_context.extradata
            if stream.codec_context.name != "h264" or config[0] != 1:
                raise ValueError("Expected AVCC")
            samples = [
                [round(p.pts * p.time_base * 1e6), p.pos, p.size, int(p.is_keyframe)]
                for p in src.demux(stream)
                if p.size
            ]
            if not samples[0][3] or samples != sorted(samples):
                raise ValueError("Expected keyframe first and no B-frames")
            result[path.stem] = dict(
                codec="avc1." + config[1:4].hex(),
                config=base64.b64encode(config).decode("ascii"),
                samples=samples,
            )
    return "window.H264=" + json.dumps(result, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[1] / "docs"
    (docs / "data/seek.js").write_text(index(docs / "media"))
