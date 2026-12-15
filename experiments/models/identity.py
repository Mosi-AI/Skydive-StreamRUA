"""Identity and device layout for opt-in experiments outside the fixed 4B comparison."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .download import manifest


@dataclass(frozen=True)
class Profile:
    key: str

    def __post_init__(self):
        if self.key not in ("9b", "35b"):
            raise ValueError("Unknown model experiment")

    @property
    def name(self):
        return manifest(self.key)["modelscope"].split("/")[1]

    @property
    def shards(self):
        return 4 if self.key == "35b" else 1

    @property
    def weights(self):
        files = manifest(self.key)["files"]
        return {
            k: files[k]["sha256"] for k in sorted(files) if k.endswith(".safetensors")
        }

    @property
    def sha256(self):
        if len(self.weights) == 1:
            return self.weights["model.safetensors"]
        # Unambiguous digest of the ordered list of named per-file digests.
        data = json.dumps(self.weights, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def count(self, mode):
        if mode not in ("serial-1", "event-1", "stream-1", "stream-4"):
            raise ValueError("Unknown scheduling mode")
        replicas = 4 if mode == "stream-4" else 1
        if replicas * self.shards > 4:
            raise ValueError(
                "One 35B replica already uses all four GPUs. Select a one-replica mode."
            )
        return replicas

    def binding(self, cards, index):
        first = index * self.shards
        group = cards[first : first + self.shards]
        if len(group) != self.shards:
            raise ValueError("Incomplete worker group")
        return ",".join(c["uuid"] for c in group)

    def valid_pool(self, files):
        workers, cards = files["workers"], files["cards"]
        return (
            1 <= len(workers) <= 4
            and len(workers) * self.shards == len(cards) <= 4
            and len({c["uuid"] for c in cards}) == len(cards)
            and all("4090" in c["name"] for c in cards)
            and files["weights_sha256"] == self.sha256
            and all(
                w["device"] == self.binding(cards, i)
                and w["model"] == self.name
                and w["weights_sha256"] == self.sha256
                and w["shard_sha256"] == self.weights
                for i, w in enumerate(workers)
            )
        )

    @staticmethod
    def source():
        folder = Path(__file__).parent
        return {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(folder.iterdir())
            if f.suffix in (".py", ".txt", ".json", ".sh")
        }
