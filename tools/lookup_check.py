"""Check captured hybrid state rollback at every possible block boundary.

A tiny deterministic model and controlled draft sequences exercise each
acceptance length. These fixtures never enter a worker or a benchmark.
Run in the model environment. Default CPU, one idle device for --cuda.
"""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.devices import allocate
from tools.check_pairs import require


def check(device):
    import torch
    from streamrua import lookahead
    from tools.decode_check import tiny
    from streamrua.decode import Decoder

    torch.set_num_threads(2)
    model = tiny(os.environ["STREAMRUA_WEIGHTS"], device).float()
    plain = Decoder(model)
    expected = "cuda_graph" if device == "cuda" else "static"
    trials = 0
    for width in (3, 6, 8):
        test = lookahead.LookupDecoder(model, width, capacity=16)
        for keep in range(1, width + 1):
            length = 5 + 3 * keep
            prompt = torch.randint(1, 300, (1, length), device=device)
            batch = dict(input_ids=prompt, attention_mask=torch.ones_like(prompt))
            limit = width * 2 + 3
            baseline = plain.generate(batch, limit=limit)
            ids = baseline["ids"]
            require(baseline["backend"] == expected, "Reference failed")

            def proposer(history, k, length=length, ids=ids, keep=keep):
                offset = len(history) - length
                tail = ids[offset : offset + k] + [1] * k
                if keep <= k:
                    tail[keep - 1] = (tail[keep - 1] + 1) % 100
                return tail[:k]

            outputs = []

            def callback(token, stamp, outputs=outputs, limit=limit):
                outputs.append((token, stamp))
                return len(outputs) == limit - 1

            with patch.object(lookahead, "propose", proposer):
                result = test.generate(batch, limit=limit, on_token=callback)
            require(
                result["backend"] == expected and result["fallback"] is None,
                str(result["fallback"]),
            )
            require(
                result["ids"] == ids[:-1]
                and outputs == list(zip(result["ids"], result["t_ns"]))
                and result["stop_reason"] == "callback",
                "Wrong continuation",
            )
            require(
                result["lookup"]["blocks"] == (limit - 2 + keep - 1) // keep,
                "Rejected block leaked or duplicated",
            )
            require(
                not test.step.history and not test.step.pending,
                "Request data survived the reset",
            )
            trials += 1
        with patch.object(
            lookahead, "propose", side_effect=ValueError("deliberate rejection")
        ):
            recovered = test.generate(batch, limit=limit)
        require(
            recovered["backend"] == "eager" and recovered["ids"] == ids,
            "Fallback drift",
        )
    print(f"Verified {trials} block boundaries and 3 fallback paths on {device}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = allocate(1)[0][0]["uuid"] if args.cuda else ""
    check("cuda" if args.cuda else "cpu")
