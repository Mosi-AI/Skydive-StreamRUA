"""CPU device adapter for the Fast-RUA SAM3 service. Local simulation only.

The segmentation algorithms, HTTP protocol, scoring, masks and pixel prompts
belong to Fast-RUA and SAM3. This process has no simulator bindings.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import signal
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread


def cpu_client(url):
    """Allow two real FP32 image encodes to queue behind one serial CPU executor."""
    from rua_harness.vision.sam3_client import Sam3Client

    class CpuClient(Sam3Client):
        def __init__(self):
            super().__init__(url, timeout_s=180)
            self.encoding = Lock()

        def _upload(self, rgb, key):
            # A background upload may still be running when robot.measure()
            # requests the same image. Recheck the exact upstream image ID.
            with self.encoding:
                if not self._has(key):
                    super()._upload(rgb, key)

    return CpuClient()


def depth_scene(url, cameras, check_camera, log):
    from rua_harness.vision.rgbd import DepthScene

    client = cpu_client(url)
    try:
        return DepthScene(
            url, cams=cameras, check_cam=check_camera, log=log, client=client
        )
    except BaseException:
        client.close()
        raise


def load_engine(server, checkpoint, threads):
    import torch
    from PIL import Image
    from sam3.model.data_misc import interpolate
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    torch.set_num_threads(threads)
    # SAM3's fused kernel unconditionally downcasts to BF16. On CPU the
    # following FP32 layer requires the unfused linear + activation instead.
    from sam3.model import vitdet

    def linear_activation(activation, linear, values):
        activate = activation() if isinstance(activation, type) else activation
        return activate(linear(values))

    vitdet.addmm_act = linear_activation

    class CpuConstants(torch.overrides.TorchFunctionMode):
        """SAM3's encoder and decoder precompute two constants on CUDA even for a CPU model."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.pin_memory and args[0].device.type == "cpu":
                return args[0]
            kwargs = kwargs or {}
            if func in (torch.zeros, torch.arange) and kwargs.get("device") == "cuda":
                kwargs = dict(kwargs, device="cpu")
            return func(*args, **kwargs)

    class CpuEngine(server.Engine):
        def __init__(self):
            with CpuConstants():
                self.model = build_sam3_image_model(
                    device="cpu",
                    checkpoint_path=str(checkpoint),
                    load_from_HF=False,
                    enable_inst_interactivity=True,
                ).eval()
            self.proc = Sam3Processor(
                self.model, device="cpu", confidence_threshold=0.0
            )
            self.interpolate = interpolate
            self._text = OrderedDict()
            self.gpu_name = "CPU (float32)"
            self.bf16_values = 0

        @staticmethod
        def _autocast():
            return CpuConstants()

        def encode(self, rgb):
            with torch.inference_mode():
                state = self.proc.set_image(Image.fromarray(rgb))
            # No GPU transfer or quantization. Retain the actual native state.
            tensors = torch.utils._pytree.tree_leaves(state)
            size = sum(
                x.numel() * x.element_size() for x in tensors if torch.is_tensor(x)
            )
            return server.Picture([state], *rgb.shape[:2], size)

        def _state(self, pic):
            return pic.trunk[0]

        @lru_cache(maxsize=64)  # noqa: B019 - one engine per short-lived service process
        def _text_features(self, text):
            out = self.model.backbone.forward_text([text], device="cpu")
            return {k: out[k] for k in ("language_features", "language_mask")}

    return CpuEngine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-rua", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(args.fast_rua.resolve() / "harness" / "services"))
    import sam3_server as server

    h = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if (
        h.hexdigest()
        != "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
    ):
        raise ValueError("Unrecognized SAM3 checkpoint")
    engine = load_engine(server, args.checkpoint, args.threads)
    service = server.Service(engine, 8, 0, str(args.checkpoint))
    try:
        service.gpu.submit(engine.warm_up).result()
        with server.Server(("127.0.0.1", args.port), server.Handler) as http:
            http.service = service
            signal.signal(
                signal.SIGTERM, lambda *_: Thread(target=http.shutdown).start()
            )
            print(
                f"Ready on http://127.0.0.1:{http.server_port} · CPU · {h.hexdigest()}",
                flush=True,
            )
            http.serve_forever()
    finally:
        service.gpu.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
