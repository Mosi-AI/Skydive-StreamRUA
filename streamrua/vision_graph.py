"""One CUDA graph for fresh Qwen3.5 image features on a fixed camera grid.

Only geometric embeddings and SDPA sequence boundaries depend solely on image
sizes. Re-run the patch projector, every vision block and the merger on new
pixels for each invocation. Other grid layouts use the original HF method.
"""

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling


class VisionGraph:
    def __init__(self, model):
        self.vision = model.model.visual
        self.original = self.vision.forward
        self.graph = None
        self.calls = self.bypassed = 0
        self.failure = None
        self.enabled = True

    def install(self):
        self.vision.forward = self.forward
        return self

    def _forward(self):
        v = self.vision
        x = v.patch_embed(self.pixels) + self.pos
        x = x.reshape(x.shape[0], -1)
        for block in v.blocks:
            x = block(x, cu_seqlens=self.ends, position_embeddings=self.rope)
        return x, v.merger(x)

    def _capture(self, pixels, grid):
        device = pixels.device
        self.pixels = pixels.clone()
        self.grid = grid.clone()
        self.pos = self.vision.fast_pos_embed_interpolate(grid)
        rotary = self.vision.rot_pos_emb(grid).reshape(pixels.shape[0], -1)
        angles = torch.cat((rotary, rotary), dim=-1)
        self.rope = angles.cos(), angles.sin()
        # The pinned SDPA implementation converts this list to Python in
        # each block. Build it on the host outside the graph to avoid copies.
        sizes = grid.detach().cpu()
        counts = torch.repeat_interleave(sizes[:, 1] * sizes[:, 2], sizes[:, 0])
        self.ends = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        if int(self.ends[-1]) != pixels.shape[0]:
            raise ValueError("Unexpected flattened image layout")
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.hidden, self.pooled = self._forward()
        graph.replay()
        # Any difference in features disables replay on this worker.
        ref = self.original(pixels, grid_thw=grid, return_dict=True)
        if not torch.equal(self.pooled, ref.pooler_output) or not torch.equal(
            self.hidden, ref.last_hidden_state
        ):
            raise ValueError("Captured image features differ from Transformers")
        self.graph = graph

    def forward(self, hidden_states, grid_thw=None, **kwargs):
        eligible = (
            self.enabled
            and self.failure is None
            and not self.vision.training
            and not torch.is_grad_enabled()
            and self.vision.config._attn_implementation == "sdpa"
            and kwargs.get("return_dict", True)
            and not set(kwargs) - {"return_dict"}
            and hidden_states.device.type == "cuda"
            and grid_thw is not None
        )
        if eligible and self.graph is None:
            try:
                self._capture(hidden_states, grid_thw)
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                self.failure = f"{type(exc).__name__}: {exc}".split("\n")[0][:160]
        if (
            eligible
            and self.graph is not None
            and (
                hidden_states.shape == self.pixels.shape
                and hidden_states.dtype == self.pixels.dtype
                and hidden_states.device == self.pixels.device
                and torch.equal(grid_thw, self.grid)
            )
        ):
            self.pixels.copy_(hidden_states)
            self.graph.replay()
            self.calls += 1
            return BaseModelOutputWithPooling(
                last_hidden_state=self.hidden.clone(), pooler_output=self.pooled.clone()
            )
        self.bypassed += 1
        return self.original(hidden_states, grid_thw=grid_thw, **kwargs)
