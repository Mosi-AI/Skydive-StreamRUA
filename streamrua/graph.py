"""Fixed-size CUDA workspaces for the pinned Transformers DeltaNet recurrence.

Tail positions have zero decay exponent and zero update weight. They cannot
change the final recurrent state. A workspace never retains decisions. Its
state input is overwritten on every invocation, including a zero on misses.
"""

import os


class _Workspace:
    def __init__(self, original, inputs, capacity, recurrent):
        import torch

        self.buffers = [
            t.new_zeros((t.shape[0], capacity, *t.shape[2:])) for t in inputs
        ]
        device = inputs[0].device
        self.state = None
        if recurrent:
            q, _, v, _, _ = inputs
            self.state = torch.zeros(
                q.shape[0],
                q.shape[2],
                q.shape[3],
                v.shape[3],
                dtype=torch.float32,
                device=device,
            )

        def run():
            return original(
                *self.buffers,
                use_qk_l2norm_in_kernel=True,
                initial_state=self.state,
                output_final_state=recurrent,
            )

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.device(device):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.device(device):
            self.out, self.final = run()

    def __call__(self, tensors, state, return_state):
        length = tensors[0].shape[1]
        for dest, src in zip(self.buffers, tensors, strict=True):
            dest[:, :length].copy_(src)
            dest[:, length:].zero_()
        if self.state is not None:
            if state is None:
                self.state.zero_()
            else:
                self.state.copy_(state)
        self.graph.replay()
        return self.out[
            :, :length
        ].clone(), self.final.clone() if return_state else None


class DeltaGraph:
    """One instance per model, used serially by its single worker."""

    def __init__(self, original, *, fused=False):
        self.original = original
        self.fused = None
        if fused:
            if __package__:
                from .delta import Fused
            else:
                from delta import Fused
            self.fused = Fused()
        self.workspaces = {}
        self.calls = 0

    def __call__(self, query, key, value, g, beta, **options):
        tensors = (query, key, value, g, beta)
        length = query.shape[1]
        state = options.get("initial_state")
        ret = bool(options.get("output_final_state"))
        recurrent = state is not None or ret
        if (
            length > 1024
            or query.shape[0] != 1
            or query.device.type != "cuda"
            or not options.get("use_qk_l2norm_in_kernel")
            or options.get("chunk_size", 64) != 64
        ):
            return self.original(*tensors, **options)
        limits = (128, 192, 512, 640, 1024) if recurrent else (640, 1024)
        capacity = next(n for n in limits if n >= length)
        k = (query.device, capacity, recurrent)
        if k not in self.workspaces:
            workspace = _Workspace(
                self.fused or self.original, tensors, capacity, recurrent
            )
            if self.fused is not None:
                # Check the first real padded input and the recurrent state of
                # each new shape. A changed reduction order must fail loudly.
                import torch

                workspace(tensors, state, ret)
                reference, carry = self.original(
                    *workspace.buffers,
                    initial_state=workspace.state,
                    output_final_state=recurrent,
                    use_qk_l2norm_in_kernel=True,
                )
                if not torch.equal(reference, workspace.out) or (
                    recurrent and not torch.equal(carry, workspace.final)
                ):
                    raise RuntimeError(
                        "Fused DeltaNet differs from reference. Set STREAMRUA_FUSED_DELTA=off"
                    )
            self.workspaces[k] = workspace
        self.calls += 1
        return self.workspaces[k](tensors, state, ret)


def install(model):
    layers = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]
    if (
        not layers
        or layers[0].chunk_gated_delta_rule.__name__ != "torch_chunk_gated_delta_rule"
    ):
        raise RuntimeError("Expected Transformers torch_chunk_gated_delta_rule")
    mode = os.environ.get("STREAMRUA_FUSED_DELTA", "off")
    if mode not in ("on", "off"):
        raise ValueError("STREAMRUA_FUSED_DELTA must be on or off")
    graph = DeltaGraph(layers[0].chunk_gated_delta_rule, fused=mode == "on")
    for layer in layers:
        if layer.chunk_gated_delta_rule != graph.original:
            raise ValueError("Unexpected mixed attention backends")
        layer.chunk_gated_delta_rule = graph
    return graph
