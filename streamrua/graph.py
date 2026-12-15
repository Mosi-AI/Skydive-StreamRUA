"""One reusable CUDA graph for the stock, causal Gated DeltaNet prefill.

Only the pinned Transformers implementation is captured. Graph inputs are overwritten
on every call. No keys, values, or model decisions are reused across frames.
"""


class DeltaGraph:
    capacity = 640

    def __init__(self, original):
        self.original = original
        self.graph = None
        self.calls = 0

    def capture(self, inputs):
        import torch

        device = inputs[0].device
        self.buffers = [
            t.new_zeros((t.shape[0], self.capacity, *t.shape[2:])) for t in inputs
        ]

        def run():
            return self.original(*self.buffers, use_qk_l2norm_in_kernel=True)[0]

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.device(device):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.device(device):
            self.out = run()

    def __call__(self, query, key, value, g, beta, **options):
        tensors = (query, key, value, g, beta)
        length = query.shape[1]
        if (
            length > self.capacity
            or query.shape[0] != 1
            or options.get("initial_state") is not None
            or options.get("output_final_state")
            or not options.get("use_qk_l2norm_in_kernel")
        ):
            return self.original(*tensors, **options)
        if self.graph is None:
            self.capture(tensors)
        for dest, src in zip(self.buffers, tensors, strict=True):
            dest[:, :length].copy_(src)
            dest[:, length:].zero_()
        self.graph.replay()
        self.calls += 1
        return self.out[:, :length].clone(), None


def install(model):
    layers = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]
    if (
        not layers
        or layers[0].chunk_gated_delta_rule.__name__ != "torch_chunk_gated_delta_rule"
    ):
        raise RuntimeError("Expected Transformers torch_chunk_gated_delta_rule")
    graph = DeltaGraph(layers[0].chunk_gated_delta_rule)
    for layer in layers:
        if layer.chunk_gated_delta_rule != graph.original:
            raise ValueError("Unexpected mixed attention backends")
        layer.chunk_gated_delta_rule = graph
    return graph
