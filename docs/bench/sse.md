# Streaming a simulation observation to a vision model

[SSE](../../streamrua/bench/sse.py) uses Python 3.10+ and the standard library. Each turn sends
one prompt and the bytes of one PNG as a base64 data URL. Use a trusted endpoint and simulated
camera frames suitable for sharing. A hosted service receives both inputs and may charge for them.

## Choose a provider

Always pass both `--provider` and `--model` to the bench. The Python adapter requires the model
argument. The bench CLI has its own default model, so specify the exact ID served by your endpoint.

| Provider | POST destination | Credential |
| --- | --- | --- |
| `chat` | Required `STREAMRUA_BASE_URL` plus `/chat/completions` | Optional `STREAMRUA_API_KEY` |
| `responses` | Fixed `https://api.openai.com/v1/responses` | Required `OPENAI_API_KEY` |

For a running local OpenAI-compatible vision server, replace the example model ID with its
served name. Qwen, InternVL and Gemma deployments need image input and streaming support.

```bash
STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1 \
  ./run.sh bench run libero --provider chat --model org/Qwen-VL --timeout 90
```

For hosted chat, use an HTTPS base ending in `/v1`, optionally with a deployment prefix
such as `/compatible-mode/v1`. A trailing slash is fine. Plain HTTP is restricted to
`localhost` and loopback IPs. Credentials in URLs, query strings, fragments, path traversal
and full completion URLs are rejected. With no chat key, the request omits Authorization.

For the official Responses API, supply `OPENAI_API_KEY` in the process environment only if
your API account has access to the selected model. This command makes a live API request.

```bash
./run.sh bench run libero --provider responses --model gpt-6.3-astra --timeout 90
```

Responses sends `store=false`. It ignores the chat settings and `OPENAI_BASE_URL`.
Each provider reads only its own key at construction. Neither uses Codex sign-in, switches
models, follows redirects, discovers HTTP proxies or retries failed requests. The separate
`codex` provider remains available through the bench.

## Python interface

```python
from contextlib import closing
from pathlib import Path
from threading import Event
from streamrua.bench.sse import SSE

cancel = Event()  # The instruction reader can call cancel.set() during generation.
with closing(SSE("org/Qwen-VL", api="chat", timeout=90)) as engine:
    for delta in engine.stream("Read the visible label.", Path("camera.png"), cancel):
        print(delta, end="", flush=True)
    print(engine.metadata, engine.turn)
```

- `api` defaults to `chat`. Extra bench keyword arguments are ignored and cannot override
  credentials, destinations or request fields. Only one turn can run per instance.
- Each nonempty text delta is yielded immediately, including spaces and line breaks.
  Chat reads choice zero's `delta.content` through `[DONE]`. Responses reads
  `response.output_text.delta` through `response.completed`. Reasoning, role updates
  and final text copies are skipped. The bench validates commands separately.
- A new turn needs a fresh cancellation event. Setting it stops delivery and shuts down
  the connected socket even during a silent read. A pending DNS lookup or connect may
  finish in the background, but a late connection sends no POST. Cancellation cannot
  guarantee that a remote server stops computing. Close the iterator if you stop consuming
  early. Calling `engine.close()` interrupts the current turn and permanently closes the instance.
- The timeout is a whole-turn deadline in seconds, including time between iterator reads.
  The class default is 90. A deadline raises `TimeoutError`. HTTP failures, malformed or
  oversized events, provider errors, missing completion markers and empty generations raise
  `RuntimeError`. A partial reply may already have reached the caller.
- `metadata` records the provider and requested model ID. `turn` records `status`
  (`running`, `completed`, `interrupted`, `failed` or `timeout`), `deltas`, `chars`,
  `first_delta_ms`, final `elapsed_ms` and `http_status` when available. Times use the host
  monotonic clock from first iteration. Counts measure delivered strings and characters.
  The adapter excludes keys, endpoints, prompts, images, output text and server error
  details from these dictionaries. The bench can record inputs and raw output separately.

## Offline checks

From `v01/`, run the [isolated socket tests](../../tests/test_bench_sse.py) in an empty
environment with a unique log directory.

```bash
out=$(mktemp -d "$PWD/../logs/v02/sse-test-XXXXXX")
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR="$out" \
  STREAMRUA_HOME="$HOME/local/streamrua/clean" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  CUDA_VISIBLE_DEVICES="" bash --noprofile --norc -ec '
    source tools/env.sh
    ~/local/streamrua/clean/sim/bin/python -B -m pytest -p no:cacheprovider \
      --basetemp="$TMPDIR/pytest" -W error -q tests/test_bench_sse.py
  ' > "$out/pytest.log" 2>&1
cat "$out/pytest.log"
```

The tests use dummy credentials and a loopback HTTP server. A mock HTTPS constructor records
the requested host and port and routes the socket to that server. These checks cover request
formats, incremental delivery, cancellation, timeouts and error handling. They make no claims
about live TLS, model availability, generation quality or simulation success.
