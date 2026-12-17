"""Accelerated loopback gateway for OpenAI Chat Completions and native tools."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import re
import time
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from ..bench.weights import canonical, manifest, resolve
from .accelerated import ACCELERATED
from .devices import allocate


def error(code, message):
    return {"error": {"message": message, "type": "streamrua_error", "code": code}}


async def data(stream, packet):
    encoded = json.dumps(
        packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    await stream.write(f"data: {encoded}\n\n".encode())


def application(router, model, *, timeout, key="", v03_compat=False):
    """No file reads, tool execution, URL fetching or transcript logging."""
    from aiohttp import web

    from ..bench.api_payload import InvalidRequest
    from .api import MAX_BYTES, parse, parse_legacy, revision
    from .tool_deltas import ToolStream, requested

    created = int(time.time())
    clients = 0

    @web.middleware
    async def admit(request, handler):
        nonlocal clients
        if request.headers.get("Origin") is not None or not re.fullmatch(
            r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", request.host
        ):
            raise web.HTTPForbidden()
        if key and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(),
            ("Bearer " + key).encode(),
        ):
            raise web.HTTPUnauthorized()
        if clients >= 24:
            raise web.HTTPTooManyRequests()
        clients += 1
        try:
            return await handler(request)
        finally:
            clients -= 1

    async def models(request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": created,
                        "owned_by": "local",
                    }
                ],
            }
        )

    async def health(request):
        ok = all(r.accepting for r in router.replicas)
        return web.json_response(
            {
                "ready": ok,
                "model": model,
                "v03_compat": v03_compat,
                "replicas": [
                    {
                        "active": len(r.jobs),
                        "accepting": r.accepting,
                        "capacity": r.capacity,
                        **{
                            k: r.meta.get(k)
                            for k in (
                                "backend",
                                "device",
                                "tensor_parallel",
                                "context",
                                "graph",
                                "prefix_cache",
                                "warmup",
                            )
                        },
                    }
                    for r in router.replicas
                ],
            },
            status=200 if ok else 503,
        )

    async def interrupt(request):
        try:
            if request.can_read_body or "Content-Encoding" in request.headers:
                raise InvalidRequest("No body expected for interruption")
            sid, version = revision(request.headers)
            stopped = router.interrupt(sid, version)
            return web.json_response(
                {"cancelled": stopped, "through": version},
                headers={"Cache-Control": "no-store"},
            )
        except InvalidRequest as exc:
            return web.json_response(error(exc.status, str(exc)), status=exc.status)

    async def complete(request):
        job = stream = None
        try:
            if (
                request.content_type != "application/json"
                or "Content-Encoding" in request.headers
            ):
                raise InvalidRequest("Expected uncompressed JSON", 415)
            sid, version = revision(request.headers)
            async with asyncio.timeout(min(10, timeout)):
                body = await request.read()
                deserialize = parse_legacy if v03_compat else parse
                spec, streaming, usage = await asyncio.to_thread(
                    deserialize, body, model
                )
                if requested(request.headers, spec, streaming, legacy=v03_compat):
                    spec["tool_deltas"] = True
            async with asyncio.timeout(timeout):
                job = router.submit(spec, sid, version)
                index = router.replicas.index(job.replica)
                headers = {
                    "X-StreamRUA-Replica": str(index),
                    "Cache-Control": "no-store",
                }
                base = {
                    "id": "chatcmpl-" + uuid4().hex,
                    "created": int(time.time()),
                    "model": model,
                    "object": "chat.completion.chunk"
                    if streaming
                    else "chat.completion",
                }

                async def delta(value, reason=None):
                    if job.cancelled:
                        raise InvalidRequest("Superseded request", 409)
                    await data(
                        stream,
                        dict(
                            base,
                            choices=[
                                {"index": 0, "delta": value, "finish_reason": reason}
                            ],
                        ),
                    )

                if streaming:
                    tools = ToolStream()
                    stream = web.StreamResponse(
                        headers={**headers, "Content-Type": "text/event-stream"}
                    )
                    await stream.prepare(request)
                    await delta({"role": "assistant"})
                while True:
                    packet = await job.next()
                    if packet["kind"] == "result":
                        break
                    if packet["kind"] == "argument":
                        if not streaming or not spec.get("tool_deltas"):
                            raise InvalidRequest("Unexpected argument delta", 502)
                        await delta(tools.delta(packet["part"]))
                    elif streaming:
                        if tools.prefix:
                            raise InvalidRequest("Unconfirmed tool arguments", 502)
                        await delta({"content": packet["content"]})
                if packet["cancelled"] or packet["reason"] not in (
                    "stop",
                    "length",
                    "tool_calls",
                ):
                    raise InvalidRequest("Incomplete generation", 502)
                msg, reason = packet["message"], packet["reason"]
                if not streaming:
                    return web.json_response(
                        dict(
                            base,
                            choices=[
                                {"index": 0, "message": msg, "finish_reason": reason}
                            ],
                            usage=packet["usage"],
                        ),
                        headers=headers,
                    )
                calls = tools.finish(msg, reason)
                if calls:
                    await delta(calls)
                await delta({}, reason)
                if usage:
                    await data(stream, dict(base, choices=[], usage=packet["usage"]))
                await stream.write(b"data: [DONE]\n\n")
                return stream
        except (InvalidRequest, TimeoutError) as exc:
            code = exc.status if isinstance(exc, InvalidRequest) else 504
            reason = (
                str(exc) if isinstance(exc, InvalidRequest) else "Request timed out"
            )
            if stream and stream.prepared:
                # Never send a successful finish or [DONE] for a partial response.
                await data(stream, error(code, reason))
                return stream
            return web.json_response(error(code, reason), status=code)
        finally:
            if job:
                router.release(job)

    app = web.Application(
        middlewares=[admit],
        client_max_size=MAX_BYTES,
        handler_args={"auto_decompress": False},
    )
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/streamrua/interrupt", interrupt)
    app.router.add_post("/v1/chat/completions", complete)
    return app


def arguments(argv):
    p = argparse.ArgumentParser(prog="./run.sh v04 serve", description=__doc__)
    p.add_argument(
        "--engine", choices=("vllm", "sglang", "transformers"), default="vllm"
    )
    p.add_argument("--model", default="4b")
    p.add_argument(
        "--weights",
        type=Path,
        help="Pinned local snapshot (checked against its manifest)",
    )
    p.add_argument("--gpus", required=True, help="Physical ordinals in order, e.g. 0,1")
    p.add_argument(
        "--tp", type=int, choices=(1, 2, 4), default=1, help="Devices per replica"
    )
    p.add_argument(
        "--parallel",
        type=int,
        help="Decode requests per replica (Transformers 1, other engines default 2, maximum 4)",
    )
    p.add_argument("--context", type=int)
    p.add_argument("--fraction", type=float)
    p.add_argument("--port", type=int, default=8124)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument(
        "--warm-cameras",
        action="store_true",
        help="Prime two neutral 512 px views and chunked prefill before accepting traffic",
    )
    p.add_argument(
        "--v03-compat",
        action="store_true",
        help="Use the v0.3 single-image contract and its image-first prompt order",
    )
    p.add_argument("--ngram", type=int, choices=range(1, 9))
    args = p.parse_args(argv)
    if (
        not re.fullmatch(r"\d+(?:,\d+)*", args.gpus, re.ASCII)
        or len(args.gpus.split(",")) not in (1, 2, 4)
        or len(set(args.gpus.split(","))) != len(args.gpus.split(","))
        or len(args.gpus.split(",")) % args.tp
    ):
        p.error("Use 1, 2 or 4 distinct devices and equal groups")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?", args.model):
        p.error("Invalid model name")
    try:
        name = canonical(args.model)
    except ValueError as exc:
        p.error(str(exc))
    if name not in ACCELERATED:
        p.error("This checkpoint uses the independent ./run.sh bench serve entry")
    if args.engine == "transformers":
        if name not in (canonical("4b"), canonical("9b")):
            p.error("Native Transformers supports Fast-RUA 4B and 9B only")
        if args.tp != 1 or args.parallel not in (1, None):
            p.error("Use one device and one active decode per Transformers replica")
        if args.fraction is not None or (args.context or 0) > 24576:
            p.error(
                "Transformers uses direct memory allocation and at most 24576 tokens"
            )
        args.parallel = 1
    elif args.parallel is None:
        args.parallel = 2
    if "27b-" in name and args.tp != 4:
        p.error("Use --tp 4 for BF16 27B on 24 GiB GPUs")
    if not (
        0 < args.port < 65536 and 1 <= args.parallel <= 4 and 0 < args.timeout <= 3600
    ):
        p.error("Invalid port, concurrency or timeout")
    if args.fraction is not None and not 0.1 <= args.fraction < 1:
        p.error("Invalid GPU fraction")
    if args.context is not None and not 1024 <= args.context <= 65536:
        p.error("Invalid context window")
    if args.ngram and args.engine != "vllm":
        p.error("Prompt lookup requires vLLM")
    if args.warm_cameras and (
        args.no_warmup or args.engine != "vllm" or (args.context or 8192) < 8192
    ):
        p.error("--warm-cameras requires vLLM, warmup and at least 8192 tokens")
    return args


def main(argv=None):
    args = arguments(argv)
    from aiohttp import web

    from .pool import Replica, Router, groups

    key = os.environ.pop("STREAMRUA_SERVE_KEY", "")
    if key and not re.fullmatch(r"[!-~]{16,256}", key):
        raise ValueError(
            "Expected 16 to 256 printable ASCII characters for the server key"
        )
    root = Path(
        os.getenv("STREAMRUA_MODELS_HOME") or os.getenv("STREAMRUA_HOME", ".local")
    )
    weights = args.weights or root / manifest(args.model)["modelscope"].split("/")[1]
    if not weights.is_dir():
        if args.weights:
            raise FileNotFoundError("Missing checkpoint folder")
        weights = resolve(args.model)
    cards = allocate(args.gpus.split(","))
    targets = groups(cards, args.tp)
    replicas = [Replica(args.parallel) for _ in targets]
    options = {
        "backend": args.engine,
        "model_id": args.model,
        "weights": str(weights.absolute()),
        "warmup": not args.no_warmup,
        "warm_cameras": args.warm_cameras,
        "tuning": {
            "graph": not args.no_graph,
            "cold": args.no_cache,
            "capacity": args.parallel,
            "ngram": args.ngram,
            **{
                k: v
                for k, v in vars(args).items()
                if k in ("context", "fraction") and v is not None
            },
        },
    }

    async def engines(app):
        async with AsyncExitStack() as stack:
            # Disjoint replicas load simultaneously. On any failure, first
            # drain in-flight starts, then reap every child including peers.
            for replica in replicas:
                stack.push_async_callback(replica.close)
            async with asyncio.TaskGroup() as sessions:
                for group, replica in zip(targets, replicas, strict=True):
                    sessions.create_task(replica.connect(group, options))
            yield

    app = application(
        Router(replicas),
        args.model,
        timeout=args.timeout,
        key=key,
        v03_compat=args.v03_compat,
    )
    app.cleanup_ctx.append(engines)
    web.run_app(
        app,
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        handler_cancellation=True,
        shutdown_timeout=10,
    )


if __name__ == "__main__":
    main()
