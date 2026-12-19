"""Deterministic fake OpenAI-compatible provider with failure injection, used for tests, CI gates and benchmarks.

Behaviour is selected by the *model name* so any client/gateway can drive it:
  mock                 healthy, ttft/token delay from env defaults
  mock-slow-<ms>       first-byte delay in ms           mock-ttft-<ms>  same
  mock-fail-<status>   always returns that HTTP status  mock-flaky-<pct> fails pct% of calls with 500
  mock-unsure          answers "I'm not sure..."        mock-length     finish_reason=length
  mock-empty           empty answer                     mock-badjson    non-JSON body
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def _directives(model: str) -> dict:
    parts, d, i = model.split("-"), {}, 1
    while i < len(parts):
        p = parts[i]
        if p in ("fail", "slow", "flaky", "ttft", "ra") and i + 1 < len(parts):
            d[p] = parts[i + 1]
            i += 2
        else:
            d[p] = True
            i += 1
    return d


def create_mock_app(ttft_ms: float | None = None, token_ms: float | None = None, n_tokens: int | None = None) -> FastAPI:
    ttft_ms = float(os.getenv("MOCK_TTFT_MS", 40)) if ttft_ms is None else ttft_ms
    token_ms = float(os.getenv("MOCK_TOKEN_MS", 3)) if token_ms is None else token_ms
    n_tokens = int(os.getenv("MOCK_N_TOKENS", 32)) if n_tokens is None else n_tokens
    app = FastAPI(title="mock-llm")
    app.state.calls = {}
    app.state.bodies = []
    rng = random.Random(1234)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        model = body.get("model", "mock")
        d = _directives(model)
        app.state.calls[model] = app.state.calls.get(model, 0) + 1
        app.state.bodies.append(body)
        delay = float(d.get("slow") or d.get("ttft") or ttft_ms) / 1000

        if "fail" in d:
            status = int(d["fail"])
            return JSONResponse({"error": {"message": f"injected failure {status}", "type": "mock"}}, status_code=status,
                                headers={"retry-after": str(d["ra"])} if "ra" in d else None)
        if "flaky" in d and rng.random() * 100 < float(d["flaky"]):
            return JSONResponse({"error": {"message": "injected flaky 500", "type": "mock"}}, status_code=500)

        msgs = body.get("messages") or []
        last_user = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), "") or ""
        if not isinstance(last_user, str):
            last_user = str(last_user)
        words = f"Mock answer from {model} to: {last_user[:60]}".split()
        if "variable" in d:  # a "confidently wrong" model: gives a different answer on every call
            app.state.counter = getattr(app.state, "counter", 0) + 1
            words = (f"The answer is {app.state.counter}".split() + ["lorem"] * n_tokens)[:n_tokens]
        if "unsure" in d:
            words = "I'm not sure about that, sorry.".split()
        words = (words + ["lorem"] * n_tokens)[:n_tokens] if "unsure" not in d else words
        if "empty" in d:
            words = []
        text = " ".join(words)
        finish = "length" if "length" in d else "stop"
        p_tok = sum(len(str(m.get("content", "")).split()) for m in msgs) + 4
        usage = {"prompt_tokens": p_tok, "completion_tokens": len(words), "total_tokens": p_tok + len(words)}
        cid, created = f"chatcmpl-mock{int(time.time()*1000)}", int(time.time())
        message = {"role": "assistant", "content": text}
        if "tool" in d:
            finish = "tool_calls"
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Kolkata"})}}]}

        if "badjson" in d:
            await asyncio.sleep(delay)
            return Response("<html>not json</html>", media_type="text/html")

        if not body.get("stream"):
            await asyncio.sleep(delay + len(words) * token_ms / 1000)
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage,
            })

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def gen():
            def chunk(delta, fr=None, usage_=None):
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": fr}]}
                if include_usage:
                    o["usage"] = usage_
                return f"data: {json.dumps(o)}\n\n"

            await asyncio.sleep(delay)
            yield chunk({"role": "assistant", "content": ""})
            for w in words:
                yield chunk({"content": w + " "})
                if token_ms:
                    await asyncio.sleep(token_ms / 1000)
            yield chunk({}, finish)
            if include_usage:
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage}
                yield f"data: {json.dumps(o)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


app = create_mock_app()
