"""Load profile shared by every benchmark target (gateway, LiteLLM, direct-to-upstream).
Env: BENCH_PATH, BENCH_MODEL, BENCH_KEY, BENCH_UNIQUE=1|0 (unique prompt per request), BENCH_BYPASS=1 (skip our cache)."""
import os
import uuid

from locust import FastHttpUser, constant, task

PATH = os.getenv("BENCH_PATH", "/v1/chat/completions")
MODEL = os.getenv("BENCH_MODEL", "fast")
KEY = os.getenv("BENCH_KEY", "")
UNIQUE = os.getenv("BENCH_UNIQUE", "1") == "1"
BYPASS = os.getenv("BENCH_BYPASS", "0") == "1"


class ChatUser(FastHttpUser):
    wait_time = constant(0)

    @task
    def chat(self):
        content = f"benchmark prompt {uuid.uuid4().hex}" if UNIQUE else "benchmark prompt constant"
        headers = {"Content-Type": "application/json"}
        if KEY:
            headers["Authorization"] = f"Bearer {KEY}"
        if BYPASS:
            headers["x-gateway-cache"] = "bypass"
        self.client.post(PATH, json={"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 64}, headers=headers)
