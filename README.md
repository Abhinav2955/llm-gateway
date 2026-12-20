# LLM Gateway

OpenAI-compatible gateway that sits in front of LLM providers and adds **caching, routing, resilience, cost control, guardrails and observability** — with an **eval gate in CI** that blocks regressions.

Live demo: [https://llm-gateway-a0eq.onrender.com](https://llm-gateway-a0eq.onrender.com) (UI with playground + live stats) · [API docs](https://llm-gateway-a0eq.onrender.com/docs) · [Live stats](https://llm-gateway-a0eq.onrender.com/public/stats)

```mermaid
flowchart LR
  C[Client / OpenAI SDK] --> A[Auth + rate limit + budget]
  A --> G[PII / secret masking]
  G --> E{Exact cache}
  E -- hit --> R[Response]
  E -- miss --> S{Semantic cache<br/>embedding + lexical guard}
  S -- hit --> R
  S -- miss --> F[Singleflight]
  F --> RT[Router: fallback / hedge / cascade<br/>circuit breakers, retry budget]
  RT --> P1[Groq] & P2[Gemini] & P3[Any OpenAI-compatible provider]
  RT --> R
  R --> U[(Usage log: Postgres)]
  R --> M[Prometheus / OTel traces]
```

## Features
| Area | What it does |
|---|---|
| Cache | Exact (sha256, tenant-isolated) + semantic (embedding NN in a partition of tenant/route/system-prompt/sampling). A **lexical guard** (numbers, negation, named entities, antonyms) must agree before a semantic hit is served. Streaming responses are cached and replayed as SSE |
| Cost | Per-key daily token/USD budgets, `max_tokens` clamp, cascade routing (cheap model first, escalate on empty/truncated/unsure/invalid-JSON), singleflight (N identical concurrent requests → 1 upstream call), cost + cost-avoided accounting |
| Latency | Hedged requests (adaptive delay = observed p95), streaming passthrough with TTFT metric, cache hits in ~1 ms |
| Reliability | Provider fallback chains, circuit breakers (half-open probe), retry budget (no retry storms), per-attempt cap, fail-open Redis, DB-down tolerant auth (bootstrap key) |
| Safety | PII/secret masking before anything leaves the gateway or enters a cache (email, India phone/Aadhaar/PAN, Luhn-valid cards, API keys) |
| Ops | Prometheus metrics + Grafana dashboard, OTel traces (`gen_ai.*`), `/public/stats`, per-request `x-gateway-*` headers, usage log in Postgres |
| Quality | Unit/integration tests (115), **eval gate** (cache safety, overhead, failover, hedge, cascade, singleflight), live answer-quality runner |

## Quickstart (local, no API keys — uses a mock upstream)
```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements-dev.txt
# terminal 1
uvicorn gateway.mock_upstream:app --port 9001
# terminal 2
$env:CONFIG_PATH="config/gateway.local.yaml"; $env:BOOTSTRAP_KEY="gw_local"
uvicorn gateway.app:app_factory --factory --port 8080
```
Open http://localhost:8080, or:
```bash
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer gw_local" -H "Content-Type: application/json" \
  -d '{"model":"fast","messages":[{"role":"user","content":"hello"}]}' -D-
```
Full stack (Postgres, Redis, Prometheus, Grafana): `docker compose up --build` → UI :8080, Grafana :3000 (dashboard "LLM Gateway").

Works with the OpenAI SDK: `OpenAI(base_url="http://localhost:8080/v1", api_key="gw_local")`.

## Deploy (free, no card): Render + Neon
1. **Neon**: create a project → copy the connection string (`postgresql://…?sslmode=require`).
2. **Provider keys** (any subset): Groq and Google AI Studio (Gemini); other OpenAI-compatible providers can be added in `config/gateway.yaml`. Verify the model IDs in `config/gateway.yaml` against each provider's docs — they drift.
3. Push this repo to GitHub → Render → **New → Blueprint** → select the repo (`render.yaml`).
4. Set env vars in Render: `DATABASE_URL`, `BOOTSTRAP_KEY` (`gw_` + long random string), `ADMIN_KEY`, and the provider keys.
5. Open the service URL. Check `/public/stats`: `providers[*].configured` should be true for the keys you set; `config.embedder_active` and `peak_rss_mb` tell you whether the embedding model fits in the 512 MB instance. If it OOMs, set `EMBEDDER=hash`.
6. **Keep it awake**: free instances sleep after 15 min idle (~1 min cold start). Add an uptime monitor (cron-job.org / UptimeRobot) hitting `/healthz` every 10 min, or set the repo variable `GATEWAY_URL` to use `.github/workflows/keepalive.yml`. One always-on service fits Render's 750 free hours/month.
7. Create tenant keys: `curl -X POST $URL/admin/keys -H "Authorization: Bearer $ADMIN_KEY" -d '{"name":"alice","rpm":30}'`.

Notes: the public `/demo/chat` is rate-limited per IP and globally so strangers can't burn your free-tier quotas. Neon scales to zero when idle; usage writes are batched in the background so a cold DB is never on the request path. Rate-limit/budget counters are in memory unless `REDIS_URL` is set (they reset on restart).

## Evals and the CI gate
```bash
python -m eval.gate                                   # cache safety, overhead, failover, hedge, cascade, singleflight
python -m eval.cache_quality --embedder fastembed --sweep   # choose the semantic threshold with the REAL embedder
python -m eval.quality.run_quality --base-url $URL --key $KEY --routes fast,smart,auto   # live answer quality + cascade efficiency
```
`.github/workflows/ci.yml` runs lint + tests + the gate on every PR; thresholds live in `eval/thresholds.yaml`.

## Measured results (all reproducible; read the caveats)
In-process eval (mock upstream, `python -m eval.gate`):

| Metric | Result |
|---|---|
| Gateway overhead per cache-miss request | p50 0.89 ms, p95 1.10 ms |
| Cache-hit latency | p50 0.41 ms (vs ~1.3 ms miss path with zero-latency upstream) |
| Success rate, 40%-flaky primary | 100% via gateway vs 65% direct |
| Hedge vs a 1500 ms primary (hedge after 150 ms) | p95 154 ms |
| 50 identical concurrent requests | 1 upstream call |
| Skewed repeated workload (180 req) | 83% hit rate, 56% accounted cost avoided |
| Guard alone, if embeddings say "identical" | blocks 79% of hard negatives, wrongly blocks 1/35 paraphrases |

Load test (`bash bench/run_bench.sh`: Locust, 20 users, 15 s, 50 ms mock upstream, **one shared vCPU running load generator + mock + gateway**):

| target | req/s | p50 ms | p95 ms |
|---|---:|---:|---:|
| direct to upstream | 387 | 51 | 53 |
| this gateway, cache miss | 329 | 58 | 79 |
| LiteLLM proxy (default config, 1 worker) | 58 | 360 | 410 |
| this gateway, cache hit | 1974 | 9 | 16 |

Caveats: indicative only — rerun on your own machine before quoting. LiteLLM is a far broader product (100+ providers, spend tracking, enterprise features); this gateway speaks OpenAI-compatible upstreams only, so the comparison measures per-request overhead, not feature parity. The hash embedder is lexical: with it, the semantic layer only catches near-duplicates (recall 0% on true paraphrases at threshold 0.90). **Paraphrase recall requires `fastembed`** — run the sweep and set the threshold from the result.

## Live deployment results (Render free + Neon + Groq)
Measured against the deployed service with `python -m eval.quality.run_quality` (24-question golden set, cache bypassed):

| route | accuracy | p50 ms | p95 ms | accounted cost |
|---|---:|---:|---:|---:|
| fast (`openai/gpt-oss-20b`) | 100% | 566 | 689 | $0.000225 |
| smart (`openai/gpt-oss-120b`) | 100% | 655 | 768 | $0.002370 |
| auto (cascade) | 100% | 574 | 609 | $0.000225 |

The cheap route matched the large model's accuracy at ~9% of the accounted cost. The cascade never needed to escalate on this easy set, so this shows the small model is sufficient here, not that the cascade rescued hard questions. Semantic cache with the real embedding model (`all-MiniLM-L6-v2`, ONNX): a paraphrase of a cached question matched at similarity 0.98 (threshold 0.90). Peak memory 275 MB on the 512 MB free instance.

## Verification
Verified: 115 tests, eval gate, real-process streaming, two instances sharing real Redis + Postgres, LiteLLM benchmark, and the live deployment above (real Groq calls, fastembed, Render, Neon). Not verified: Cerebras/Gemini/OpenRouter providers, the Grafana dashboard rendering, and the optional promptfoo config.

## Routing evaluation (live)
A 17-question "hard" set (letter counting, multi-step arithmetic, strict formatting, nested JSON) run against the deployed service with the cache bypassed:

| route | accuracy | p50 ms | p95 ms | accounted cost |
|---|---:|---:|---:|---:|
| fast | 100% | 643 | 763 | $0.000198 |
| smart (120b) | 100% | 691 | 872 | $0.002158 |
| auto (cascade) | 100% | 624 | 771 | $0.000424 |
| adaptive | 100% | 593 | 815 | $0.000773 |

What this does and does not show:
- With the client's `max_tokens` at 200 every route scored 94%: the reasoning models (`gpt-oss`) spend most of their token budget on hidden reasoning, so answers were truncated or empty. This was a test-harness bug, not a model weakness; at 1000 tokens all routes reach 100%. Reasoning models need generous token budgets.
- The cascade escalated live: when the small model's answer was empty or truncated the gateway retried on the large model (visible in `x-gateway-model` and `gateway_cascade_escalations_total`). The `auto` route cost ~20% of always-large at equal accuracy on this set.
- Adaptive routing sends simple prompts to the small model and complex prompts straight to the large one (verified live: a capital-city question went to `gpt-oss-20b` in 0.4 s, a "analyze the trade-offs step by step" prompt to `gpt-oss-120b`). The classifier is a heuristic (length, code, tools, multi-question, reasoning keywords). It labelled all 17 hard-set questions "simple" because they are short and keyword-free, so tricky short questions are only protected by the cascade validator, which catches empty/truncated/unsure/invalid-JSON answers but **not confident wrong answers**. A verifier or judge step would be the next improvement.
- This set did not separate the small and large models (both 100%), so the evidence is "same accuracy at lower cost on this set", not "the cascade rescues hard questions". 17 questions is a small sample.

## Billing correction, verifier and free-tier limits
- **Billing bug (found and fixed).** The cascade did not bill calls whose answers were rejected, so early cost figures for `auto` and `adaptive` were slightly understated. Every call is now billed (rejected answers and verification samples), and a cache hit credits back the full cost of producing the answer. Re-measured live (17 hard questions, cache bypassed, corrected accounting): `smart` 100% at $0.002128, `auto` 100% at $0.000453, i.e. **21% of `smart`'s accounted cost** at equal accuracy. The table in "Routing evaluation (live)" above predates the fix and understates the `auto` and `adaptive` rows.
- **Self-consistency verifier (`verify: agree`).** Samples the small model twice in parallel and escalates to the large model when the answers disagree, aiming at confident wrong answers. In the eval gate (mock models) it escalated 100% of an inconsistent model's answers and 0% of a consistent one's, at exactly 2x small-model cost. It is **not enabled on the live site** and has no live accuracy evidence: neither question set contained a case where the small model was confidently wrong, and the first live attempt doubled Groq calls past this account's free-tier limits (100 requests/day and 8,000 tokens/min on `gpt-oss-20b`), producing 429s (13/17 and 10/17 questions answered; every answered question was correct).
- **Free-tier reality.** On this Groq account uncached traffic is capped at about 100 requests/day, so the cache and failover matter. Routes can declare a `fallback:` pool of backup targets used only when every primary fails; `auto` and `adaptive` fall back to Gemini. The pool is verified in tests (including streaming); the live path uses the same code as the verified `chaos` failover route.

## Live failover proof
The `chaos` route puts a deliberately broken provider first (a Groq entry with an invalid API key) and Gemini second. On the live deployment, 6 of 6 requests returned HTTP 200 served by Gemini (`x-gateway-provider: gemini`, `x-gateway-fallbacks: 1`), and `/public/stats` shows the broken provider's circuit breaker `open` while `groq` and `gemini` stay `closed`. After three failures the gateway stops calling the broken provider, so later requests fail over instantly. Latency on this route (0.8-9 s) is dominated by Gemini's free-tier model, not by the failover.

## Semantic cache accuracy (real embedder)
Measured with `python -m eval.cache_quality --embedder fastembed --threshold 0.90` on 73 labelled prompt pairs (35 true paraphrases, 38 hard negatives such as entity swaps, number changes, negation and antonyms), using ONNX `all-MiniLM-L6-v2`:

| | Precision | Recall | Wrong answers served |
|---|---:|---:|---:|
| Embedding similarity only | 90.6% | 82.9% | 3 of 38 (7.9%) |
| + lexical guard | 96.7% | 82.9% | 1 of 38 (2.6%) |

The guard cut wrong-answer risk by two thirds at no recall cost. The remaining wrong answer is a direction swap ("10 kilometers to miles" vs "10 miles to kilometers"): same words, opposite meaning, similarity above 0.98 at every threshold, so neither the threshold nor the guard can catch it. Caveat: the guard's antonym list was written after seeing these pairs, so the gain is partly in-sample; see the held-out evaluation below for out-of-sample numbers.

## Held-out evaluation (out-of-sample)
44 further pairs (22 paraphrases, 22 hard negatives) were written after the guard was frozen; nothing was tuned on them. Same embedder (`all-MiniLM-L6-v2`), threshold 0.90.

| | Precision | Recall | Wrong answers served |
|---|---:|---:|---:|
| Embedding similarity only | 77.8% | 63.6% | 4 of 22 (18.2%) |
| + lexical guard | 86.7% | 59.1% | 2 of 22 (9.1%) |

- The guard halves wrong answers out of sample, at a cost of ~4 points of recall.
- Out-of-sample error (9.1%) is higher than on the tuning set (2.6%), as expected. With 22 negatives the 95% interval is roughly 2.5%-28%, so treat it as indicative.
- The antonym list generalises poorly: guard-only blocks 27% of held-out wrong-intent pairs vs 82% in-sample. Most of the guard's value comes from numbers, negation and named entities.
- Remaining wrong answers: a direction swap ("string to integer" vs "integer to string") and "quickly" vs "slowly" (not in the antonym list; deliberately not added, to keep the set held-out).
- Threshold sweep: wrong answers stay at 2 from 0.85 to 0.94 while recall falls from 86% to 59% at 0.90. 0.90 was kept because 44 pairs cannot justify moving it and precision matters more than hit rate.
- Implication: use the semantic layer for low-stakes, FAQ-style traffic with short TTLs; use the `x-gateway-cache: bypass` header or exact-match only where a wrong cached answer is costly.

## Observability
Grafana dashboard (provisioned from `deploy/grafana`) fed by the gateway's Prometheus metrics, under mixed synthetic traffic (cache hits and misses, a 40%-flaky provider, hedged and cascaded routes, streaming):

![Grafana dashboard](docs/grafana-dashboard.png)

Gateway overhead (p95, requests with no failover, hedge or escalation) was single-digit milliseconds under 6 concurrent workers in Docker; the quiet in-process benchmark measures about 1 ms. Failover waits, hedge delays and cascade retries are deliberately excluded from this number because they are upstream time, not gateway work. Reproduce with `docker compose up --build` and `python scripts/traffic.py`.

## Limits / next steps
**Resolved:**
- Per-model rate-limit breakers: a 429 opens a breaker for that one model only (Groq limits are per model), honouring `Retry-After` (capped at 15 min), so a throttled `gpt-oss-20b` no longer blocks `gpt-oss-120b`; server errors, timeouts and network failures still use the provider-level breaker. Upstream failures are labelled by reason (`rate_limited`, `server_error`, `timeout`, `network`, `auth`) in `gateway_upstream_errors_total`, and the stats page lists rate-limited models with a countdown. Tested against the mock provider (header handling, per-model isolation, recovery after the window, streaming); not yet observed against a real Groq 429. Found while testing: a late success arriving while a breaker is open used to shorten the block, now ignored.
- Daily token/cost budgets are rebuilt from the usage log after a restart. Verified live: a key that exhausted its budget stayed blocked after the service restarted. A hard crash can lose at most one usage-flush interval (20 s) of accounting.
- `stream: true` works on cascade and adaptive routes: the answer is validated internally and replayed as SSE (`x-gateway-buffered-stream: 1`). Trade-off: the client sees tokens only after the small model finishes. Complex adaptive prompts still stream live.
- Tool-call responses and multimodal requests (text parts, `data:` image URIs) are cached exact-match only. Remote image URLs and streaming tool calls bypass the cache.
- Prompts in non-Latin scripts skip the semantic layer (the embedder is English/Latin-script) and use the exact cache. The guard normalises Unicode digits and knows Spanish, French, German and Hinglish negation words.
- Opt-in cache persistence (`CACHE_PERSIST=1`): new cache entries are written to Postgres in the background and reloaded at startup, so redeploys and restarts do not start cold. Verified live on Render + Neon: an answer was served as an exact hit right after a service restart, with no model call. Stored data is the PII-masked prompt plus the response, expiring with the cache TTL (1 hour by default); the masker only catches known patterns, so free-text personal details can remain, which is why it is off by default. `DELETE /admin/cache` (admin key) forgets everything in the database, the exact cache and the semantic index; verified live. Rows written by a different embedder are ignored for the semantic layer.

**Remaining:**
- The semantic index is in-process per instance. pgvector sharing only matters with more than one instance (free Render runs one).
- Rate-limit windows reset on restart unless `REDIS_URL` is set (budgets do not).
- No Alembic migrations (`create_all` at startup).
- The lexical guard is heuristic and its antonym list generalises weakly (see the held-out evaluation). Multilingual semantic matching needs a multilingual embedder, which is memory-heavy for a 512 MB instance.
- The adaptive classifier is a heuristic. The cascade validator does not catch confident wrong answers; the optional verifier targets this but is unproven on live models and too call-hungry for Groq's free-tier limits.

See `docs/DESIGN.md` for decisions and trade-offs.
