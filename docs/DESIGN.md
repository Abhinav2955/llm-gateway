# Design decisions and trade-offs

**Build vs adopt.** LiteLLM/Bifrost/Envoy AI Gateway exist. This project builds the core to demonstrate the mechanics (caching safety, routing, resilience, evals) and benchmarks against LiteLLM instead of pretending it doesn't exist. Provider adapters are intentionally absent: every free provider exposes an OpenAI-compatible endpoint.

**Semantic cache correctness is the hard part.** Embedding similarity alone serves wrong answers for entity swaps, number changes, negation and antonyms. Three defences: (1) partitioning by tenant/route/system prompt/sampling params, (2) a lexical guard that must agree (numbers, negation, proper nouns, antonym pairs/prefixes), (3) a labelled pair set (`data/paraphrase_pairs.jsonl`) plus a threshold sweep so the threshold is chosen from data per embedder. Residual risk: verb/scope changes ("reverse" vs "merge") need a real embedder; keep TTLs short and bypass via `x-gateway-cache: bypass`.

**Singleflight + exact cache before semantic.** Exact hits have zero false-positive risk and cost one KV read; semantic lookup costs an embedding, so it runs second and is skipped for multi-turn, tool and multimodal requests.

**Routing primitive.** Fallback, hedge and cascade share one race function: launch target 0; launch the next on failure (fallback) or after a delay (hedge); first success wins; losers are cancelled and their streams closed. Hedges and same-target retries draw from a retry budget (≤20% of recent traffic + floor) so an outage can't amplify load; failover to a *different* provider is not budget-limited. Circuit breakers use a single half-open probe and release the probe on cancellation (a hedge loser must not wedge a breaker).

**Streaming.** Failover/hedging only until the first chunk (after bytes reach the client the response is committed). Streams are cached only if they finish cleanly with `finish_reason=stop`; client disconnects are accounted as 499 and never cached. Cached streams are replayed as SSE.

**Accounting prices.** Free tiers cost $0, so each target carries a paid-equivalent price; dashboards show "accounted" cost and cost avoided. Budgets use the same numbers.

**State.** Memory store by default (single instance, zero infra) or Redis (shared exact cache, limiter, budgets; fails open). Usage is logged asynchronously in batches so a cold serverless Postgres never blocks requests. Bootstrap key authenticates without the DB.

**Observability.** Prometheus for metrics (Grafana dashboard provisioned), OTel spans with `gen_ai.*` attributes (spec still "Development": pin versions), `/public/stats` for the live page.

**Why not Redis Stack / RedisVL / Langfuse / Kubernetes.** Vectors are searched in-process (≤ a few thousand entries per instance) so plain Redis suffices; Langfuse needs ClickHouse (too heavy for free tiers/laptops); Kubernetes adds nothing a single free web service doesn't demonstrate. Each is a documented upgrade path.
