| target | requests | failures | req/s | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| direct (upstream only, 50ms) | 5806 | 0 | 387 | 51 | 53 | 55 |
| our gateway - cache miss | 4941 | 0 | 329 | 58 | 79 | 110 |
| LiteLLM proxy | 865 | 0 | 58 | 360 | 410 | 430 |
| our gateway - cache hit | 29635 | 0 | 1974 | 9 | 16 | 20 |
