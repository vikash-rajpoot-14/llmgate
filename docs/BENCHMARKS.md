# Benchmarks

These numbers are from one Locust 2.48.0 run on 8 December 2026. They are not a vendor comparison and they are not steady-state capacity of a tuned production host. The raw Locust CSVs are in this directory.

## Conditions

Recorded in `environment.txt` at 2026-12-08T07:16:04Z, immediately before the runs:

- Host: Linux 6.18.66, 4 vCPU Intel Xeon (family 6, model 207, 1 thread per core), 15 GiB RAM, about 4.5 GiB available when the run started. No swap.
- Python 3.12.3, Locust 2.48.0, Docker server 29.1.3.
- Load: 20 users, spawn rate 10 per second, 30 seconds, think time 10–50 ms.
- Payload: `model=mock-chat`, `temperature=0`, one short user message.
- Mock upstream: `MOCK_LATENCY_MS=25`, `MOCK_JITTER_MS=0`. The direct-to-mock minimum of 25.81 ms is consistent with that sleep plus a little framework time.
- Stack under test, started with `docker compose up --build -d postgres redis mock gateway`:
  - gateway image built from this repo
  - `redis/redis-stack-server:7.4.0-v1`
  - `postgres:16-alpine`
  - the mock upstream
- Prometheus and Grafana are in `docker-compose.yml` and were not running during these four runs.
- Gateway settings for the run: auth on, demo key `lg_demo_local_dev_key` (1,000,000 RPM / 100,000,000 TPM), exact and semantic cache on, PII redaction on, injection policy `block`, usage rows written to Postgres.

Locust prints approximated percentiles. The table below uses the `50%`, `95%`, and `99%` columns of `*_stats.csv`, and the `Requests/s` and `Average Response Time` columns rounded to two decimals. The CSVs keep the full values.

## Results

| Run | Requests | Failures | RPS | Avg ms | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct mock (`direct_stats.csv`) | 10208 | 0 | 341.56 | 27.21 | 27 | 28 | 29 |
| Gateway, cache bypass (`gateway-bypass_stats.csv`) | 6162 | 0 | 206.19 | 64.60 | 62 | 95 | 120 |
| Gateway, unique prompt, cache miss (`gateway-miss_stats.csv`) | 5804 | 0 | 194.20 | 70.74 | 70 | 100 | 120 |
| Gateway, repeated prompt, exact hit (`gateway-hit_stats.csv`) | 8448 | 0 | 282.69 | 38.82 | 38 | 65 | 93 |

Cache bypass sends `X-LLMGate-Cache: bypass`, so every request still calls the mock. Unique prompts set a fresh id in the user message so the exact key misses. The hit run reused `ping once` after one warmup call.

## Gateway overhead

Subtracting the direct-mock percentiles from the cache-bypass percentiles:

| | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Bypass minus direct mock | 35 ms | 67 ms | 91 ms |

That is the difference between two separate 30-second runs, not a paired trace of the same request. The bypass path includes authentication, the Redis token bucket, guardrails, the upstream call, and a Postgres usage insert. The direct path is only the mock.

## Cache hit versus miss

| | p50 | p95 | p99 | RPS |
| --- | ---: | ---: | ---: | ---: |
| Exact hit | 38 | 65 | 93 | 282.69 |
| Unique miss | 70 | 100 | 120 | 194.20 |

A hit still does auth, the token bucket, a Redis read, and a usage insert, which is why its p50 (38 ms) is not close to zero. It is faster than a miss, and faster than the bypass run, because it does not wait on the 25 ms mock.

The miss run's minimum was 5.83 ms and the hit run's minimum was 4.68 ms. Those minima are not the center of either distribution; the medians above are. Both runs reported zero failures.

## Reproduce

From a running stack:

```bash
# direct mock
BENCH_HOST=http://127.0.0.1:8081 BENCH_LABEL=direct \
  LLMGATE_BENCH_MODEL=mock-chat python scripts/load/run_bench.py

# gateway, no cache
BENCH_HOST=http://127.0.0.1:8000 BENCH_LABEL=gateway-bypass \
  LLMGATE_BENCH_API_KEY=lg_demo_local_dev_key LLMGATE_BENCH_CACHE=bypass \
  python scripts/load/run_bench.py

# gateway cache miss
BENCH_HOST=http://127.0.0.1:8000 BENCH_LABEL=gateway-miss \
  LLMGATE_BENCH_API_KEY=lg_demo_local_dev_key LLMGATE_BENCH_UNIQUE=1 \
  python scripts/load/run_bench.py

# gateway exact hit (warm the prompt once first)
BENCH_HOST=http://127.0.0.1:8000 BENCH_LABEL=gateway-hit \
  LLMGATE_BENCH_API_KEY=lg_demo_local_dev_key \
  python scripts/load/run_bench.py
```

`scripts/load/run_bench.py` only prints the Locust CSV. It does not compute or smooth the figures.
