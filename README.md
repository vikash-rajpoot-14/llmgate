# LLMGate

LLMGate is an OpenAI-compatible gateway for application traffic that needs more than a direct provider SDK call: a place to put virtual keys, per-key budgets, a cache, and a single schema in front of OpenAI, Anthropic, and Gemini.

It is a portfolio project. The numbers in [the benchmark section](#benchmarks) come from a Locust run against the Compose stack. They are not marketing figures.

```mermaid
flowchart LR
  client[Client SDK]
  gate[LLMGate]
  redis[(Redis Stack)]
  pg[(Postgres)]
  up[OpenAI / Anthropic / Gemini / mock]

  client -->|OpenAI schema| gate
  gate --> redis
  gate --> pg
  gate --> up
```

## What it does

- `POST /v1/chat/completions` including SSE streaming, `POST /v1/embeddings`, `GET /v1/models`, `/healthz`, `/readyz`, and Prometheus `/metrics`.
- Adapters for OpenAI, Anthropic Messages, and Gemini `generateContent`, all returned in the OpenAI chat schema. Model routes have fallbacks, per-provider timeouts, retries with equal jitter, and a per-process circuit breaker.
- An exact Redis cache keyed by a hash of the normalized request, and a semantic cache on Redis Stack vector search. TTLs, `X-LLMGate-Cache: bypass`, and `X-LLMGate-Cache` on the response (`hit`, `semantic`, `miss`, `bypass`, `skip`, `off`).
- PII redaction for email, phone, Luhn-valid card numbers, Indian PAN, Verhoeff-valid Aadhaar, SSN-shaped numbers, and IPv4, with optional restore. Prompt-injection heuristics with a pluggable classifier, policy `block`, `flag`, or `off`.
- SHA-256 virtual keys, a Redis token bucket for RPM and TPM, a 30-day USD budget, model allowlists, an admin API, and a Typer CLI.
- Usage and estimated cost in Postgres, a static price table, JSON logs with request ids, optional OpenTelemetry and Langfuse, and a Grafana dashboard provisioned by Compose.

## Limits worth knowing

- The default semantic embedder is a local feature hash, not a neural embedding model. Point `LLMGATE_EMBEDDING_PROVIDER` at `openai` or `gemini` and match `LLMGATE_SEMANTIC_CACHE_DIM` if you want provider vectors.
- Prices are a checked-in list-price table. They are not pulled from provider billing APIs. Override them with `LLMGATE_PRICING_JSON`.
- The OpenAI adapter forwards the request, including tool calls. The Anthropic and Gemini adapters normalize text chat. Anthropic tool-use blocks are flattened into text.
- The circuit breaker lives in the worker process. It is not shared across replicas.
- A semantic hit returns a stored answer for a nearby prompt. Keep the threshold high. The default is `0.95`.
- Cache is skipped when `temperature > 0` and `seed` is unset, and when `n` is not 1.

## Quickstart

```bash
docker compose up --build
```

That starts the gateway on port 8000, a mock OpenAI-compatible upstream (25 ms of configured sleep), Redis Stack, Postgres, Prometheus on 9090, and Grafana on 3000 (anonymous view, admin password `admin`). No provider API key is required. The mock is the OpenAI base URL.

Local-only credentials in the Compose file:

| | |
| --- | --- |
| API key | `lg_demo_local_dev_key` |
| Admin token | `local-admin-token` |

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer lg_demo_local_dev_key" \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-chat","messages":[{"role":"user","content":"ping once"}],"temperature":0}'
```

A second identical call returns `X-LLMGate-Cache: hit`. Streaming:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer lg_demo_local_dev_key" \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-chat","stream":true,"messages":[{"role":"user","content":"ping once"}],"temperature":0}'
```

OpenAI SDK, pointed at the gateway:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="lg_demo_local_dev_key")
response = client.chat.completions.create(
    model="mock-chat",
    messages=[{"role": "user", "content": "ping once"}],
    temperature=0,
)
print(response.choices[0].message.content)
```

Create a real key (plaintext is printed once):

```bash
export LLMGATE_DATABASE_URL=postgresql+asyncpg://llmgate:llmgate@localhost:5432/llmgate
llmgate keys create --name app --rpm 60 --tpm 100000 --budget 25 --models gpt-4o-mini
llmgate keys list
llmgate usage --hours 24
```

Postgres is not published by Compose. Run the CLI from a one-off container, or publish port 5432 yourself, after migrations have run.

Admin API:

```bash
curl http://127.0.0.1:8000/admin/keys \
  -H "Authorization: Bearer local-admin-token"
```

Grafana: http://127.0.0.1:3000 , dashboard folder **LLMGate**.

To call a real provider, set `LLMGATE_OPENAI_API_KEY` and `LLMGATE_OPENAI_BASE_URL=https://api.openai.com/v1` (and the Anthropic or Gemini variables) and remove the demo key before any shared deployment. `LLMGATE_ENVIRONMENT=production` refuses the default admin token, auth disabled, and a demo key.

## Development

```bash
pip install -e ".[dev]"
make lint
make typecheck
make test
```

Unit tests do not need Docker. `pytest -m integration` does: it starts Postgres and Redis Stack. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Configuration

Every setting is `LLMGATE_` plus the field name, uppercased. Defaults are in `src/llmgate/config.py` and `.env.example`.

| Variable | Default | Role |
| --- | --- | --- |
| `LLMGATE_ENVIRONMENT` | `development` | `production` turns on the startup guards |
| `LLMGATE_DATABASE_URL` | local asyncpg URL | Postgres |
| `LLMGATE_REDIS_URL` | `redis://localhost:6379/0` | Exact cache, semantic index, token buckets |
| `LLMGATE_RUN_MIGRATIONS` | `false` | Apply Alembic on startup. Compose sets it true |
| `LLMGATE_AUTH_ENABLED` | `true` | Require a virtual key |
| `LLMGATE_ADMIN_TOKEN` | `change-me` | Bearer token for `/admin` |
| `LLMGATE_DEMO_KEY` | empty | Seed this plaintext key if it is not already stored |
| `LLMGATE_OPENAI_API_KEY` / `LLMGATE_OPENAI_BASE_URL` | empty / api.openai.com | OpenAI adapter. Empty key means the provider is not configured |
| `LLMGATE_ANTHROPIC_API_KEY` / `LLMGATE_ANTHROPIC_BASE_URL` | empty / api.anthropic.com | Anthropic adapter |
| `LLMGATE_GEMINI_API_KEY` / `LLMGATE_GEMINI_BASE_URL` | empty / generativelanguage.googleapis.com | Gemini adapter |
| `LLMGATE_*_TIMEOUT_SECONDS` | `60` | Per-provider HTTP timeout |
| `LLMGATE_RETRY_MAX_ATTEMPTS` | `3` | Attempts per target before fallback |
| `LLMGATE_RETRY_BASE_SECONDS` / `LLMGATE_RETRY_MAX_SECONDS` | `0.2` / `2` | Equal-jitter backoff |
| `LLMGATE_CIRCUIT_FAILURE_THRESHOLD` | `5` | Retryable failures before the breaker opens |
| `LLMGATE_CIRCUIT_RECOVERY_SECONDS` | `30` | How long it stays open |
| `LLMGATE_DEFAULT_PROVIDER` | `openai` | Used when the model is not in the route table |
| `LLMGATE_ROUTES_PATH` / `LLMGATE_ROUTES_JSON` | `config/routes.json` | Fallback chains |
| `LLMGATE_CACHE_ENABLED` | `true` | Master switch |
| `LLMGATE_EXACT_CACHE_TTL_SECONDS` | `3600` | Exact entry TTL |
| `LLMGATE_SEMANTIC_CACHE_ENABLED` | `true` | Vector cache |
| `LLMGATE_SEMANTIC_CACHE_THRESHOLD` | `0.95` | Minimum cosine similarity |
| `LLMGATE_SEMANTIC_CACHE_DIM` | `128` | Must match the embedder |
| `LLMGATE_EMBEDDING_PROVIDER` | `local` | `local`, `openai`, or `gemini` |
| `LLMGATE_PII_REDACTION_ENABLED` | `true` | Redact before the provider call |
| `LLMGATE_PII_RESTORE_IN_RESPONSE` | `false` | Put original values back if the model echoed a placeholder |
| `LLMGATE_INJECTION_POLICY` | `block` | `block`, `flag`, or `off` |
| `LLMGATE_INJECTION_THRESHOLD` | `0.6` | Score that counts as a hit |
| `LLMGATE_INJECTION_CLASSIFIER` | `heuristic` | Or `package.module:Class` |
| `LLMGATE_PRICING_JSON` | empty | Override USD per 1M tokens |
| `LLMGATE_OTEL_ENABLED` / `LLMGATE_OTEL_ENDPOINT` | `false` / empty | Traces |
| `LLMGATE_LANGFUSE_*` | off | Metadata-only export |

Routes look like this:

```json
{
  "models": {
    "gpt-4o-mini": {
      "targets": [
        {"provider": "openai", "model": "gpt-4o-mini"},
        {"provider": "anthropic", "model": "claude-3-5-haiku-latest"}
      ]
    }
  }
}
```

## Benchmarks

Measured with Locust 2.48.0 on 8 December 2026 against the Compose stack on this host: 4 vCPU Intel Xeon, 15 GiB RAM, Linux 6.18. The mock sleeps 25 ms. Each run is 20 users for 30 seconds. Zero failures in every run. Full tables, hardware, and the CSVs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Run | RPS | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Mock upstream alone | 341.56 | 27 ms | 28 ms | 29 ms |
| Gateway, cache bypassed, same mock | 206.19 | 62 ms | 95 ms | 120 ms |
| Gateway, unique prompt (cache miss) | 194.20 | 70 ms | 100 ms | 120 ms |
| Gateway, repeated prompt (exact hit) | 282.69 | 38 ms | 65 ms | 93 ms |

The difference between the bypass run and the direct mock, using those percentile columns, is 35 ms at p50, 67 ms at p95, and 91 ms at p99. That is two separate runs, not a paired trace. The bypass path includes auth, the token bucket, guardrails, the upstream call, and a Postgres insert. An exact cache hit is faster than a miss (38 ms vs 70 ms at p50) and still slower than the mock alone, because the hit path still does auth, Redis, and the usage write.

## Docs

- [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) traces one request through the functions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- [SECURITY.md](SECURITY.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)

MIT License. Copyright Vikash Rajpoot.
