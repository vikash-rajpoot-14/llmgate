# Architecture

LLMGate is a single FastAPI process. It accepts the OpenAI HTTP schema, applies governance, and forwards the call to one of three provider adapters.

```mermaid
flowchart LR
  client[Client]
  gate[FastAPI gateway]
  guard[Guardrails]
  auth[Keys, budgets, token buckets]
  cache[Exact and semantic cache]
  route[Router]
  oa[OpenAI adapter]
  an[Anthropic adapter]
  ge[Gemini adapter]
  redis[(Redis Stack)]
  pg[(Postgres)]
  prom[Prometheus]

  client --> gate
  gate --> guard
  gate --> auth
  gate --> cache
  cache --> redis
  auth --> redis
  gate --> route
  route --> oa
  route --> an
  route --> ge
  gate --> pg
  gate --> prom
```

## Request path

`POST /v1/chat/completions` does the following, in order:

1. Assigns a request id (`X-Request-Id`, or a generated one).
2. Parses the JSON body into the OpenAI chat shape. Extra fields are kept and forwarded to the OpenAI adapter.
3. Authenticates the bearer token when `LLMGATE_AUTH_ENABLED` is true. The stored value is the SHA-256 of the key.
4. Checks the key's model allowlist and its 30-day USD budget.
5. Runs the prompt-injection classifier on the original message text.
6. Charges the Redis token buckets: one request against RPM, and a character-based estimate of the prompt against TPM.
7. Redacts PII in a copy of the messages. The cache key is the hash of the original request, so two different emails do not collide.
8. Looks up the exact cache, then the semantic cache when the request is eligible.
9. On a miss, the router tries each configured target. Each target has its own timeout, retry budget, and circuit breaker. A retryable failure (timeout, 429, 5xx) moves to the next target. A 400 or 422 does not, because the request itself is invalid.
10. Optionally restores redacted placeholders in the assistant text.
11. Stores the OpenAI-shaped response, writes a usage row, and adds the estimated cost to the key's spend. Cache hits record usage with a cost of zero and do not add to the budget.
12. Returns the response with `X-LLMGate-Cache` and `X-LLMGate-Provider`.

Streaming uses the same path. The gateway reads the first upstream event before it sends response headers, so a total provider failure is still a JSON error. Later events are translated to OpenAI SSE chunks. When PII restore is on, the stream is buffered, restored, and then replayed, because a placeholder can be split across chunks.

`POST /v1/embeddings` follows the same auth, rate limit, and exact-cache path. It does not use the semantic cache and it does not run the injection classifier. Embedding text is redacted before it leaves the process.

## Providers

| Adapter | Upstream | What is normalized |
| --- | --- | --- |
| `openai` | `/v1/chat/completions`, `/v1/embeddings` | Already OpenAI-shaped. The public model name and `chatcmpl-{request_id}` are rewritten onto the payload. Streaming is passed through, with `stream_options.include_usage` set. |
| `anthropic` | `POST /v1/messages` | System messages become the Anthropic `system` field. Text blocks become `choices[].message.content`. `end_turn` maps to `stop`. Tool-use blocks are JSON-encoded into the text. |
| `gemini` | `:generateContent`, `:streamGenerateContent`, `:batchEmbedContents` | `user` / `model` contents and `systemInstruction`. `STOP` maps to `stop`. |

Unknown public model names go to `LLMGATE_DEFAULT_PROVIDER` under the same model id. Known names and fallback chains live in `config/routes.json`, or in `LLMGATE_ROUTES_JSON` when that variable is set.

Retries use equal jitter: half of the exponential delay, plus a random half. The circuit breaker is in-process. It opens after `LLMGATE_CIRCUIT_FAILURE_THRESHOLD` retryable failures, waits `LLMGATE_CIRCUIT_RECOVERY_SECONDS`, then allows `LLMGATE_CIRCUIT_HALF_OPEN_MAX` trial calls. It is not shared across workers.

## Cache

The exact key is `sha256` of the canonical JSON for model, messages, sampling parameters, tools, and `n`. The `stream` flag is not part of the key, so a streaming client can reuse a stored completion. Requests with `temperature > 0` and no `seed`, or with `n` other than 1, are not cached. `X-LLMGate-Cache: bypass` skips both lookup and store.

The semantic index is a Redis Stack HNSW index of float32 vectors, cosine distance. Redis reports distance as `1 - cosine_similarity`. A hit requires that distance to be at most `1 - LLMGATE_SEMANTIC_CACHE_THRESHOLD`. The default embedder is a deterministic feature hash (`LLMGATE_EMBEDDING_PROVIDER=local`). It is not a neural model. Set the provider to `openai` or `gemini` and set `LLMGATE_SEMANTIC_CACHE_DIM` to that model's dimension when you want real embeddings. If `FT.CREATE` is unavailable, semantic cache turns itself off and exact cache keeps working. `/readyz` reports that state.

## Data

Postgres holds `api_keys` and `usage_records`. Alembic revision `0001` creates both. Virtual keys store only a SHA-256 hash and a short prefix. The plaintext is returned once, by the admin API or the CLI.

The USD budget is a 30-day window on the key row. The gateway rejects a call when `spent_usd` is already at the budget. The cost of the call is added after the provider responds, so a single in-flight request can finish slightly over the cap.

Prices come from `llmgate.pricing`. They are operator-maintained list-price estimates, not invoices. Override them with `LLMGATE_PRICING_JSON`.

## Observability

- JSON logs via structlog. The access log records method, path, status, latency, model, token counts, cache status, and key prefix. Prompt text is not logged.
- Prometheus metrics on `/metrics`, backed by a process-local registry.
- OpenTelemetry FastAPI instrumentation when `LLMGATE_OTEL_ENABLED=true`. Spans are exported only if `LLMGATE_OTEL_ENDPOINT` is set.
- Langfuse ingestion of trace and generation metadata when both keys are set. Prompt and completion text are not included.

`/healthz` only checks that the process is up. `/readyz` pings Redis and runs `SELECT 1` against Postgres.
