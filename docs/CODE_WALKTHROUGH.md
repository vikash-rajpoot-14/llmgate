# Code walkthrough

This is one non-streaming chat call, traced in the order the code runs. The example is:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer lg_demo_local_dev_key" \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-chat","messages":[{"role":"user","content":"ping once"}],"temperature":0}'
```

`mock-chat` is routed to the OpenAI adapter. In Compose that adapter's base URL is the mock upstream.

## 1. Process startup

`uvicorn llmgate.main:app` imports `main.py`, which calls `create_app` in `api/app.py`.

On startup the lifespan in `create_app`:

1. `db.migrate.upgrade_database_async` when `LLMGATE_RUN_MIGRATIONS` is true. That applies `alembic/versions/0001_initial.py`.
2. `context.build_context`, which builds the HTTP client, the three providers, `routing.table.load_route_table`, the circuit-breaker registry, both caches, and `GatewayService`.
3. `SemanticCache.setup` (`cache/semantic.py`), which runs `FT.CREATE` or gives up if Redis has no vector search.
4. Seeds `LLMGATE_DEMO_KEY` through `KeyService.create` if that hash is not already stored.

## 2. The HTTP request enters

`api/middleware.py` `RequestContextMiddleware` runs first. It keeps a client `X-Request-Id` only when `valid_request_id` accepts it, otherwise it generates one. That id is stored on the ASGI scope and copied onto the response.

`api/routes.py` `chat_completions` reads the JSON body and the bearer token, then calls `GatewayService.chat`. The route itself does not contain the pipeline. The numbered steps below are the body of `chat` in `services/gateway.py`.

## 3. Validate

`_parse_chat` builds a `schemas.ChatCompletionRequest`. A missing `model` or `messages` raises `InvalidRequestError`. Extra JSON fields stay on the raw dict so the OpenAI adapter can forward them.

## 4. Authenticate, allowlist, budget

`GatewayService._authorize`:

- If auth is off, it returns None and the rest of the key checks are skipped.
- `KeyService.authenticate` hashes the bearer token with `hash_api_key` and loads `db.models.ApiKey`.
- `model_allowed` checks `models_csv`. Empty means every model.
- `BudgetService.ensure_within_budget` reloads the row, rolls the 30-day window in `_reset_if_due` when it is due, and raises `BudgetExceededError` when `spent_usd` is already at `budget_usd`. A null budget is unlimited. Postgres locks the row. The charge happens later, so one in-flight call can finish slightly over the cap.

## 5. Prompt injection

`messages_text` in `normalize.py` joins the original messages. `InjectionGuard.inspect` in `guardrails/injection.py` runs the classifier on that text. The default `HeuristicInjectionClassifier` keeps the highest rule weight, not the sum. Policy `block` raises `InjectionBlockedError` here. Policy `flag` sets a header and continues. Policy `off` skips the work.

## 6. Rate limit

`estimate_tokens` is about four characters per token. `_limit` calls `RateLimiter.consume`.

`auth/rate_limit.py` runs `TOKEN_BUCKET_LUA` twice: once for RPM with cost 1, once for TPM with the prompt estimate. The refill rate is `capacity / 60000` tokens per millisecond, so the bucket refills smoothly across the minute. A short bucket raises `RateLimitError`. Redis failing raises `GatewayUnavailable` rather than serving the call with no limit.

Completion tokens are not known yet. They are charged after the provider responds, with `force=1`, which drains the bucket but does not 429 a call that already happened.

## 7. PII redaction

`PiiRedactor.redact_messages` copies the messages and replaces matches with `[EMAIL_1]`, `[CARD_1]`, and the other placeholders. Card spans must pass `luhn_ok`. Aadhaar spans must pass `verhoeff_ok`. The placeholder map is kept for an optional restore. The original body is what gets hashed for the cache, so two different emails do not collide.

## 8. Cache lookup

`cache_eligibility` returns `use` for this example because temperature is 0. `fingerprint` hashes the canonical JSON of model, messages, and sampling params. `stream` is not in the hash.

`_read_cache` calls `ExactCache.get` first. The Redis key is `{prefix}:exact:{sha256}`. On a hit the gateway skips the provider, records cost 0, and returns the stored JSON.

On an exact miss it calls `SemanticCache.get` unless the request has tools. That embeds the prompt, runs `FT.SEARCH` for the nearest neighbor of this model, and keeps the hit only when Redis cosine distance is at most `1 - threshold`. The default threshold is 0.95, so the distance must be 0.05 or smaller. The default embedder is `LocalEmbedder`, a feature hash, not a neural model.

## 9. Provider call

Still a miss. The messages sent upstream are the redacted copy. `Router.complete` in `routing/router.py` asks `RouteTable.resolve` for `mock-chat`, which is one OpenAI target.

For each target:

- Skip it when the provider has no API key (`configured` is false).
- `CircuitBreaker.before_call` fails fast when the breaker is open and the recovery window has not elapsed. After the window it moves to half-open and allows a limited number of trial calls.
- `_retry` calls the provider. A retryable error (timeout, 429, 5xx) sleeps `backoff_seconds` and tries again, up to `retry_max_attempts`. The sleep is equal jitter: half the exponential delay, plus a random half, capped by `retry_max_seconds`.
- A 400 or 422 is not retried and does not fall through to the next provider. The prompt is bad everywhere.
- When retries are exhausted, the next target in the chain is the fallback. `AllProvidersFailed` is what you get when the chain is done.

`OpenAIProvider.complete` POSTs `/v1/chat/completions`. In Compose that host is the mock. The response is already OpenAI-shaped. The adapter rewrites `model` and `id`.

Anthropic and Gemini are not on this path. Their `stream` methods are where the SSE translation lives: Anthropic `content_block_delta` becomes an OpenAI content chunk, and each Gemini SSE event's text is one new delta.

## 10. Restore, store, account

If restore is on, `restore_payload` puts the original PII back into `choices[0].message.content`.

`usage_cost` in `pricing.py` turns token counts into USD from the static table. `mock-chat` is priced at zero. Unknown models use the $1 / $2 per million fallback.

`ExactCache.set` and, when there are no tools, `SemanticCache.set` store the answer.

`_finish` then:

- increments Prometheus request, latency, token, and cost series
- inserts a `UsageRecord`
- calls `BudgetService.charge` only when cost is above zero
- best-effort `LangfuseClient.record` with metadata only
- logs model, tokens, cache status, and the key prefix

A database error while writing the ledger is logged. The client still gets the completion, because the provider call already succeeded.

The response headers include `X-Request-Id`, `X-LLMGate-Cache: miss` on this first call, and `X-LLMGate-Provider: openai`.

## 11. The same call again

The second identical curl hits `ExactCache.get`. The provider is not called. `_finish` still writes a usage row, with `cost_usd` of 0, and the header is `X-LLMGate-Cache: hit`.

## Streaming, in one paragraph

`chat` still does steps 3 through 8. It then calls `Router.stream` and ` _prime`, which pulls the first chunk before any response headers go out, so a total failure is still a JSON error. `OpenAIProvider.stream` forwards SSE and asks for usage with `stream_options.include_usage`. If PII restore is on, `_buffered_stream` waits for the full answer, restores, and replays it, because a placeholder can be split across chunks.

## Where to read next

| Question | Function |
| --- | --- |
| Why was this model sent to OpenAI? | `RouteTable.resolve` |
| Why did we retry? | `Router._retry` and `backoff_seconds` |
| Why did we stop calling a provider? | `CircuitBreaker.before_call` |
| Why was this a cache hit? | `fingerprint` or `SemanticCache.get` |
| Why was the card number left in the prompt? | `luhn_ok` returned false |
| Why was the key rejected? | `KeyService.authenticate`, `model_allowed`, or `BudgetService.ensure_within_budget` |
| Where is the dollar amount? | `usage_cost` and `UsageService.record` |
