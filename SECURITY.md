# Security

## Reporting

Report vulnerabilities privately to the repository owner. Please do not open a public issue with exploit detail.

## Keys and tokens

Virtual API keys are shown once. Postgres stores SHA-256(key) and a short prefix, not the secret. Comparison of the admin token hashes both sides before `hmac.compare_digest`, so a length mismatch does not raise.

`LLMGATE_ADMIN_TOKEN` protects `/admin/*`. The default `change-me` is refused when `LLMGATE_ENVIRONMENT=production`. Production also refuses `LLMGATE_AUTH_ENABLED=false` and a non-empty `LLMGATE_DEMO_KEY`.

The Compose file ships `LLMGATE_ADMIN_TOKEN=local-admin-token` and `LLMGATE_DEMO_KEY=lg_demo_local_dev_key` so the stack runs without a signup step. Those values are for a laptop. Replace them before any shared or public deployment.

## Data leaving the process

- Provider adapters send the redacted prompt to the configured base URL. Base URLs come from configuration, not from the request, so a caller cannot aim the gateway at an arbitrary host.
- Structured logs record model, token counts, latency, cache status, and key prefix. They do not record message text.
- The optional Langfuse export sends model, token counts, cost, cache status, and key prefix. It does not send prompts or completions.
- `/metrics` is unauthenticated. Do not publish it on a public interface. Prometheus in Compose scrapes it on the Docker network.

## Guardrails

PII redaction is syntactic. It covers emails, Luhn-valid card numbers, Verhoeff-valid 12-digit Aadhaar numbers, Indian PAN, US SSN-shaped numbers, common phone groupings, and IPv4 addresses. It will miss novel formats and it will sometimes match a string that is not PII. Restoration is off by default. When it is on, placeholders the model echoes are replaced with the original values in the response only.

Prompt injection uses a small set of heuristics plus any classifier loaded from `LLMGATE_INJECTION_CLASSIFIER` (`module:Class`). The default policy is `block`. Heuristics are not a model-based detector. A paraphrased attack can pass, and a quote of an attack in a legitimate prompt can be blocked. `flag` lets the request through and sets `X-LLMGate-Injection: flagged`.

## Rate limits and budgets

RPM and TPM are Redis token buckets. If Redis cannot run the script, the gateway returns 503 rather than serving the request with no limit. A cache hit still consumes RPM and TPM. It does not add to the USD budget, because the provider was not called.

The budget check happens before the provider call and the charge happens after. One request that starts under the cap can finish over it.

## Dependencies and images

The gateway image runs as uid 10001 and does not ship provider credentials. Supply keys with the environment at runtime. The mock upstream is a local fake. Do not point a production base URL at it.
