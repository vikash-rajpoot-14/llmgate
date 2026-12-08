# Contributing

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Docker is required for the integration tests (`pytest -m integration`). They start Postgres 16 and Redis Stack with testcontainers. Unit tests use sqlite and in-memory Redis fakes:

```bash
make test-unit
make lint
make typecheck
```

`make test` runs both. Coverage is measured on `src/llmgate` and fails under 80%.

## Style

- Python 3.12, full annotations, `mypy --strict` on `src`.
- Ruff formats and lints. Line length is 120.
- Conventional commits: `feat`, `fix`, `test`, `docs`, `build`, `ci`, `chore`.

## Tests

Provider tests use `respx` so they do not call OpenAI, Anthropic, or Gemini. If you add a behavior, add a unit test that fails without it. Do not put made-up latency or throughput numbers in the README. Update `docs/BENCHMARKS.md` only from a Locust CSV you just produced, and keep that CSV.

## Local stack

```bash
docker compose up --build
```

The demo key and admin token in `docker-compose.yml` are local defaults. Do not reuse them anywhere else.
