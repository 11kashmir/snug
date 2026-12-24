# Snug

A small, bookish roleplay frontend for long-form, literary AI roleplay. It runs locally for a single user and is built around structured prompts, visible lore and cheap requests (batch endpoints and prompt caching are first-class).

Status: early development. License: AGPL-3.0-or-later.

---

## Ground rules for this codebase

These apply to every implementation step, including the ones below.

- **Single user, local first.** No accounts, no multi-tenancy, no external infrastructure. One Python process, one SQLite file, plain files on disk.
- **Dependencies point inward.** `domain` imports nothing from the project. `assembly` imports only `domain`. Anything doing I/O (storage, providers, web) sits around them. The core must stay testable with no network and no UI.
- **Human-editable data.** Master files (characters, presets, lorebooks) are Markdown with YAML front matter. The app never writes a format a person can't read and fix in a text editor.
- **Every LLM request is logged** (tokens, latency, status) from the first request onward. Cost tracking is deferred past the first vertical slice.
- **Secrets never touch the repo or the logs.** API keys come from environment variables or a git-ignored `.env` file and are redacted anywhere they could be printed.
- **Check provider docs before coding against them.** LLM APIs change often. Before writing or changing an adapter, read the provider's current documentation for request shapes, usage fields, batch formats and limits. Do not rely on remembered API details.

---

## Stack

| Layer | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.12+ | |
| Environment | uv | `uv sync`, `uv run` |
| Web server | FastAPI + Uvicorn | Async, SSE streaming |
| HTTP client | httpx (async) | All provider calls; easy to mock with `MockTransport` |
| Validation and models | Pydantic v2 | Config, request and result types |
| Runtime data | SQLite | Chats, jobs, request log. Accessed off the event loop (aiosqlite or a thread executor) |
| Background work | SQLite job table + asyncio worker | Runs inside the FastAPI process. See "Why no Celery" |
| Pages (later) | Jinja2 + htmx | Server-rendered; no frontend framework |
| Editor (later) | CodeMirror 6 | |
| Lint and format | Ruff | |
| Tests | pytest + pytest-asyncio | |

## Repository layout

The tree shows the full intended structure. Folders marked **[S0]** and **[S1]** are created by the steps in this README; the rest come later.

```
snug/
├── README.md
├── LICENSE
├── pyproject.toml
├── .env.example                [S0]  documented env vars, no real values
├── docs/
│   └── formats/                      specs for definitions, presets, lorebooks, story memory
├── src/snug/
│   ├── domain/                       what things ARE: pure data types, no I/O
│   ├── library/                      master files on disk: load, validate, save
│   ├── assembly/                     building the prompt: pure functions
│   ├── chat/                         what HAPPENS in a chat: new chat, send turn, edits
│   ├── providers/              [S1]  LLM APIs, capability flags, usage log
│   ├── jobs/                   [S1]  job queue, worker, batch polling
│   ├── storage/                [S1]  SQLite connection, schema, migrations
│   ├── web/
│   │   ├── app.py              [S0]  FastAPI app factory, lifespan
│   │   └── routes/             [S1]  dev API for requests and jobs
│   ├── summarisers/                  background story-memory jobs
│   ├── defaults/                     shipped presets and prompts
│   ├── config.py               [S0]  settings: data dir, env, provider config path
│   └── cli.py                  [S0]  `snug serve`, `snug init`
└── tests/                      [S0]  mirrors src/snug/
```

User data lives **outside** the repo, in a data directory (default `~/Snug`, override with `SNUG_DATA_DIR`):

```
~/Snug/
├── library/            characters, personas, settings, presets, lorebooks
├── providers.yaml      provider endpoints, models and prices (created by `snug init`)
└── snug.db             chats, jobs, request log
```

---

## Step 0: Bootstrap the repo

Set up an empty, working project that the following steps build on.

1. `pyproject.toml` with a `src/` layout, the package `snug`, a `snug` console script, and dev dependencies (pytest, pytest-asyncio, ruff). License field set to AGPL-3.0-or-later.
2. `LICENSE` with the AGPL-3.0 text, `.gitignore` covering virtualenvs, caches, `.env` and any local data.
3. `config.py`: a Pydantic settings object reading `SNUG_DATA_DIR`, log level, and the path to `providers.yaml`. API keys are read from environment variables named in `providers.yaml`, never stored in it.
4. `web/app.py`: an app factory with a lifespan hook (the job worker will start and stop here in step 1) and a `GET /health` endpoint.
5. `cli.py`:
    - `snug init` creates the data directory, an empty `snug.db`, and a commented `providers.yaml` template.
    - `snug serve` runs Uvicorn bound to `127.0.0.1` by default, with a `--host` option for reaching it from a phone on the home network.
6. Ruff config and an empty test suite that runs.

**Done when:** `uv run snug init` creates the data directory, `uv run snug serve` answers on `/health`, and `uv run pytest` and `uv run ruff check` pass.

---

## Step 1: Provider requests and the job queue

### Goal

Send a ready-made prompt to a real LLM provider, either live (streamed) or through a batch endpoint at reduced price, and get the result back with its token usage recorded. Batch jobs must survive an app restart.

### In scope

- A provider-neutral request and result model.
- Provider adapters: OpenAI-compatible, native Anthropic, and a mock.
- Live streaming and non-streaming calls.
- Batch submit, poll, collect and cancel.
- A persistent job queue with an asyncio worker.
- A request log with token usage.
- A small dev HTTP API to exercise all of the above.

### Out of scope

Prompt assembly, chats, presets, lorebooks, summarisers and any UI. This step takes a list of messages that is already built and sends it. Nothing here knows what a character is.

### Request and result model

**Request** (provider-neutral):

- target: provider endpoint name and model id
- system text (optional) and an ordered list of messages, each with a role (`user` or `assistant`) and text content
- generation parameters: max output tokens, temperature, top_p, stop sequences; each optional
- cache hints (optional): positions in the prompt where a cache breakpoint should go. Adapters that support caching translate them; adapters that don't ignore them
- metadata: purpose (`turn`, `summary`, `test`, free text) and an optional external reference such as a chat id. Stored in the log, never sent to the provider

**Result:**

- output text and finish reason (normalised: `stop`, `length`, `filtered`, `error`, `other`, with the raw provider value kept)
- usage: input tokens, output tokens, cache read tokens, cache write tokens (zero when not reported)
- provider request id, latency, mode (`live` or `batch`)

### Providers

Each provider endpoint declares **capabilities**: streaming, batch, prompt caching, and the cache TTLs it offers. Higher layers check capabilities instead of the provider's name.

1. **OpenAI-compatible adapter.** One adapter, configured per endpoint (base URL, API key env var, extra headers). Built for OpenRouter first, which is the main inference source; the same adapter should also cover DeepSeek, Moonshot (Kimi) and Gemini's OpenAI-compatible endpoint. Batch support is enabled per endpoint only after checking that provider's docs; the batch flow differs between providers (some use uploaded JSONL files, some don't), so keep the batch part behind its own small interface the adapter can vary.
2. **Anthropic adapter.** Native Messages API: streaming, cache breakpoints, and the Message Batches API.
3. **Mock adapter.** Deterministic and free. Streams canned text with a configurable delay and supports batch with a configurable completion time, including failure and expiry cases. Used by the test suite and later for UI work without spending money.

**`providers.yaml`** (in the data directory, edited by hand) lists endpoints and their models. Live and batch access to a provider are separate endpoint entries, each with its own base URL, models and capabilities, so nothing assumes a live endpoint and a batch endpoint behave alike. Prices are not tracked yet.

### Operations each adapter offers

| Operation | Purpose |
| --- | --- |
| stream | Live call; yields text chunks, then a final result with usage |
| complete | Live call without streaming; returns the result |
| submit_batch | Sends one or more requests as a provider batch; returns the provider batch id |
| poll_batch | Returns the batch status and per-request progress |
| fetch_batch_results | Returns a result or error for each request in a finished batch |
| cancel_batch | Asks the provider to cancel a batch. OpenRouter can only cancel OpenAI and Google Vertex batches, and only for enabled organizations; otherwise its adapter raises "not supported". Cancelling a single job marks it `cancelled` locally and discards any result that arrives later |

Adapters that lack batch support raise a clear "not supported" error from the batch operations.

### Job queue

A `jobs` table in SQLite. One job holds one request.

- **States:** `queued` → `submitted` → `completed`, plus `failed`, `cancelled` and `expired`. `completed` means the result is stored.
- **Fields:** id, created and updated timestamps, provider endpoint, model, serialized request, state, provider batch id, provider custom id, result (or error), attempts, purpose and external reference.
- **Grouping:** on each tick the worker gathers queued jobs per provider endpoint **and model** and submits them together as one provider batch (OpenRouter allows one model and one API shape per batch). If a submit fails for a temporary reason, or because the account is out of credits, the jobs stay `queued` and are retried with backoff. A manual "flush" submits queued jobs immediately.
- **Worker:** an asyncio task started in the FastAPI lifespan. On startup it resumes polling every `submitted` batch. Poll interval is configurable (default 60 seconds) with backoff on errors.
- **Safe collection:** results are written to the job rows in the same transaction that changes their state, so a crash mid-collection never loses or duplicates a result.
- **Completion signal:** when a job reaches a final state, the worker publishes an in-process event. Nothing consumes it yet besides logging; later steps hook notifications and chat updates onto it.

### Live call behaviour

- Retries with exponential backoff on rate limits and transient server errors (429, 5xx, connection errors), only before the first streamed token arrives. No retry on authentication or validation errors.
- Configurable timeouts for connect and for silence between streamed chunks.
- Cancelling the client connection cancels the upstream request.

### Errors

Provider errors are mapped to a small set of types: authentication, rate limited, invalid request, content filtered, provider unavailable, timeout, unknown. Each keeps the provider's original message and status for debugging. API keys are redacted from every error and log line.

### Request log

A `request_log` table with one row per provider call, live or batch: timestamp, provider endpoint, model, mode, purpose, external reference, all token counts, latency, final status, and error type if any. Batch rows are written when results are collected.

### Dev HTTP API

For testing this step without a UI. Bound to localhost like the rest of the app.

| Method and path | Does |
| --- | --- |
| `POST /api/requests/live` | Runs a live request and returns a server-sent event stream: text chunks, then a final event with usage |
| `POST /api/requests/batch` | Queues a request as a batch job; returns the job id |
| `GET /api/jobs` | Lists jobs, filterable by state |
| `GET /api/jobs/{id}` | One job, with its result or error |
| `POST /api/jobs/flush` | Submits all queued jobs now |
| `POST /api/jobs/{id}/cancel` | Cancels a queued or submitted job |
| `GET /api/providers` | Configured endpoints, models and capabilities (no keys) |
| `GET /api/usage` | Totals of tokens, by provider, model, mode and purpose |

### Tests

- **Adapters:** against fake HTTP responses (httpx `MockTransport`), covering stream parsing, usage parsing including cache tokens, batch submit/poll/fetch, and error mapping. Base the fixtures on response examples from current provider docs.
- **Job queue:** with the mock adapter. Queue, flush, poll, collect; restart the worker while batches are `submitted` and check they are still collected; expiry and partial failure inside a batch; cancellation.
- **Live smoke tests:** one per real provider, skipped unless an env var such as `SNUG_LIVE_TESTS=1` is set, using a tiny prompt and a very low max-tokens limit.

### Done when

- [ ] A live request to at least one real provider streams text through `POST /api/requests/live` and logs usage.
- [ ] A batch request to at least one real provider is queued, submitted, collected and logged.
- [ ] Stopping the app while a batch is in flight, then starting it again, still collects the result.
- [ ] The mock adapter can stand in for every provider operation.
- [ ] `GET /api/usage` shows correct totals for the test requests.
- [ ] The full test suite passes with no network access.

### Implementation notes

- Keep adapters thin. They translate between the neutral model and one provider's API, and nothing more.
- Before each adapter, check the provider's current docs for: request and response shapes, usage field names (especially cache tokens), batch format, size limits, result retention time, and whether caching discounts apply inside batches. Write down anything surprising in a comment next to the adapter.
- Treat provider capabilities as configuration where possible, so supporting a new OpenAI-compatible endpoint means editing `providers.yaml`, not code.
