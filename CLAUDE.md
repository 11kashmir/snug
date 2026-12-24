# Snug

A local, single-user frontend for literary AI roleplay. The build plan is in `docs/plan.md`.

## Ground rules for this codebase

These apply to every implementation step.

- **Single user, local first.** No accounts, no multi-tenancy, no external infrastructure. One Python process, one SQLite file, plain files on disk.
- **Dependencies point inward.** `domain` imports nothing from the project. `assembly` imports only `domain`. Anything doing I/O (storage, providers, web) sits around them. The core must stay testable with no network and no UI.
- **Human-editable data.** Master files (characters, presets, lorebooks) are Markdown with YAML front matter. The app never writes a format a person can't read and fix in a text editor.
- **Every LLM request is logged** (tokens, latency, status) from the first request onward. Cost tracking is deferred past the first vertical slice.
- **Secrets never touch the repo or the logs.** API keys come from environment variables or a git-ignored `.env` file and are redacted anywhere they could be printed.
- **Check provider docs before coding against them.** LLM APIs change often. Before writing or changing an adapter, read the provider's current documentation for request shapes, usage fields, batch formats and limits. Do not rely on remembered API details.

## Commands

```sh
uv run pytest
uv run ruff check
uv run ruff format
```
