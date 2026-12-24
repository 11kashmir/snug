# Snug

A small, bookish roleplay frontend for long-form, literary AI roleplay. It runs locally for a single user and is built around structured prompts, visible lore and cheap requests (batch endpoints and prompt caching are first-class).

Status: early development. License: AGPL-3.0-or-later.

## Running it

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync                    # install
uv run snug init           # create ~/Snug, then edit ~/Snug/providers.yaml
uv run snug serve          # http://127.0.0.1:8000
```

API keys go in a git-ignored `.env` file; see `.env.example`.

## Development

```sh
uv run pytest              # no network, no cost
uv run ruff check
uv run ruff format

# Smoke tests: real requests to real providers. They spend money.
SNUG_LIVE_TESTS=1 uv run pytest tests/live -v
```

The build plan is in [`docs/plan.md`](docs/plan.md), and the ground rules for the codebase are in [`CLAUDE.md`](CLAUDE.md).
