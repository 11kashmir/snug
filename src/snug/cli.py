"""Command line entry point: ``snug init`` and ``snug serve``."""

import argparse
import asyncio
from collections.abc import Sequence

import uvicorn

from snug.config import Settings, get_settings
from snug.storage.db import migrate, open_db

PROVIDERS_TEMPLATE = """\
# Snug provider endpoints. Edit by hand.
#
# API keys are NOT stored here: `api_key_env` names the environment variable
# (set in your shell or in a git-ignored .env) that holds the key.
#
# Live and batch access to a provider are separate endpoints, each listed on
# its own with its own base URL and models.
#
# providers:
#   openrouter:
#     kind: openai_compatible
#     base_url: https://openrouter.ai/api/v1
#     api_key_env: OPENROUTER_API_KEY
#     models:
#       - example/model-id
#     capabilities:
#       streaming: true
#   openrouter-batch:
#     kind: openai_compatible
#     base_url: https://openrouter.ai/api/v1
#     api_key_env: OPENROUTER_API_KEY
#     models:
#       - example/model-id
#     capabilities:
#       batch: true
providers: {}
"""


async def _migrate_db(settings: Settings) -> int:
    db = await open_db(settings.db_path)
    try:
        return await migrate(db)
    finally:
        await db.close()


def init(settings: Settings) -> None:
    data_dir = settings.data_dir.expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    settings.library_dir.mkdir(exist_ok=True)

    version = asyncio.run(_migrate_db(settings))
    print(f"database at schema version {version}")

    providers = settings.providers_file
    if providers.exists():
        print(f"kept existing {providers}")
    else:
        providers.parent.mkdir(parents=True, exist_ok=True)
        providers.write_text(PROVIDERS_TEMPLATE)
        print(f"wrote {providers}")
    print(f"data directory ready: {data_dir}")


def serve(settings: Settings, host: str, port: int) -> None:
    uvicorn.run(
        "snug.web.app:create_app",
        factory=True,
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="snug")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the data directory, database and providers.yaml")

    serve_p = sub.add_parser("serve", help="run the web app")
    serve_p.add_argument(
        "--host", default="127.0.0.1", help="bind address (use 0.0.0.0 to reach it from a phone)"
    )
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "init":
        init(settings)
    else:
        serve(settings, args.host, args.port)


if __name__ == "__main__":
    main()
