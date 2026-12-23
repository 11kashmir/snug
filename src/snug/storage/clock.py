"""Timestamps stored in SQLite: ISO 8601 UTC text, sortable as plain strings."""

from datetime import UTC, datetime


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
