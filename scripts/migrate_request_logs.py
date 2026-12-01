#!/usr/bin/env python3
"""Standalone idempotent database migration script for `request_logs` ML-systems columns."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from llmops_governance.config.settings import get_settings  # noqa: E402
from llmops_governance.metrics.database import (  # noqa: E402
    DatabaseManager,
    ensure_request_logs_schema,
)


def _normalize_async_db_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("sqlite:///"):
        return url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


def _inspect_columns_sync(sync_conn: object) -> set[str]:
    inspector = inspect(sync_conn)  # type: ignore[arg-type]
    if "request_logs" not in inspector.get_table_names():
        return set()
    return {col["name"] for col in inspector.get_columns("request_logs")}


async def migrate_database(database_url: str) -> dict[str, object]:
    """Run idempotent schema migration on `request_logs` and return summary."""
    async_url = _normalize_async_db_url(database_url)
    probe_engine = create_async_engine(async_url)
    try:
        async with probe_engine.begin() as conn:
            before_cols = await conn.run_sync(_inspect_columns_sync)
    finally:
        await probe_engine.dispose()

    db = DatabaseManager(async_url)
    await db.initialize()
    try:
        assert db._engine is not None  # noqa: SLF001
        async with db._engine.begin() as conn:  # noqa: SLF001
            await ensure_request_logs_schema(conn)
            after_cols = await conn.run_sync(_inspect_columns_sync)
            row_count_res = await conn.execute(text("SELECT COUNT(*) FROM request_logs"))
            row_count = int(row_count_res.scalar() or 0)
    finally:
        await db.close()
    added = sorted(after_cols - before_cols)
    return {
        "database_url": async_url,
        "added_columns": added,
        "existing_rows_preserved": row_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently add ML-systems observability columns to request_logs"
    )
    parser.add_argument(
        "--database-url",
        default="",
        help="Target SQLAlchemy DB URL (defaults to DATABASE_URL env or configs/default.yaml)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    url = args.database_url or os.getenv("DATABASE_URL") or get_settings().database.url
    res = asyncio.run(migrate_database(url))
    sys.stdout.write(
        f"Migrated {res['database_url']} | added_columns={res['added_columns']} | "
        f"rows_preserved={res['existing_rows_preserved']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
