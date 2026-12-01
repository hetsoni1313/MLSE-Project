"""Async database manager supporting PostgreSQL and SQLite with schema migrations."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, cast

from sqlalchemy import Connection, inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from llmops_governance.logging.setup import get_logger

logger = get_logger(__name__)

# Columns added over time to `request_logs` mapped to SQL column definitions.
_REQUEST_LOG_MIGRATION_COLUMNS: dict[str, str] = {
    "n_prompt_tokens": "INTEGER",
    "n_output_tokens": "INTEGER",
    "total_ms": "FLOAT",
    "ttft_ms": "FLOAT",
    "tpot_ms": "FLOAT",
    "model_bytes": "BIGINT",
    "bandwidth_gbps": "FLOAT",
    "achieved_mbu": "FLOAT",
    "backend": "VARCHAR(32)",
    "decoding_strategy": "VARCHAR(32)",
    "decoding_params": "TEXT",
}


def _apply_request_log_migrations_sync(sync_conn: object) -> list[str]:
    """Add missing columns to `request_logs` on pre-existing databases."""
    conn = cast("Connection", sync_conn)
    inspector = inspect(conn)
    if "request_logs" not in inspector.get_table_names():
        return []
    existing = {col["name"] for col in inspector.get_columns("request_logs")}
    added: list[str] = []
    for col_name, col_sql_type in _REQUEST_LOG_MIGRATION_COLUMNS.items():
        if col_name not in existing:
            conn.execute(text(f"ALTER TABLE request_logs ADD COLUMN {col_name} {col_sql_type}"))
            added.append(col_name)
    return added


async def ensure_request_logs_schema(conn: AsyncConnection) -> list[str]:
    """Run idempotent schema migration on `request_logs`."""
    return await conn.run_sync(_apply_request_log_migrations_sync)


class DatabaseManager:
    """Manages async database connections with auto-detection of backend."""

    def __init__(self, url: str | None = None) -> None:
        self._url: str = url or os.getenv("DATABASE_URL") or "sqlite+aiosqlite:///./data/llmops.db"
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def is_sqlite(self) -> bool:
        return "sqlite" in self._url

    async def initialize(self) -> None:
        """Create engine, session factory, tables, and apply idempotent column migrations."""
        connect_args: dict[str, Any] = {}
        pool_kwargs: dict[str, Any] = {}

        if self.is_sqlite:
            connect_args = {"check_same_thread": False}
            pool_kwargs = {"pool_pre_ping": True}
            db_path = self._url.split("///")[-1] if "///" in self._url else ""
            if db_path and db_path != ":memory:":
                os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        else:
            pool_kwargs = {
                "pool_size": 5,
                "max_overflow": 10,
                "pool_pre_ping": True,
            }

        self._engine = create_async_engine(
            self._url,
            echo=False,
            connect_args=connect_args,
            **pool_kwargs,
        )
        self._session_factory = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        from llmops_governance.metrics.models import Base

        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            added = await ensure_request_logs_schema(conn)
            if added:
                logger.info("database_columns_migrated", table="request_logs", added=added)

        logger.info("database_initialized", url=self._url.split("@")[-1])

    async def close(self) -> None:
        """Close the database engine."""
        if self._engine:
            await self._engine.dispose()
            logger.info("database_closed")

    @asynccontextmanager
    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Provide a transactional async session scope."""
        if self._session_factory is None:
            await self.initialize()
        assert self._session_factory is not None

        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    @property
    def engine(self) -> AsyncEngine | None:
        return self._engine


_db_manager: DatabaseManager | None = None


def get_db_manager(url: str | None = None) -> DatabaseManager:
    """Get or create the database manager singleton."""
    global _db_manager  # noqa: PLW0603
    if _db_manager is None:
        _db_manager = DatabaseManager(url)
    return _db_manager


async def reset_db_manager() -> None:
    """Reset the database manager (for testing)."""
    global _db_manager  # noqa: PLW0603
    if _db_manager:
        await _db_manager.close()
    _db_manager = None
