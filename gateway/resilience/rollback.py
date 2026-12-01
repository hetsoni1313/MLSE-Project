"""Automatic rollback monitor — evaluates local model performance and triggers rollback.

Runs as a background async task, periodically checking recent request metrics
against configured thresholds (accuracy, error rate, total latency, and
separated TTFT / TPOT SLOs). Triggers routing rollback to 100% baseline when
performance degrades.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from llmops_governance.context_scaling import classify_prompt_bucket
from llmops_governance.logging.setup import get_logger
from llmops_governance.metrics.repository import (
    RequestLogRepository,
    RollbackRepository,
)

if TYPE_CHECKING:
    from gateway.routing.engine import RoutingEngine
    from llmops_governance.metrics.database import DatabaseManager

logger = get_logger(__name__)

# Constants
_MIN_SAMPLE_THRESHOLD = 10
_P95_PERCENTILE = 0.95


def _is_real_number(val: object) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool)


def _extract_prompt_tokens(row: object) -> int:
    n_prompt = getattr(row, "n_prompt_tokens", None)
    if _is_real_number(n_prompt):
        return int(n_prompt)  # type: ignore[arg-type]
    in_tok = getattr(row, "input_tokens", None)
    if _is_real_number(in_tok):
        return int(in_tok)  # type: ignore[arg-type]
    return 0


class RollbackMonitor:
    """Background monitor that evaluates local model performance.

    Checks rollback conditions:
    1. Accuracy below threshold (requires sufficient ground-truth labels)
    2. Error rate above threshold
    3. p95 TTFT above threshold (prefill SLO, when configured and logged)
    4. p95 TPOT above threshold (context-aware bucket SLOs when configured, else flat TPOT SLO)
    5. p95 total latency above threshold (backward-compatible total SLO)
    """

    def __init__(
        self,
        routing_engine: RoutingEngine,
        db_manager: DatabaseManager,
        *,
        evaluation_window: int = 100,
        min_labelled_samples: int = 30,
        min_accuracy: float = 0.85,
        max_error_rate: float = 0.05,
        max_p95_latency_ms: float = 5000.0,
        max_p95_ttft_ms: float | None = None,
        max_p95_tpot_ms: float | None = None,
        context_buckets: dict[str, dict[str, float | int | None]] | None = None,
        check_interval_seconds: int = 30,
    ) -> None:
        self._routing = routing_engine
        self._db = db_manager
        self._window = evaluation_window
        self._min_labelled = min_labelled_samples
        self._min_accuracy = min_accuracy
        self._max_error_rate = max_error_rate
        self._max_p95_latency_ms = max_p95_latency_ms
        self._max_p95_ttft_ms = max_p95_ttft_ms
        self._max_p95_tpot_ms = max_p95_tpot_ms
        self._context_buckets = context_buckets
        self._check_interval = check_interval_seconds
        self._task: asyncio.Task | None = None  # type: ignore[type-arg]
        self._running = False
        self._lock = asyncio.Lock()
        self._last_rollback_event_id: str | None = None

    async def start(self) -> None:
        """Start the background monitoring loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
        logger.info("rollback_monitor_started", interval_s=self._check_interval)

    async def stop(self) -> None:
        """Stop the monitoring loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        logger.info("rollback_monitor_stopped")

    async def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while self._running:
            try:
                await asyncio.sleep(self._check_interval)
                await self._evaluate()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logging.exception("rollback_monitor_error", extra={"error": str(e)})

    async def _check_tpot_slos(self, session: object, recent: list[object]) -> bool:
        """Check context-bucketed or flat TPOT p95 SLOs."""
        if self._context_buckets:
            bucket_tpots: dict[str, tuple[list[float], float | None]] = {}
            for r in recent:
                tpot_val = getattr(r, "tpot_ms", None)
                if not _is_real_number(tpot_val):
                    continue
                b_name, b_thresh = classify_prompt_bucket(
                    _extract_prompt_tokens(r), self._context_buckets
                )
                entry = bucket_tpots.setdefault(b_name, ([], b_thresh))
                entry[0].append(float(tpot_val))  # type: ignore[arg-type]

            evaluated_bucket = False
            for b_name, (vals, b_thresh) in bucket_tpots.items():
                if len(vals) < _MIN_SAMPLE_THRESHOLD:
                    continue
                evaluated_bucket = True
                vals.sort()
                p95_tpot = vals[min(int(len(vals) * _P95_PERCENTILE), len(vals) - 1)]
                if b_thresh is not None and p95_tpot > b_thresh:
                    await self._trigger_rollback(
                        session,
                        trigger=f"p95_tpot_{b_name}",
                        value=p95_tpot,
                        threshold=b_thresh,
                    )
                    return True
            if evaluated_bucket:
                return False

        if self._max_p95_tpot_ms is not None:
            tpots = sorted(
                float(getattr(r, "tpot_ms", None))
                for r in recent
                if _is_real_number(getattr(r, "tpot_ms", None))
            )
            if len(tpots) >= _MIN_SAMPLE_THRESHOLD:
                p95_tpot = tpots[min(int(len(tpots) * _P95_PERCENTILE), len(tpots) - 1)]
                if p95_tpot > self._max_p95_tpot_ms:
                    await self._trigger_rollback(
                        session,
                        trigger="p95_tpot",
                        value=p95_tpot,
                        threshold=self._max_p95_tpot_ms,
                    )
                    return True
        return False

    async def _check_latency_slos(self, session: object, recent: list[object]) -> bool:
        """Check separated TTFT, TPOT, and backward-compatible total latency SLOs."""
        if len(recent) < _MIN_SAMPLE_THRESHOLD:
            return False

        if self._max_p95_ttft_ms is not None:
            ttfts = sorted(
                float(getattr(r, "ttft_ms", None))
                for r in recent
                if _is_real_number(getattr(r, "ttft_ms", None))
            )
            if len(ttfts) >= _MIN_SAMPLE_THRESHOLD:
                p95_ttft = ttfts[min(int(len(ttfts) * _P95_PERCENTILE), len(ttfts) - 1)]
                if p95_ttft > self._max_p95_ttft_ms:
                    await self._trigger_rollback(
                        session,
                        trigger="p95_ttft",
                        value=p95_ttft,
                        threshold=self._max_p95_ttft_ms,
                    )
                    return True

        if await self._check_tpot_slos(session, recent):
            return True

        latencies = sorted(
            float(getattr(r, "latency_ms", 0.0))
            for r in recent
            if _is_real_number(getattr(r, "latency_ms", None))
        )
        if latencies:
            p95_idx = min(int(len(latencies) * _P95_PERCENTILE), len(latencies) - 1)
            p95 = latencies[p95_idx]
            if p95 > self._max_p95_latency_ms:
                await self._trigger_rollback(
                    session,
                    trigger="p95_latency",
                    value=p95,
                    threshold=self._max_p95_latency_ms,
                )
                return True
        return False

    async def _evaluate(self) -> None:
        """Evaluate recent local model performance."""
        config = self._routing.config

        if config.local_percentage == 0 or self._routing.is_rolled_back:
            return

        async with self._lock, self._db.get_session() as session:
            repo = RequestLogRepository(session)

            recent = await repo.get_recent_by_route("local", self._window)
            if len(recent) >= _MIN_SAMPLE_THRESHOLD:
                error_count = sum(1 for r in recent if r.error is not None)
                error_rate = error_count / len(recent)
                if error_rate > self._max_error_rate:
                    await self._trigger_rollback(
                        session,
                        trigger="error_rate",
                        value=error_rate,
                        threshold=self._max_error_rate,
                    )
                    return

            if await self._check_latency_slos(session, recent):
                return

            labelled = await repo.get_recent_with_ground_truth("local", self._window)
            if len(labelled) >= self._min_labelled:
                correct = sum(1 for r in labelled if r.correct)
                accuracy = correct / len(labelled)
                if accuracy < self._min_accuracy:
                    await self._trigger_rollback(
                        session,
                        trigger="accuracy",
                        value=accuracy,
                        threshold=self._min_accuracy,
                    )

    async def _trigger_rollback(
        self,
        session: object,
        trigger: str,
        value: float,
        threshold: float,
    ) -> None:
        """Execute routing rollback and record the event."""
        config = self._routing.config

        if self._routing.is_rolled_back:
            return

        event_id = str(uuid.uuid4())
        self._routing.trigger_rollback()

        if isinstance(session, AsyncSession):
            rollback_repo = RollbackRepository(session)
            await rollback_repo.save(
                {
                    "event_id": event_id,
                    "timestamp": datetime.now(UTC),
                    "trigger_type": trigger,
                    "metric_value": value,
                    "threshold_value": threshold,
                    "previous_baseline_pct": config.baseline_percentage,
                    "previous_local_pct": config.local_percentage,
                    "new_baseline_pct": 100,
                    "new_local_pct": 0,
                    "evaluation_window": self._window,
                    "details": (
                        f"Automatic rollback: {trigger}={value:.4f} "
                        f"exceeded threshold={threshold:.4f}"
                    ),
                }
            )
            await session.commit()

        self._last_rollback_event_id = event_id
        logger.critical(
            "automatic_rollback_triggered",
            event_id=event_id,
            trigger=trigger,
            value=value,
            threshold=threshold,
            previous_local_pct=config.local_percentage,
        )

    async def check_now(self) -> dict:
        """Manually trigger a check (for testing and admin endpoints)."""
        await self._evaluate()
        config = self._routing.config
        return {
            "rolled_back": self._routing.is_rolled_back,
            "current_local_pct": config.local_percentage,
            "last_rollback_event": self._last_rollback_event_id,
        }
