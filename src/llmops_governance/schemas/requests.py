"""Pydantic models for API requests and responses."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    """Intent classification request."""

    message: str = Field(..., min_length=1, max_length=16384, description="Customer message")
    user_id: str | None = Field(default=None, description="User ID for sticky routing")
    request_id: str | None = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique request identifier",
    )
    ground_truth: str | None = Field(
        default=None,
        description="Ground truth label (for evaluation harness only)",
    )


class ClassifyResponse(BaseModel):
    """Intent classification response."""

    request_id: str
    prediction: str
    route: str  # "baseline" | "local"
    latency_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    total_ms: float | None = None
    backend: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    n_prompt_tokens: int | None = None
    n_output_tokens: int | None = None
    model_bytes: int | None = None
    bandwidth_gbps: float | None = None
    achieved_mbu: float | None = None
    decoding_strategy: str = "greedy"
    decoding_params: dict[str, Any] = Field(default_factory=dict)
    fallback_used: bool = False
    fallback_reason: str | None = None
    model_name: str
    valid_output: bool = True
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    shadow_prediction: str | None = Field(
        default=None, description="Shadow model prediction (when shadow mode active)"
    )


class AdminConfigUpdate(BaseModel):
    """Routing configuration update request."""

    routing_mode: str | None = Field(default=None, description="baseline|weighted|shadow|canary")
    baseline_percentage: int | None = Field(default=None, ge=0, le=100)
    local_percentage: int | None = Field(default=None, ge=0, le=100)
    shadow_enabled: bool | None = None
    reason: str | None = Field(default=None, description="Reason for config change")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str  # "healthy" | "degraded" | "unhealthy"
    gateway: bool = True
    database: bool = False
    local_model: bool = False
    baseline_api: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: str = "0.1.0"
    details: dict[str, Any] = Field(default_factory=dict)
