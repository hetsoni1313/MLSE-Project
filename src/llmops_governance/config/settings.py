"""Centralized application settings loaded from environment variables and YAML configs.

Uses pydantic-settings for typed, validated configuration with env-var overrides.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _PROJECT_ROOT / "configs"


def _load_yaml(filename: str) -> dict[str, Any]:
    """Load a YAML config file from the configs/ directory."""
    path = _CONFIGS_DIR / filename
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


class DatabaseSettings(BaseSettings):
    """Database configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    url: str = Field(
        default="sqlite+aiosqlite:///./data/llmops.db",
        alias="DATABASE_URL",
    )
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10


class RoutingSettings(BaseSettings):
    """Routing engine configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    mode: str = Field(default="baseline", description="baseline|weighted|shadow|canary")
    baseline_percentage: int = Field(default=100, ge=0, le=100)
    local_percentage: int = Field(default=0, ge=0, le=100)
    sticky_enabled: bool = True
    shadow_enabled: bool = False
    canary_stages: list[int] = Field(default_factory=lambda: [5, 25, 50, 100])

    @field_validator("local_percentage")
    @classmethod
    def percentages_sum_to_100(cls, v: int, info: Any) -> int:
        _TOTAL_PERCENT = 100  # noqa: N806
        baseline = info.data.get("baseline_percentage", 100)
        if baseline + v != _TOTAL_PERCENT:
            msg = f"baseline_percentage ({baseline}) + local_percentage ({v}) must equal 100"
            raise ValueError(msg)
        return v


class ContextBucketThreshold(BaseModel):
    """Context-length bucket threshold for TPOT decode SLOs."""

    model_config = SettingsConfigDict(extra="ignore")

    max_tokens: int | None = Field(default=None, ge=1)
    max_p95_tpot_ms: float = Field(default=150.0, gt=0.0)


def _default_context_buckets() -> dict[str, ContextBucketThreshold]:
    return {
        "short": ContextBucketThreshold(max_tokens=512, max_p95_tpot_ms=150.0),
        "medium": ContextBucketThreshold(max_tokens=2048, max_p95_tpot_ms=200.0),
        "long": ContextBucketThreshold(max_tokens=None, max_p95_tpot_ms=300.0),
    }


class RollbackSettings(BaseSettings):
    """Automatic rollback thresholds."""

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = True
    evaluation_window: int = 100
    min_labelled_samples: int = 30
    min_accuracy: float = 0.85
    max_error_rate: float = 0.05
    max_p95_latency_ms: float = 5000.0
    max_p95_ttft_ms: float | None = 3000.0
    max_p95_tpot_ms: float | None = 150.0
    check_interval_seconds: int = 30
    local_percentage_on_rollback: int = 0
    context_buckets: dict[str, ContextBucketThreshold] = Field(
        default_factory=_default_context_buckets
    )


class SpeculativeSettings(BaseModel):
    """Speculative decoding (Mode A) & cascade-verify (Mode B) settings."""

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = False
    draft_tokens_k: int = Field(default=4, ge=1, le=32)
    verifier: str = Field(default="local", pattern=r"^(local|api)$")
    draft_model: str = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class DecodingSettings(BaseModel):
    """Decoding strategy configuration for reproducible inference."""

    model_config = SettingsConfigDict(extra="ignore")

    strategy: str = Field(default="greedy", pattern=r"^(greedy|top_k|top_p)$")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    seed: int = 42

    def to_llama_params(
        self,
        *,
        max_tokens: int = 30,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build explicit llama.cpp decoding params preserving greedy defaults."""
        if self.strategy == "greedy":
            temp, k, p = 0.0, 1, 1.0
        elif self.strategy == "top_k":
            temp, k, p = float(self.temperature), int(self.top_k), 1.0
        else:
            temp, k, p = float(self.temperature), 0, float(self.top_p)

        params: dict[str, Any] = {
            "strategy": self.strategy,
            "temperature": temp,
            "top_k": k,
            "top_p": p,
            "seed": int(self.seed),
            "max_tokens": int(max_tokens),
        }
        if stop:
            params["stop"] = list(stop)
        return params


class ModelSettings(BaseSettings):
    """Model serving configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    llama_server_url: str = Field(default="http://localhost:8081")
    local_model_timeout_ms: int = 10000
    max_concurrent_requests: int = 4
    context_size: int = 2048
    n_threads: int = 4
    model_cache_dir: str = Field(default=os.path.expanduser("~/.cache/llmops-governance/models"))
    speculative: SpeculativeSettings = Field(default_factory=SpeculativeSettings)
    decoding: DecodingSettings = Field(default_factory=DecodingSettings)


class PricingConfig(BaseSettings):
    """API pricing configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    input_price_per_mtok: float = 0.15  # USD per 1M input tokens
    output_price_per_mtok: float = 0.60  # USD per 1M output tokens
    currency: str = "USD"
    effective_date: str = "2024-07-18"
    source_url: str = "https://openai.com/api/pricing/"


class GatewaySettings(BaseSettings):
    """Gateway server configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    admin_api_key: str = Field(default="change-me-in-production", alias="ADMIN_API_KEY")
    fault_injection_enabled: bool = Field(default=False, alias="FAULT_INJECTION_ENABLED")


class Settings(BaseSettings):
    """Root application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = "LLMOps Cost & Latency Governance Platform"
    environment: str = Field(default="development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    rollback: RollbackSettings = Field(default_factory=RollbackSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)

    @classmethod
    def from_yaml(cls) -> Settings:
        """Load settings by merging YAML configs with env-var overrides."""
        routing_cfg = _load_yaml("routing.yaml")
        thresholds_cfg = _load_yaml("thresholds.yaml")
        pricing_cfg = _load_yaml("pricing.yaml")
        model_cfg = _load_yaml("model.yaml")

        overrides: dict[str, Any] = {}
        if routing_cfg.get("routing"):
            overrides["routing"] = routing_cfg["routing"]
        if thresholds_cfg.get("rollback") or thresholds_cfg.get("thresholds", {}).get("rollback"):
            rollback_section = thresholds_cfg.get("rollback") or (
                thresholds_cfg.get("thresholds", {}).get("rollback")
            )
            overrides["rollback"] = rollback_section
        if pricing_cfg.get("pricing"):
            pricing_section = dict(pricing_cfg["pricing"])
            overrides["pricing"] = pricing_section
        if model_cfg.get("model"):
            model_section = dict(model_cfg["model"])
            if "speculative" in model_cfg and "speculative" not in model_section:
                model_section["speculative"] = model_cfg["speculative"]
            if "decoding" in model_cfg and "decoding" not in model_section:
                model_section["decoding"] = model_cfg["decoding"]
            overrides["model"] = model_section

        return cls(**overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    try:
        return Settings.from_yaml()
    except Exception:
        return Settings()
