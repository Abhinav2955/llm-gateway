"""Typed configuration: env settings + YAML gateway config (providers, routes, policies)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderCfg(BaseModel):
    name: str
    base_url: str
    api_key_env: str | None = None  # provider is skipped if this env var is unset
    connect_timeout: float = 3.0
    first_byte_timeout: float = 20.0
    total_timeout: float = 60.0
    stream_usage: bool = True  # ask upstream to include usage in the final SSE chunk
    hidden: bool = False  # internal/demo provider: omitted from the public stats page
    headers: dict[str, str] = Field(default_factory=dict)


class TargetCfg(BaseModel):
    provider: str
    model: str
    # Accounting price, USD per 1M tokens. Set to a paid-equivalent price even on free tiers
    # so cost/savings dashboards are meaningful; set 0 if you want literal cash cost.
    price_in: float = 0.0
    price_out: float = 0.0
    # Default request parameters for this model (e.g. reasoning_effort: low). A client's own value for the same key wins.
    params: dict[str, Any] = Field(default_factory=dict)


class RouteCfg(BaseModel):
    name: str  # model alias exposed to clients
    strategy: Literal["fallback", "hedge", "cascade", "adaptive"] = "fallback"
    targets: list[TargetCfg]
    fallback: list[TargetCfg] = Field(default_factory=list)  # backup pool, used only when every primary target fails
    hedge_after_ms: int = 1500
    adaptive_max_chars: int = 500  # adaptive: prompts longer than this count as complex
    adaptive_keywords: list[str] | None = None  # adaptive: extra/override regex fragments that mark a prompt complex
    adaptive_hedge: bool = True  # hedge delay = observed p95 of primary once enough samples exist
    cache: bool = True
    hidden: bool = False  # internal/demo route: still callable by name, omitted from the public stats page and /v1/models
    verify: Literal["none", "agree"] = "none"  # cascade/adaptive: sample the small model twice, escalate if answers disagree
    verify_temperature: float = 0.7
    verify_similarity: float = 0.85
    description: str = ""


class CacheCfg(BaseModel):
    enabled: bool = True
    exact_ttl_s: int = 3600
    exact_max_entries: int = 5000
    semantic_enabled: bool = True
    semantic_threshold: float = 0.90
    semantic_ttl_s: int = 3600
    semantic_max_entries: int = 5000
    semantic_max_user_turns: int = 1  # semantic lookup only for single-turn prompts by default
    max_temperature: float = 0.3
    cache_when_temperature_unset: bool = True
    semantic_guard: bool = True  # lexical verifier (numbers / negation / entities must agree)
    embedder: Literal["hash", "fastembed"] = "hash"
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class LimitsCfg(BaseModel):
    default_rpm: int = 30
    default_daily_tokens: int = 200_000
    default_daily_usd: float = 1.0
    max_body_bytes: int = 256_000
    max_tokens_cap: int = 2048
    demo_route: str = "auto"
    demo_ip_rpm: int = 6
    demo_ip_daily: int = 60
    demo_max_tokens: int = 200
    demo_global_rpm: int = 40
    demo_global_daily_tokens: int = 150_000


class ResilienceCfg(BaseModel):
    breaker_failures: int = 5
    breaker_window_s: float = 30.0
    breaker_cooldown_s: float = 20.0
    max_attempts: int = 3  # total upstream attempts per request across targets
    retry_backoff_ms: int = 150
    retry_budget_ratio: float = 0.2  # retries may not exceed 20% of recent requests (+ small floor)
    request_deadline_s: float = 60.0


class GuardrailsCfg(BaseModel):
    pii_mask: bool = True


class GatewayConfig(BaseModel):
    providers: list[ProviderCfg]
    routes: list[RouteCfg]
    cache: CacheCfg = Field(default_factory=CacheCfg)
    limits: LimitsCfg = Field(default_factory=LimitsCfg)
    resilience: ResilienceCfg = Field(default_factory=ResilienceCfg)
    guardrails: GuardrailsCfg = Field(default_factory=GuardrailsCfg)

    @classmethod
    def load(cls, path: str | Path) -> GatewayConfig:
        text = Path(path).read_text()
        text = re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", lambda m: os.environ.get(m.group(1), m.group(2) or ""), text)
        return cls.model_validate(yaml.safe_load(text))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    config_path: str = "config/gateway.yaml"
    database_url: str = "sqlite+aiosqlite:///./gateway.db"
    redis_url: str | None = None
    admin_key: str | None = None
    bootstrap_key: str | None = None  # idempotently creates an API key at startup (handy on PaaS)
    demo_enabled: bool = True
    cache_persist: bool = False  # opt-in: persist cached prompts/responses to Postgres for warm restarts
    embedder: str | None = None  # override cache.embedder from env: hash | fastembed
    metrics_token: str | None = None  # if set, /metrics requires "Authorization: Bearer <token>"
    usage_flush_interval_s: float = 20.0
    log_level: str = "INFO"


def normalize_db_url(url: str) -> str:
    """Accept Neon/Heroku style URLs and make them SQLAlchemy+asyncpg compatible."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://"):]
    if url.startswith("postgresql+asyncpg://"):
        url = re.sub(r"([?&])sslmode=", r"\1ssl=", url)
        url = re.sub(r"[?&]channel_binding=[^&]*", "", url)  # asyncpg does not support it
        url = url.replace("?&", "?").rstrip("?&")
    return url
