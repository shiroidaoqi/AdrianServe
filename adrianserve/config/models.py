"""Pydantic v2 configuration and runtime data models for AdrianServe."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_UNSAFE_ARG_RE = re.compile(r"[;|&`$\r\n]")


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class ServerConfig(BaseModel):
    """HTTP control plane and local engine bind configuration."""

    host: str = "127.0.0.1"
    port: int = Field(default=8088, ge=1, le=65535)
    engine_port: int = Field(default=8080, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=list)


class AuthConfig(BaseModel):
    """Authentication configuration; non-loopback binds require password mode."""

    mode: Literal["local_bypass", "password"] = "local_bypass"
    password_hash: str | None = None
    session_ttl_hours: int = Field(default=24, ge=1, le=720)


class StorageConfig(BaseModel):
    """Directory paths for state, downloaded models, and runtime engines."""

    data_dir: str = ""
    models_dir: str = ""
    engines_dir: str = ""
    discovered_engine_paths: dict[str, str] = Field(default_factory=dict)
    engine_scan_dirs: list[str] = Field(default_factory=list)
    model_scan_dirs: list[str] = Field(default_factory=list)


class MirrorConfig(BaseModel):
    """Download mirror routing and proxy configuration."""

    region: Literal["auto", "global", "cn"] = "auto"
    custom_hf_endpoint: str | None = None
    proxy_url: str | None = None
    github_mirror: str | None = None
    download_connections: int = Field(default=6, ge=1, le=16)


class TuningParams(BaseModel):
    """Whitelisted inference engine tuning parameters."""

    ctx_size: int = Field(default=8192, ge=512, le=262144)
    gpu_layers: int = Field(default=-1, ge=-1, le=512)
    kv_cache_k: Literal["f16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "bf16"] = "q8_0"
    kv_cache_v: Literal["f16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "bf16"] = "q8_0"
    flash_attn: bool = True
    vram_reserve_mib: int = Field(default=768, ge=0, le=16384)
    batch_size: int = Field(default=1024, ge=32, le=16384)
    ubatch_size: int = Field(default=512, ge=16, le=8192)
    threads: int = Field(default=8, ge=1, le=512)
    parallel: int = Field(default=1, ge=1, le=128)
    moe_offload_rules: list[str] = Field(default_factory=list)
    gpu_memory_utilization: float = Field(default=0.90, ge=0.1, le=0.99)
    tensor_parallel_size: int = Field(default=1, ge=1, le=16)
    speculative_draft_max: int = Field(default=0, ge=0, le=64)
    temperature_default: float = Field(default=0.7, ge=0.0, le=2.0)
    extra_safe_flags: list[str] = Field(default_factory=list)


class LifecycleConfig(BaseModel):
    """Engine lifecycle management including idle unload and Game Mode Lock."""

    idle_unload_minutes: int = Field(default=15, ge=0, le=1440)
    game_mode_locked: bool = False


class BoostModeConfig(BaseModel):
    """Opt-in memory reclaim boost mode (disabled and dry-run by default)."""

    enabled: bool = False
    dry_run_default: bool = True
    targets: list[str] = Field(default_factory=list)
    whitelist: list[str] = Field(default_factory=list)


class AgentPolicyConfig(BaseModel):
    """Guardrails for MCP / AI agent tuning and download requests."""

    tuning_enabled: bool = True
    auto_download: bool = False
    download_quota_gb: float = Field(default=30.0, ge=0.0, le=2000.0)
    max_auto_tune_trials: int = Field(default=5, ge=1, le=30)


class NewApiIntegrationConfig(BaseModel):
    """Optional New API upstream gateway registration."""

    enabled: bool = False
    base_url: str = ""
    channel_name: str = "adrianserve"


class PrometheusIntegrationConfig(BaseModel):
    """Optional Prometheus /metrics export configuration."""

    enabled: bool = True
    path: str = "/metrics"


class WebhookIntegrationConfig(BaseModel):
    """Optional webhook notification configuration."""

    enabled: bool = False
    url: str = ""
    events: list[str] = Field(default_factory=lambda: ["engine_error", "download_complete"])


class IntegrationsConfig(BaseModel):
    """Optional external integrations."""

    new_api: NewApiIntegrationConfig = Field(default_factory=NewApiIntegrationConfig)
    prometheus: PrometheusIntegrationConfig = Field(default_factory=PrometheusIntegrationConfig)
    webhook: WebhookIntegrationConfig = Field(default_factory=WebhookIntegrationConfig)


class OnboardingState(BaseModel):
    """First-run onboarding progress."""

    completed: bool = False
    step: int = Field(default=0, ge=0, le=10)


class CustomEngineConfig(BaseModel):
    """User-added custom OpenAI-compatible endpoint or local inference binary."""

    id: str
    display_name: str
    kind: Literal["openai_endpoint", "local_binary"] = "openai_endpoint"
    base_url: str = ""
    default_model: str = ""
    executable_path: str = ""
    extra_args: list[str] = Field(default_factory=list)
    supported_formats: list[str] = Field(default_factory=lambda: ["gguf"])

    @field_validator("extra_args")
    @classmethod
    def _validate_extra_args(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for arg in value:
            s = str(arg).strip()
            if not s:
                continue
            if _UNSAFE_ARG_RE.search(s):
                raise ValueError(f"Unsafe shell metacharacter in extra_args: {s!r}")
            cleaned.append(s)
        return cleaned


class AppConfig(BaseModel):
    """Top-level persistent configuration for AdrianServe."""

    version: str = "0.1.0"
    server: ServerConfig = Field(default_factory=ServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    mirror: MirrorConfig = Field(default_factory=MirrorConfig)
    active_engine: str | None = None
    active_model_id: str | None = None
    custom_engines: list[CustomEngineConfig] = Field(default_factory=list)
    tuning: TuningParams = Field(default_factory=TuningParams)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)
    boost_mode: BoostModeConfig = Field(default_factory=BoostModeConfig)
    agent_policy: AgentPolicyConfig = Field(default_factory=AgentPolicyConfig)
    integrations: IntegrationsConfig = Field(default_factory=IntegrationsConfig)
    onboarding: OnboardingState = Field(default_factory=OnboardingState)


class ModelRecord(BaseModel):
    """Registered local or catalog-backed model entry."""

    id: str
    name: str
    source: Literal["local", "huggingface", "hf-mirror", "modelscope", "byo"] = "local"
    repo_id: str | None = None
    local_path: str | None = None
    format: Literal["gguf", "safetensors", "strata", "byo", "ollama"] = "gguf"
    quant: str = "Q4_K_M"
    size_bytes: int = 0
    shards: list[str] = Field(default_factory=list)
    has_mmproj: bool = False
    mmproj_path: str | None = None
    license_spdx: str = "UNKNOWN"
    license_url: str | None = None
    verified: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utcnow_iso)


class DownloadTicket(BaseModel):
    """Tracked download job or pending agent download approval ticket."""

    id: str
    source: Literal["huggingface", "hf-mirror", "modelscope"] = "huggingface"
    repo_id: str
    variant_name: str
    model_id: str | None = None
    format: Literal["gguf", "safetensors", "strata"] = "gguf"
    total_bytes: int = 0
    downloaded_bytes: int = 0
    status: Literal[
        "pending_approval",
        "queued",
        "downloading",
        "paused",
        "completed",
        "failed",
        "cancelled",
        "rejected",
    ] = "pending_approval"
    requested_by: Literal["user", "agent"] = "user"
    reason: str | None = None
    error: str | None = None
    save_dir: str | None = None
    files: list[dict[str, Any]] = Field(default_factory=list)
    speed_bps: float = 0.0
    eta_seconds: float | None = None
    created_at: str = Field(default_factory=_utcnow_iso)
    updated_at: str = Field(default_factory=_utcnow_iso)
