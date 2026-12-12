"""Base abstractions for inference engine adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.hardware.prober import HardwareProfile


class EngineCompatibility(BaseModel):
    """Compatibility assessment of an engine against discovered hardware."""

    supported: bool
    backend_variant: str
    warning: str | None = None
    reason: str | None = None


class EngineTuningCapabilities(BaseModel):
    """Declares which tuning parameters an engine adapter actually consumes."""

    profile_kind: Literal[
        "llamacpp",
        "strata",
        "vllm_sglang",
        "managed_daemon",
        "external_api",
        "custom_binary",
    ] = "llamacpp"
    supported_params: list[str] = Field(default_factory=list)
    max_ctx_size: int = 262144
    supports_live_vram_estimate: bool = True
    note_en: str = ""
    note_zh: str = ""


class ReleaseArtifact(BaseModel):
    """Downloadable or installable upstream engine artifact specification."""

    engine_id: str
    version: str = "latest"
    platform: str
    backend: str
    url: str
    archive_type: Literal["zip", "tar.gz", "tar.xz", "uv_venv", "external"] = "zip"
    sha256: str | None = None
    filename: str = ""
    executable_relpath: str = ""
    asset_pattern: str | None = None
    pip_packages: list[str] = Field(default_factory=list)


class EngineAdapter(ABC):
    """Abstract base class for inference engine backends."""

    engine_id: str
    display_name: str
    license_spdx: str
    upstream_repo: str
    supported_formats: ClassVar[tuple[str, ...]]
    requires_isolation: bool = False
    optional_warning: str | None = None

    @abstractmethod
    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        """Evaluate whether this engine can run on ``hw`` and with which backend."""

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        """Declare supported tuning parameters and runtime behavior for UI/solver."""
        return EngineTuningCapabilities(
            profile_kind="llamacpp",
            supported_params=[
                "ctx_size",
                "n_gpu_layers",
                "kv_cache_type",
                "batch_size",
                "ubatch_size",
                "threads",
                "parallel",
                "flash_attn",
                "mlock",
                "rope_freq_scale",
            ],
            max_ctx_size=262144,
            supports_live_vram_estimate=True,
        )

    @abstractmethod
    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        """Resolve the upstream release artifact for ``hw``."""

    @abstractmethod
    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        """Build the argv list to launch this engine serving ``model``."""

    def engine_dir(self, engines_dir: Path) -> Path:
        """Return the installation subdirectory for this engine."""
        return engines_dir / self.engine_id

    @abstractmethod
    def executable_path(self, engines_dir: Path) -> Path | None:
        """Locate the installed engine binary or python entrypoint, if present."""

    def is_installed(self, engines_dir: Path) -> bool:
        """Return True if the engine binary/environment is installed on disk."""
        exe = self.executable_path(engines_dir)
        return exe is not None and exe.exists()
