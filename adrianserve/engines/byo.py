"""BYO (Bring Your Own) external OpenAI-compatible inference endpoint adapter."""

from __future__ import annotations

from pathlib import Path

from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.engines.base import (
    EngineAdapter,
    EngineCompatibility,
    EngineTuningCapabilities,
    ReleaseArtifact,
)
from adrianserve.hardware.prober import HardwareProfile


class ByoAdapter(EngineAdapter):
    """Adapter for an existing external OpenAI-compatible server URL."""

    engine_id = "byo"
    display_name = "BYO OpenAI-Compatible"
    license_spdx = "EXTERNAL"
    upstream_repo = ""
    supported_formats = ("byo",)

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        return EngineTuningCapabilities(
            profile_kind="external_api",
            supported_params=[],
            max_ctx_size=262144,
            supports_live_vram_estimate=False,
            note_en="External OpenAI-compatible endpoints run remotely or in another app; context size and GPU memory are managed by that server.",
            note_zh="外部 OpenAI 兼容端点由远端或第三方应用托管，上下文长度与显存策略均由对端自行控制。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        return EngineCompatibility(supported=True, backend_variant="external")

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version="external",
            platform="any",
            backend="external",
            url="",
            archive_type="external",
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        return None

    def is_installed(self, engines_dir: Path) -> bool:
        return True

    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        return []
