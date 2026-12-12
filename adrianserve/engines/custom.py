"""User-defined custom engine adapter (OpenAI-compatible endpoint or local binary)."""

from __future__ import annotations

import shutil
from pathlib import Path

from adrianserve.config.models import CustomEngineConfig, ModelRecord, TuningParams
from adrianserve.engines.base import (
    EngineAdapter,
    EngineCompatibility,
    EngineTuningCapabilities,
    ReleaseArtifact,
)
from adrianserve.hardware.prober import HardwareProfile


class CustomEngineAdapter(EngineAdapter):
    """Adapter wrapping a user-configured external OpenAI endpoint or local binary."""

    custom: bool = True

    def __init__(self, cfg: CustomEngineConfig) -> None:
        self.config = cfg
        self.engine_id = cfg.id
        self.display_name = cfg.display_name
        self.license_spdx = "CUSTOM"
        self.upstream_repo = cfg.base_url or cfg.executable_path
        self.supported_formats = (
            ("byo",) if cfg.kind == "openai_endpoint" else tuple(cfg.supported_formats or ["gguf"])
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        if self.config.kind == "openai_endpoint":
            return EngineCompatibility(supported=True, backend_variant="openai-api")
        return EngineCompatibility(
            supported=True,
            backend_variant=hw.recommended_backend or "custom",
        )

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        if self.config.kind == "openai_endpoint":
            return EngineTuningCapabilities(
                profile_kind="external_api",
                supported_params=[],
                max_ctx_size=262144,
                supports_live_vram_estimate=False,
                note_en="Custom OpenAI endpoints manage context limits and VRAM on the remote host.",
                note_zh="自定义 OpenAI 兼容端点由对端服务端管理上下文与显存分配。",
            )
        return EngineTuningCapabilities(
            profile_kind="custom_binary",
            supported_params=["ctx_size"],
            max_ctx_size=262144,
            supports_live_vram_estimate=False,
            note_en="Custom local binaries use your configured extra CLI args; live VRAM estimation is unavailable without runtime introspection.",
            note_zh="自定义本地可执行程序通过您配置的启动参数运行，暂不应用通用 GGUF 预设与显存估算。",
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version="custom",
            platform="any",
            backend="custom",
            url=self.config.base_url or "",
            archive_type="external",
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        if self.config.kind == "openai_endpoint":
            return None
        raw = (self.config.executable_path or "").strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if p.is_file():
            return p
        resolved = shutil.which(raw)
        if resolved:
            rp = Path(resolved)
            if rp.is_file():
                return rp
        return None

    def is_installed(self, engines_dir: Path) -> bool:
        if self.config.kind == "openai_endpoint":
            return bool(self.config.base_url.strip())
        return self.executable_path(engines_dir) is not None

    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        if self.config.kind == "openai_endpoint":
            return []
        exe = self.executable_path(engines_dir)
        exe_str = str(exe) if exe else self.config.executable_path
        cmd = [exe_str, "--host", host, "--port", str(port)]
        if model.local_path:
            cmd.extend(["--model", model.local_path])
        if self.config.extra_args:
            cmd.extend(self.config.extra_args)
        if tuning.extra_safe_flags:
            cmd.extend(tuning.extra_safe_flags)
        return cmd
