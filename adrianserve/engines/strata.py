"""Strata optional NVIDIA CUDA MoE engine adapter (MIT, runtime pull only)."""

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


class StrataAdapter(EngineAdapter):
    """Optional NVIDIA CUDA MoE inference adapter (Niko1221/Strata)."""

    engine_id = "strata"
    display_name = "Strata (CUDA MoE)"
    license_spdx = "MIT"
    upstream_repo = "https://github.com/Niko1221/Strata"
    supported_formats = ("gguf", "strata")
    optional_warning = (
        "Optional NVIDIA CUDA MoE runtime fetched directly from upstream Niko1221/Strata."
    )

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        return EngineTuningCapabilities(
            profile_kind="strata",
            supported_params=["ctx_size", "n_gpu_layers", "threads"],
            max_ctx_size=262144,
            supports_live_vram_estimate=True,
            note_en="Strata (CUDA MoE) only consumes context length, GPU offload layers, and CPU threads (no llama.cpp KV quant or batch flags) and scales freely to 32K–128K+ context.",
            note_zh="Strata (CUDA MoE) 仅接收上下文长度、GPU 卸载层数与 CPU 线程数（无需 llama.cpp 的 KV 量化/批处理参数），可按显存自由开启 32K–128K+ 上下文。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        has_nvidia = any(g.vendor == "nvidia" for g in hw.gpus)
        if not has_nvidia:
            return EngineCompatibility(
                supported=False,
                backend_variant="cuda",
                reason="Strata requires an NVIDIA CUDA GPU.",
            )
        return EngineCompatibility(
            supported=True,
            backend_variant="cuda",
            warning=self.optional_warning,
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        is_win = hw.os.lower().startswith("win")
        plat = "win-x64" if is_win else "linux-x64"
        archive_type = "tar.gz"
        exe_name = "strata-server.exe" if is_win else "strata-server"
        api_url = (
            "https://api.github.com/repos/Niko1221/Strata/releases/latest"
            if version == "latest"
            else f"https://api.github.com/repos/Niko1221/Strata/releases/tags/{version}"
        )
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version=version,
            platform=plat,
            backend="cuda",
            url=api_url,
            archive_type=archive_type,
            filename=f"strata-{plat}-cuda.{archive_type}",
            executable_relpath=exe_name,
            asset_pattern=(
                r".*(?:win|windows).*cuda.*\.(?:tar\.gz|zip)$"
                if is_win
                else r".*linux.*\.(?:tar\.gz|zip)$"
            ),
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        root = self.engine_dir(engines_dir)
        if root.exists():
            for candidate_name in ("strata-server.exe", "strata-server", "strata.exe", "strata"):
                for found in root.rglob(candidate_name):
                    if found.is_file():
                        return found
        return self.discovered_executable()

    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        exe = self.executable_path(engines_dir)
        exe_str = str(exe) if exe else "strata-server"
        if not model.local_path:
            raise ValueError(f"Model {model.id!r} has no local_path.")

        cmd: list[str] = [
            exe_str,
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            model.local_path,
            "--ctx-size",
            str(tuning.ctx_size),
            "--gpu-layers",
            str(tuning.gpu_layers),
            "--threads",
            str(tuning.threads),
        ]
        if tuning.extra_safe_flags:
            cmd.extend(tuning.extra_safe_flags)
        return cmd
