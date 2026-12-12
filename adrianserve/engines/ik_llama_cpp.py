"""ik_llama.cpp inference engine adapter (MIT) optimized for hybrid MoE offload."""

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


class IkLlamaCppAdapter(EngineAdapter):
    """Adapter for ikawrakow/ik_llama.cpp with MoE CPU+GPU hybrid support."""

    engine_id = "ik_llama.cpp"
    display_name = "ik_llama.cpp"
    license_spdx = "MIT"
    upstream_repo = "https://github.com/ikawrakow/ik_llama.cpp"
    supported_formats = ("gguf",)

    def tuning_capabilities(self) -> EngineTuningCapabilities:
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
            note_en="ik_llama.cpp supports full GGUF + hybrid MoE CPU/GPU offload tuning up to 256K context.",
            note_zh="ik_llama.cpp 专为混合 MoE 卸载优化，支持完整 GGUF 调优参数与最高 256K 上下文。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        source_note = (
            "Upstream ik_llama.cpp releases may not ship prebuilt Windows/Linux binaries; "
            "build from source if release download finds no asset."
        )
        if hw.recommended_backend == "cuda":
            return EngineCompatibility(
                supported=True,
                backend_variant="cuda",
                warning=source_note,
            )
        if hw.recommended_backend == "vulkan":
            return EngineCompatibility(
                supported=True,
                backend_variant="cpu",
                warning=f"ik_llama.cpp prioritizes CUDA or AVX2/AVX512 CPU builds. {source_note}",
            )
        return EngineCompatibility(
            supported=True,
            backend_variant="cpu",
            warning=source_note,
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        compat = self.check_compatibility(hw)
        is_win = hw.os.lower().startswith("win")
        plat = "win-x64" if is_win else "linux-x64"
        archive_type = "zip" if is_win else "tar.gz"
        exe_name = "llama-server.exe" if is_win else "llama-server"
        pattern = (
            r".*win.*cuda.*\.zip$"
            if (is_win and compat.backend_variant == "cuda")
            else (r".*win.*\.zip$" if is_win else r".*linux.*\.(?:tar\.gz|zip)$")
        )
        api_url = (
            "https://api.github.com/repos/ikawrakow/ik_llama.cpp/releases/latest"
            if version == "latest"
            else f"https://api.github.com/repos/ikawrakow/ik_llama.cpp/releases/tags/{version}"
        )
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version=version,
            platform=plat,
            backend=compat.backend_variant,
            url=api_url,
            archive_type=archive_type,
            filename=f"ik_llama.cpp-{plat}-{compat.backend_variant}.{archive_type}",
            executable_relpath=exe_name,
            asset_pattern=pattern,
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        root = self.engine_dir(engines_dir)
        if root.exists():
            for candidate_name in ("ik-llama-server.exe", "llama-server.exe", "llama-server"):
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
        exe_str = str(exe) if exe else "llama-server"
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
            "--n-gpu-layers",
            str(tuning.gpu_layers),
            "--cache-type-k",
            tuning.kv_cache_k,
            "--cache-type-v",
            tuning.kv_cache_v,
            "--batch-size",
            str(tuning.batch_size),
            "--ubatch-size",
            str(tuning.ubatch_size),
            "--threads",
            str(tuning.threads),
            "--parallel",
            str(tuning.parallel),
            "--temp",
            str(tuning.temperature_default),
        ]
        if tuning.flash_attn:
            cmd.append("-fa")
        for rule in tuning.moe_offload_rules:
            cmd.extend(["-ot", rule])
        if tuning.extra_safe_flags:
            cmd.extend(tuning.extra_safe_flags)
        return cmd
